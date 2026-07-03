"""s08: family 桶 -> subtype 池 -> 两阶段聚类（对齐文档"聚类与簇构造"全节）。

文档流程：
  1. 按 family 分桶；
  2. family 内按 signature subtype 形成候选池；
  3. 每个 subtype 池单独聚类；
  4. 大簇二次拆分，小簇进待补样池。
三遍策略：
  第一遍 KMeans（silhouette 搜 k + 簇大小约束）；
  第二遍 对低内聚簇跑 HDBSCAN 清噪；
  第三遍 HDBSCAN 全噪声的小集合回退小 k KMeans。
簇大小规则：>80 拆分；12-80 且内聚<阈值 清噪；<12 进待补样池。

分类由 s06 的 LLM 标签确定，聚类只负责代表抽样与纯度校验。

产物：interim/cluster_candidates.parquet
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.utils.io import interim, read_parquet, write_parquet


def _try_hdbscan():
    try:
        import hdbscan  # noqa: F401

        return True
    except Exception:
        return False


def _best_kmeans(X: np.ndarray, k_min: int, k_max: int, seed: int):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(X)
    if n <= 2:
        return np.zeros(n, dtype=int), -1.0
    best_labels, best_sil = np.zeros(n, dtype=int), -1.0
    hi = min(k_max, n - 1)
    for k in range(max(2, k_min), hi + 1):
        try:
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).labels_
        except Exception:
            continue
        if len(set(labels)) < 2:
            continue
        try:
            sil = silhouette_score(X, labels)
        except Exception:
            continue
        if sil > best_sil:
            best_sil, best_labels = sil, labels
    return best_labels, best_sil


def _avg_intra_cos(X: np.ndarray) -> float:
    if len(X) < 2:
        return 1.0
    S = X @ X.T
    iu = np.triu_indices(len(X), k=1)
    return float(np.mean(S[iu]))


def _group(idxs: list[int], labels) -> list[list[int]]:
    out: dict[int, list[int]] = {}
    for i, lab in zip(idxs, labels):
        out.setdefault(int(lab), []).append(i)
    return list(out.values())


def _hdbscan_clean(X: np.ndarray, members: list[int], cfg) -> list[list[int]]:
    """第二遍：HDBSCAN 清噪；全噪声则第三遍小 k KMeans 回退。"""
    import hdbscan

    sub = X[members]
    mcs = min(cfg.cluster.hdbscan_min_cluster_size, max(2, len(members) // 2))
    try:
        labels = hdbscan.HDBSCAN(
            min_cluster_size=mcs, min_samples=cfg.cluster.hdbscan_min_samples
        ).fit_predict(sub)
    except Exception:
        return [members]
    groups = [
        [members[i] for i in range(len(members)) if labels[i] == lab]
        for lab in sorted(set(labels))
        if lab != -1
    ]
    if groups:
        return groups
    # 第三遍：全噪声 -> 小 k KMeans 回退
    lab2, _ = _best_kmeans(sub, 2, 2, cfg.seed)
    g2 = _group(members, lab2)
    return [g for g in g2 if len(g) >= 2] or [members]


def main() -> None:
    cfg = load_config()
    try:
        emb = np.load(resolve_path(str(interim(cfg, "embeddings.npy"))))
    except FileNotFoundError:
        print("[s08] 无 embeddings，跳过")
        return
    index = read_parquet(interim(cfg, "emb_index.parquet")).reset_index(drop=True)

    min_size = (
        cfg.cluster.mvp_min_cluster_size if cfg.mvp.use_fixtures
        else cfg.cluster.min_cluster_size
    )
    max_size = cfg.cluster.max_cluster_size
    purity_thr = cfg.cluster.purity_split_threshold
    seed = cfg.seed
    has_hdbscan = cfg.cluster.use_hdbscan and _try_hdbscan()

    cohesion_min = float(getattr(cfg.cluster, "cohesion_min", 0.0) or 0.0)
    subtype_prune = bool(getattr(cfg.cluster, "subtype_purity_prune", False))

    index["cluster_id"] = None
    index["cluster_subtype"] = None
    counter = 0
    stats = {"wait_pool": 0, "split_large": 0, "hdbscan_clean": 0,
             "pruned_drop": 0, "clusters": 0}

    def _prune(members: list[int]) -> list[int]:
        """纯度优先剪枝：先按 dominant 规范 subtype 提纯，再剔除离 medoid 过远的离群点。
        任一步若会把簇压到 < min_size 则跳过该步（保覆盖与纯度的折中）。"""
        if (cohesion_min <= 0 and not subtype_prune) or len(members) < min_size:
            return members
        keep = list(members)
        if subtype_prune:
            subs = [index.loc[m, "subtype"] for m in keep]
            dom = Counter(subs).most_common(1)[0][0]
            dom_members = [m for m in keep if index.loc[m, "subtype"] == dom]
            if len(dom_members) >= min_size:
                keep = dom_members
        if cohesion_min > 0 and len(keep) >= 2:
            M = emb[keep]
            sims = M @ M.T
            mean_to_others = (sims.sum(1) - 1.0) / max(len(keep) - 1, 1)
            med_vec = M[int(np.argmax(mean_to_others))]
            cos_to_med = M @ med_vec
            coh = [keep[i] for i in range(len(keep)) if cos_to_med[i] >= cohesion_min]
            if len(coh) >= min_size:
                keep = coh
        return keep

    def _refine(members: list[int]) -> list[list[int]]:
        """对单个候选簇套用大小规则 + 清噪。返回最终簇列表。"""
        size = len(members)
        if size < min_size:
            stats["wait_pool"] += 1
            return []
        if size > max_size:
            stats["split_large"] += 1
            from sklearn.cluster import KMeans

            k = int(np.ceil(size / max_size))
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(emb[members]).labels_
            out = []
            for g in _group(members, labels):
                out.extend(_refine(g))
            return out
        # 12-80：内聚低则清噪
        if has_hdbscan and _avg_intra_cos(emb[members]) < purity_thr:
            stats["hdbscan_clean"] += 1
            out = []
            for g in _hdbscan_clean(emb, members, cfg):
                if len(g) >= min_size:
                    out.append(g)
            return out or [members]
        return [members]

    def _emit(final_members, family) -> bool:
        nonlocal counter
        pruned = _prune(final_members)
        if len(pruned) < min_size:
            stats["pruned_drop"] += 1
            return False
        dom = Counter(index.loc[m, "subtype"] for m in pruned).most_common(1)[0][0]
        cid = f"{family}|{dom}|{counter:03d}"
        counter += 1
        stats["clusters"] += 1
        for m in pruned:
            index.loc[m, "cluster_id"] = cid
            index.loc[m, "cluster_subtype"] = dom
        return True

    # family 桶 -> 桶内按 embedding 聚类（subtype 仅作簇标签/纯度校验）。
    # 说明：真实 LLM 给出的 subtype 高度自由化（360 条 ~290 个唯一值），
    # 按精确 subtype 建池会把每个池切成 1-3 条 < min_size 而产 0 簇；
    # 故改为 family 桶内用解向量聚类形成细簇，再用多数 subtype 标注，
    # 与文档"用 embedding 聚类、subtype 做纯度校验"一致。
    for family, grp in index.groupby("problem_family"):
        rows = grp.index.tolist()
        if len(rows) < min_size:
            stats["wait_pool"] += 1
            continue

        emitted = 0
        # 池太小（< 2*min_size）不拆，直接作为一个候选簇；否则 KMeans 细分，
        # 但把 k 上界绑定到 池大小//min_size，避免把小池切成一堆 <min_size 的碎簇。
        if len(rows) < 2 * min_size:
            if _emit(rows, family):
                emitted = 1
        else:
            k_max = min(cfg.cluster.kmeans_k_max, max(2, len(rows) // min_size))
            labels, _ = _best_kmeans(emb[rows], cfg.cluster.kmeans_k_min, k_max, seed)
            for members in _group(rows, labels):
                for final_members in _refine(members):
                    if _emit(final_members, family):
                        emitted += 1
            # 安全网：若 KMeans 把整池切碎导致全被丢弃，则整池作为一个候选簇
            # （仍走剪枝；纯度优先下若整池剪后仍不足 min_size 则该 family 不产簇）。
            if emitted == 0:
                _emit(rows, family)

    out = index[index["cluster_id"].notna()].reset_index(drop=True)
    write_parquet(out, interim(cfg, "cluster_candidates.parquet"))
    n_clusters = out["cluster_id"].nunique() if not out.empty else 0
    print(
        f"[s08] 生成 {n_clusters} 个候选簇，覆盖 {len(out)} 条样本 "
        f"(min_size={min_size}, hdbscan={'on' if has_hdbscan else 'off'}, stats={stats})"
    )


if __name__ == "__main__":
    main()
