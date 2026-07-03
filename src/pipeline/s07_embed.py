"""s07: 三段式 embedding（problem + solution + tag）。

各分量 L2 归一 -> 按 0.35/0.45/0.20 加权 -> 再 L2 归一。
默认本地 Sentence Transformers；不可用/离线时回退 HashingVectorizer，
保证全流程可跑通。只对 kept 的 signature 编码。

产物：interim/embeddings.npy + interim/emb_index.parquet
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.schema import canonicalize_family
from src.utils.io import as_list, interim, read_parquet, write_parquet


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


class Encoder:
    """优先 ST，失败回退 HashingVectorizer（离线确定性）。

    backend: auto | st | hashing；也可用环境变量 EMB_BACKEND 覆盖。
    """

    def __init__(self, model_name: str, dim: int, backend: str = "auto",
                 trust_remote_code: bool = False):
        import os

        backend = os.environ.get("EMB_BACKEND", backend)
        model_name = os.environ.get("EMB_MODEL", model_name)
        self.dim = dim
        self.kind = None
        self.model = None

        if backend != "hashing":
            try:
                from sentence_transformers import SentenceTransformer

                # 代码专用模型（如 jina-embeddings-v2-base-code）需要 trust_remote_code
                self.model = SentenceTransformer(model_name, trust_remote_code=trust_remote_code)
                self.dim = self.model.get_sentence_embedding_dimension()
                self.kind = "sentence-transformers"
                print(f"[s07] 加载 ST 模型: {model_name}")
                return
            except Exception as exc:
                if backend == "st":
                    raise
                print(f"[s07] ST 不可用，回退 hashing 向量：{exc}")

        from sklearn.feature_extraction.text import HashingVectorizer

        self.model = HashingVectorizer(
            n_features=dim, alternate_sign=False, norm=None,
            analyzer="char_wb", ngram_range=(3, 5),
        )
        self.kind = "hashing-fallback"

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.kind == "sentence-transformers":
            return np.asarray(
                self.model.encode(texts, normalize_embeddings=False, show_progress_bar=False)
            )
        mat = self.model.transform(texts)
        return np.asarray(mat.todense())


def _problem_text(prow) -> str:
    return "\n".join([
        f"Title: {prow['title']}",
        f"Statement: {prow['statement']}",
        f"Rating: {prow.get('rating')}",
        f"TimeLimit: {prow.get('time_limit')}",
        f"MemoryLimit: {prow.get('memory_limit')}",
    ])


def _solution_text(sig) -> str:
    return "\n".join([
        f"ParentFamily: {sig['parent_family']}",
        f"Subtype: {sig['subtype']}",
        f"Invariant: {sig['core_state_or_invariant']}",
        f"Time: {sig['time_complexity']}",
        f"Space: {sig['space_complexity']}",
        "Evidence: " + "; ".join(json.loads(sig["code_evidence"])),
        "DS: " + "; ".join(json.loads(sig["data_structures"])),
    ])


def _tag_text(prow, sig, core_invariant: str) -> str:
    tags = ", ".join(as_list(prow["tags"]))
    return "\n".join([
        f"Tags: {tags}",
        f"MappedFamily: {sig['parent_family']}",
        f"EditorialSketch: {core_invariant}",
    ])


def main() -> None:
    cfg = load_config()
    sigs = read_parquet(interim(cfg, "solution_signatures.parquet"))
    if sigs.empty:
        print("[s07] 无 signature，跳过")
        return
    sigs = sigs[sigs["kept"]].reset_index(drop=True)
    if sigs.empty:
        print("[s07] 无 kept signature，跳过")
        return

    problems = read_parquet(interim(cfg, "problems_clean.parquet")).set_index("problem_id")
    sketch = read_parquet(interim(cfg, "editorial_sketch.parquet"))
    sketch_idx = sketch.set_index("problem_id") if not sketch.empty else None

    enc = Encoder(
        cfg.embedding.model,
        cfg.embedding.dim,
        cfg.embedding.get("backend", "auto"),
        trust_remote_code=bool(cfg.embedding.get("trust_remote_code", False)),
    )
    print(f"[s07] encoder={enc.kind} dim={enc.dim}")

    p_texts, s_texts, t_texts, index = [], [], [], []
    for _, sig in sigs.iterrows():
        pid = str(sig["problem_id"])
        if pid not in problems.index:
            continue
        prow = problems.loc[pid]
        core_inv = ""
        if sketch_idx is not None and pid in sketch_idx.index:
            core_inv = sketch_idx.loc[pid]["core_invariant"]
        p_texts.append(_problem_text(prow))
        s_texts.append(_solution_text(sig))
        t_texts.append(_tag_text(prow, sig, core_inv))
        index.append(
            {
                "solution_id": sig["solution_id"],
                "problem_id": pid,
                # 用 signature(读代码)的 family 作 canonical（归一到受控 8 类），
                # 而非 tag 映射的 problem_family —— 后者与 editorial 仅 ~51% 一致，
                # 是 editorial_consistency 崩塌的根因。kept 池内 sig 与 editorial family 100% 一致。
                "problem_family": canonicalize_family(sig["parent_family"]),
                "tag_family": sig["problem_family"],
                "subtype": sig["subtype"],
                "confidence": sig["confidence"],
            }
        )

    Ep = _l2(enc.encode(p_texts))
    Es = _l2(enc.encode(s_texts))
    Et = _l2(enc.encode(t_texts))
    w = cfg.embedding.weights
    emb = _l2(w.problem * Ep + w.solution * Es + w.tag * Et)

    # 可选 PCA/SVD 压维加速聚类（文档"维度、归一化与融合建议"）
    pca_dim = cfg.embedding.get("pca_dim")
    if pca_dim and emb.shape[0] > pca_dim and emb.shape[1] > pca_dim:
        from sklearn.decomposition import PCA

        emb = PCA(n_components=int(pca_dim), random_state=cfg.seed).fit_transform(emb)
        emb = _l2(emb)
        print(f"[s07] PCA 压维到 {pca_dim}")

    np.save(resolve_path(str(interim(cfg, "embeddings.npy"))), emb.astype(np.float32))
    # 单独保存 problem-only 向量，供 s09 做"表面相似"判断（hard negative 跨 family）
    np.save(resolve_path(str(interim(cfg, "emb_problem.npy"))), Ep.astype(np.float32))
    write_parquet(pd.DataFrame(index), interim(cfg, "emb_index.parquet"))
    print(f"[s07] 编码 {emb.shape[0]} 条向量，维度 {emb.shape[1]}")


if __name__ == "__main__":
    main()
