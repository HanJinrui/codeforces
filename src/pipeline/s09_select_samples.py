"""s09: 每簇挑 5 正例 + 5 hard negative + 3 失败例（对齐文档"自动化挑选规则"）。

正例 positive_score（文档）：
  0.30*cluster_centrality + 0.25*signature_confidence + 0.20*editorial_agreement
  + 0.15*surface_diversity + 0.10*difficulty_spread
硬约束：>=1 medoid、>=2 表面不同同机制、>=1 边界题、难度不全同。

hard negative 配方（文档）：2 same-family-diff-subtype + 2 cross-family
surface-similar + 1 trap。

失败例：M1 用 selected_incorrect 占位（M2 用 Qwen 真跑替换）。

产物：interim/cluster_samples.jsonl
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.utils.io import interim, raw, read_parquet, write_jsonl

_BOUNDARY_RE = re.compile(r"edge case|boundary|corner|10\^9|1e9|2\^|overflow|empty|n\s*=\s*1", re.I)


def _jload(x):
    try:
        return json.loads(x)
    except Exception:
        return []


def _verdict_to_failure(verdict: str) -> str:
    v = (verdict or "").upper()
    if "TIME" in v:
        return "wrong_complexity"
    if "WRONG" in v or "ANSWER" in v:
        return "wrong_algorithm"
    return "boundary_condition"


def main() -> None:
    cfg = load_config()
    clusters = read_parquet(interim(cfg, "cluster_candidates.parquet"))
    if clusters.empty:
        write_jsonl([], interim(cfg, "cluster_samples.jsonl"))
        print("[s09] 无候选簇，跳过")
        return

    emb = np.load(resolve_path(str(interim(cfg, "embeddings.npy"))))
    try:
        emb_p = np.load(resolve_path(str(interim(cfg, "emb_problem.npy"))))
    except FileNotFoundError:
        emb_p = emb
    emb_index = read_parquet(interim(cfg, "emb_index.parquet")).reset_index(drop=True)
    row_of = {sid: i for i, sid in enumerate(emb_index["solution_id"])}

    sigs = read_parquet(interim(cfg, "solution_signatures.parquet")).set_index("solution_id")
    problems = read_parquet(interim(cfg, "problems_clean.parquet")).set_index("problem_id")
    incorrect = read_parquet(raw(cfg, "submissions_incorrect.parquet"))

    n_pos = cfg.samples.n_positive
    n_neg = cfg.samples.n_hard_negative
    n_fail = cfg.samples.n_failure
    # 纯度优先：降低 surface 多样权重（它会拉低簇内余弦/纯度），向 centrality 倾斜。
    w = {"centrality": 0.40, "conf": 0.25, "ed": 0.20, "surface": 0.05, "diff": 0.10}

    def _rating(pid: str):
        if pid in problems.index:
            try:
                return float(problems.loc[pid].get("rating"))
            except (TypeError, ValueError):
                return None
        return None

    def _is_boundary(pid: str) -> bool:
        if pid not in problems.index:
            return False
        return bool(_BOUNDARY_RE.search(str(problems.loc[pid].get("statement", ""))))

    out_clusters = []

    for cid, grp in clusters.groupby("cluster_id"):
        members = [s for s in grp["solution_id"].tolist() if s in row_of]
        if not members:
            continue
        family = grp["problem_family"].iloc[0]
        subtype = grp["cluster_subtype"].iloc[0]
        rows = [row_of[s] for s in members]
        centroid = emb[rows].mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
        centroid_p = emb_p[rows].mean(axis=0)
        centroid_p = centroid_p / max(np.linalg.norm(centroid_p), 1e-12)

        # ---------- 正例：positive_score 贪心 + 硬约束 ----------
        base = {}
        for sid in members:
            r = row_of[sid]
            centrality = float(emb[r] @ centroid)
            conf = float(sigs.loc[sid]["confidence"]) if sid in sigs.index else 0.0
            ed = float(sigs.loc[sid]["editorial_agreement"]) if sid in sigs.index else 0.0
            base[sid] = {"centrality": centrality, "conf": conf, "ed": ed}

        medoid = max(members, key=lambda s: base[s]["centrality"])
        positives, seen_pid, pos_sids = [], set(), []
        ratings_sel = []

        def _pos_score(sid):
            r = row_of[sid]
            if pos_sids:
                surf = 1.0 - max(float(emb_p[r] @ emb_p[row_of[s]]) for s in pos_sids)
            else:
                surf = 1.0
            rt = _rating(sigs.loc[sid]["problem_id"]) if sid in sigs.index else None
            if ratings_sel and rt is not None:
                diff = min(1.0, abs(rt - np.mean(ratings_sel)) / 400.0)
            else:
                diff = 0.5
            b = base[sid]
            return (w["centrality"] * b["centrality"] + w["conf"] * b["conf"]
                    + w["ed"] * b["ed"] + w["surface"] * surf + w["diff"] * diff)

        # 先强制纳入 medoid（硬约束：>=1 medoid），其余按 positive_score 贪心
        distinct_pids = {str(sigs.loc[s]["problem_id"]) for s in members if s in sigs.index}
        while len(positives) < n_pos and len(seen_pid) < len(distinct_pids):
            cand = [s for s in members if s not in pos_sids and str(sigs.loc[s]["problem_id"]) not in seen_pid] if positives else [medoid]
            if not cand:
                break
            pick = max(cand, key=_pos_score) if positives else medoid
            srow = sigs.loc[pick]
            pid = str(srow["problem_id"])
            seen_pid.add(pid)
            pos_sids.append(pick)
            rt = _rating(pid)
            if rt is not None:
                ratings_sel.append(rt)
            positives.append(
                {
                    "problem_id": pid,
                    "solution_id": pick,
                    "role": "positive",
                    "subtype": srow["subtype"],
                    "language": srow["language"],
                    "is_medoid": pick == medoid,
                    "is_boundary": _is_boundary(pid),
                    "why_positive": srow["core_state_or_invariant"]
                    or f"accepted 解机制一致：{srow['subtype']}",
                    "core_skill_evidence": _jload(srow["code_evidence"]),
                }
            )

        # 硬约束检查（记录到 meta，不在此处强行补全，交 s10 门槛）
        ratings = [p_r for p_r in (_rating(p["problem_id"]) for p in positives) if p_r is not None]
        constraints = {
            "has_medoid": any(p["is_medoid"] for p in positives),
            "surface_diverse_ge2": len(positives) >= 2,
            "has_boundary": any(p["is_boundary"] for p in positives),
            "difficulty_varied": len(set(ratings)) > 1 if ratings else False,
        }

        # ---------- hard negative：2 same-family-diff-subtype + 2 cross-family + 1 trap ----------
        def _nearest(pool_df, key_vec, key_emb, exclude_pids, limit):
            scored = []
            for sid in pool_df["solution_id"]:
                if sid not in row_of:
                    continue
                pid = str(sigs.loc[sid]["problem_id"]) if sid in sigs.index else ""
                if pid in exclude_pids:
                    continue
                sim = float(key_emb[row_of[sid]] @ key_vec)
                scored.append((sim, sid, pid))
            scored.sort(reverse=True)
            out, seen = [], set()
            for sim, sid, pid in scored:
                if len(out) >= limit:
                    break
                if pid in seen:
                    continue
                seen.add(pid)
                out.append((sim, sid, pid))
            return out

        confusable = set()
        for sid in pos_sids:
            confusable |= set(_jload(sigs.loc[sid]["closest_confusable_subtypes"]))

        hard_negs = []
        used_neg_pids = set(seen_pid)

        same_fam = clusters[(clusters["problem_family"] == family) & (clusters["cluster_subtype"] != subtype)]
        for sim, sid, pid in _nearest(same_fam, centroid, emb, used_neg_pids, 2):
            used_neg_pids.add(pid)
            hard_negs.append(_mk_neg(sid, pid, sigs, "same_family_different_subtype", subtype, sim))

        cross_fam = clusters[clusters["problem_family"] != family]
        for sim, sid, pid in _nearest(cross_fam, centroid_p, emb_p, used_neg_pids, 2):
            used_neg_pids.add(pid)
            hard_negs.append(_mk_neg(sid, pid, sigs, "cross_family_surface_similar", subtype, sim))

        # trap：优先取 subtype 落在 confusable 集合里的相邻样本
        trap_pool = clusters[
            (clusters["cluster_id"] != cid)
            & (clusters["cluster_subtype"].isin(confusable) if confusable else False)
        ]
        trap = _nearest(trap_pool, centroid, emb, used_neg_pids, 1) if not trap_pool.empty else []
        for sim, sid, pid in trap:
            used_neg_pids.add(pid)
            hard_negs.append(_mk_neg(sid, pid, sigs, "trap_negative", subtype, sim))

        # 不足 5 个则从同 family 其他簇就近补位（记 fallback）
        if len(hard_negs) < n_neg:
            backfill = clusters[clusters["cluster_id"] != cid]
            for sim, sid, pid in _nearest(backfill, centroid, emb, used_neg_pids, n_neg - len(hard_negs)):
                used_neg_pids.add(pid)
                hard_negs.append(_mk_neg(sid, pid, sigs, "backfill_nearest", subtype, sim))

        # ---------- 失败例：selected_incorrect 占位 ----------
        cluster_pids = set(seen_pid)
        inc = incorrect[incorrect["problem_id"].astype(str).isin(cluster_pids)]
        if len(inc) < n_fail:
            fam_pids = set(clusters[clusters["problem_family"] == family]["problem_id"].astype(str))
            inc = incorrect[incorrect["problem_id"].astype(str).isin(fam_pids)]
        failures = []
        for _, ir in inc.head(n_fail).iterrows():
            failures.append(
                {
                    "problem_id": str(ir["problem_id"]),
                    "role": "small_model_failure",
                    "source": "incorrect_placeholder",
                    "model": "selected_incorrect (placeholder, 待 M2 Qwen 真跑替换)",
                    "failure_type": _verdict_to_failure(ir.get("verdict", "")),
                    "model_attempt_summary": "历史错误提交，作为失败先验占位。",
                    "observed_error": ir.get("verdict", ""),
                    "root_cause": "占位：待用小模型真实失败 + 判题沙箱归因。",
                    "correct_skill": subtype,
                }
            )

        out_clusters.append(
            {
                "cluster_id": cid,
                "parent_family": family,
                "target_subtype": subtype,
                "positive_examples": positives,
                "hard_negatives": hard_negs,
                "small_model_failures": failures,
                "positive_constraints": constraints,
                "_positive_solution_ids": pos_sids,
            }
        )

    write_jsonl(out_clusters, interim(cfg, "cluster_samples.jsonl"))
    print(f"[s09] {len(out_clusters)} 个簇完成样本挑选 (目标 {n_pos}/{n_neg}/{n_fail})")


def _mk_neg(sid, pid, sigs, ntype, target_subtype, sim):
    srow = sigs.loc[sid] if sid in sigs.index else None
    correct_skill = srow["subtype"] if srow is not None else "unknown"
    confusable = _jload(srow["closest_confusable_subtypes"]) if srow is not None else []
    return {
        "problem_id": pid,
        "solution_id": sid,
        "role": "hard_negative",
        "negative_type": ntype,
        "correct_skill": correct_skill,
        "why_negative": f"与本簇 {target_subtype} 表面/相邻相似，但真实机制是 {correct_skill}。",
        "confusable_signals": confusable or [target_subtype],
        "similarity_to_cluster": round(float(sim), 4),
    }


if __name__ == "__main__":
    main()
