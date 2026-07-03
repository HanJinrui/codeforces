"""s10: 质检指标 + 最终产物。

算 positive_purity 与 solution_signature_agreement（MVP 仅记录不拦截），
按报告 schema 写出 candidate_clusters_v1.jsonl。

产物：output/candidate_clusters_v1.jsonl
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.schema import canonicalize_family, canonicalize_subtype, normalize_subtype
from src.utils.io import interim, output, read_jsonl, read_parquet, write_jsonl

# 细标签里要丢掉的停用词（让 medoid 机制名更短、更可区分）
_LABEL_STOP = {
    "for", "with", "the", "of", "a", "an", "on", "by", "to", "and", "in",
    "using", "based", "via", "over", "from", "into", "per", "at", "as",
}


def _fine_label(pos_sids: list[str], sigs, fallback: str) -> str:
    """用簇内 medoid(pos_sids[0]，s09 强制纳入)的 LLM 原始机制名做细标签。

    canonicalize_subtype 把 200+ 种 LLM 写法压成少数兜底大类(generic_dp/greedy)，
    导致 8 个不同机制的簇共用一个粗名、看起来重复。这里改用 medoid 的 subtype_raw
    取前若干有效词作显示标签，让真实技能多样性显出来。canonical 仍保留供指标使用。
    """
    if not pos_sids or pos_sids[0] not in sigs.index:
        return fallback
    raw = str(sigs.loc[pos_sids[0]].get("subtype_raw") or "")
    n = normalize_subtype(raw)
    if not n or n == "unknown":
        return fallback
    toks = [t for t in n.split("_") if t and t not in _LABEL_STOP]
    return "_".join(toks[:4]) or fallback


def _agree_eq(sub_a: str, sub_b: str) -> float:
    """同 family 前提下：subtype 相同 1.0，否则 0.5。"""
    return 1.0 if sub_a == sub_b else 0.5


def _agree_list(sub: str, esubs: list[str], same_family: bool) -> float:
    if not same_family:
        return 0.0
    if not esubs:
        return 0.5
    return 1.0 if sub in esubs else 0.5


def main() -> None:
    cfg = load_config()
    clusters = read_jsonl(interim(cfg, "cluster_samples.jsonl"))
    if not clusters:
        write_jsonl([], output(cfg, "candidate_clusters_v1.jsonl"))
        print("[s10] 无簇，写出空产物")
        return

    emb = np.load(resolve_path(str(interim(cfg, "embeddings.npy"))))
    emb_index = read_parquet(interim(cfg, "emb_index.parquet")).reset_index(drop=True)
    row_of = {sid: i for i, sid in enumerate(emb_index["solution_id"])}

    sigs = read_parquet(interim(cfg, "solution_signatures.parquet")).set_index("solution_id")
    static = read_parquet(interim(cfg, "static_feats.parquet")).set_index("solution_id")
    sketch = read_parquet(interim(cfg, "editorial_sketch.parquet"))
    sketch_idx = sketch.set_index("problem_id") if not sketch.empty else None

    q = cfg.quality
    now = dt.date.today().isoformat()
    final, n_pass = [], 0

    for c in clusters:
        pos_sids = c.get("_positive_solution_ids", [])
        target_sub = c["target_subtype"]  # canonical dominant，供 subtype_consistency 等指标使用
        family = c["parent_family"]

        # 清理：uncovered 不是目标 family，直接剔除（④）
        if canonicalize_family(family) == "uncovered":
            continue

        # avg_intra_positive_cosine
        rows = [row_of[s] for s in pos_sids if s in row_of]
        if len(rows) >= 2:
            M = emb[rows]
            sims = M @ M.T
            iu = np.triu_indices(len(rows), k=1)
            avg_cos = float(np.mean(sims[iu]))
        else:
            avg_cos = 1.0

        # subtype_consistency
        subs = [sigs.loc[s]["subtype"] for s in pos_sids if s in sigs.index]
        subtype_consistency = (
            sum(1 for x in subs if x == target_sub) / len(subs) if subs else 0.0
        )

        # editorial_consistency + signature agreement（逐正例平均）
        ed_hits, agr_static_llm, agr_llm_ed, agr_static_ed, m = 0, [], [], [], 0
        for s in pos_sids:
            if s not in sigs.index:
                continue
            m += 1
            srow = sigs.loc[s]
            pid = str(srow["problem_id"])
            # 统一用受控词表比对，避免纯命名差异被误判为分歧
            llm_sub = canonicalize_subtype(srow["subtype"])
            static_sub = canonicalize_subtype(
                static.loc[s]["subtype_guess"] if s in static.index else "unknown"
            )
            target_sub_c = canonicalize_subtype(target_sub)

            if sketch_idx is not None and pid in sketch_idx.index:
                ed_family = canonicalize_family(sketch_idx.loc[pid]["sketch_parent_family"])
                ed_subs = [
                    canonicalize_subtype(x)
                    for x in json.loads(sketch_idx.loc[pid]["candidate_subtypes"])
                ]
            else:
                ed_family, ed_subs = "", []
            same_fam = ed_family == family

            if same_fam and (target_sub_c in ed_subs or not ed_subs):
                ed_hits += 1
            agr_static_llm.append(_agree_eq(static_sub, llm_sub))
            agr_llm_ed.append(_agree_list(llm_sub, ed_subs, same_fam))
            agr_static_ed.append(_agree_list(static_sub, ed_subs, same_fam))

        editorial_consistency = ed_hits / m if m else 0.0
        positive_purity = (
            0.5 * max(0.0, avg_cos)
            + 0.3 * subtype_consistency
            + 0.2 * editorial_consistency
        )
        aw = q.get("agreement_weights")
        w_sl = float(aw.get("static_llm", 0.4)) if aw else 0.4
        w_le = float(aw.get("llm_editorial", 0.4)) if aw else 0.4
        w_se = float(aw.get("static_editorial", 0.2)) if aw else 0.2
        signature_agreement = (
            w_sl * np.mean(agr_static_llm or [0])
            + w_le * np.mean(agr_llm_ed or [0])
            + w_se * np.mean(agr_static_ed or [0])
        )

        gate_passed = (
            positive_purity >= q.positive_purity_min
            and signature_agreement >= q.signature_agreement_min
            and len(c["positive_examples"]) >= cfg.samples.n_positive
            and len(c["hard_negatives"]) >= cfg.samples.n_hard_negative
        )
        if gate_passed:
            n_pass += 1
        if q.enforce_gates and not gate_passed:
            continue

        # editorial 摘要：取簇内第一个正例所属题的 sketch core_invariant
        editorial_excerpt = ""
        for s in pos_sids:
            if s in sigs.index:
                pid = str(sigs.loc[s]["problem_id"])
                if sketch_idx is not None and pid in sketch_idx.index:
                    editorial_excerpt = str(sketch_idx.loc[pid]["core_invariant"])[:200]
                    break

        # 平均正例置信度，用于 borderline 抽查判定
        pos_confs = [float(sigs.loc[s]["confidence"]) for s in pos_sids if s in sigs.index]
        avg_pos_conf = float(np.mean(pos_confs)) if pos_confs else 0.0

        # 细标签：用 medoid 的 LLM 机制名，让显示层显出真实技能多样性（canonical 留作 metric 字段）
        fine_sub = _fine_label(pos_sids, sigs, target_sub)
        parts = str(c["cluster_id"]).split("|")
        fine_cluster_id = f"{parts[0]}|{fine_sub}|{parts[-1]}" if len(parts) >= 3 else c["cluster_id"]

        final.append(
            {
                "cluster_id": fine_cluster_id,
                "version": "v1.0.0",
                "created_at": now,
                "_avg_pos_conf": round(avg_pos_conf, 4),
                "dataset_revisions": {
                    "open-r1/codeforces": cfg.revisions.get("codeforces"),
                    "open-r1/codeforces-submissions": cfg.revisions.get("submissions"),
                    "open-r1/codeforces-cots": cfg.revisions.get("cots"),
                },
                "parent_family": family,
                "target_subtype": fine_sub,
                "target_subtype_canonical": target_sub,
                "source_policy": {
                    "problem_table": "open-r1/codeforces:verifiable/train",
                    "accepted_pool": "open-r1/codeforces-submissions:selected_accepted/train",
                    "incorrect_pool": "open-r1/codeforces-submissions:selected_incorrect/train",
                    "cot_pool": "open-r1/codeforces-cots:solutions_w_editorials",
                },
                "positive_examples": c["positive_examples"],
                "hard_negatives": c["hard_negatives"],
                "small_model_failures": c["small_model_failures"],
                "positive_constraints": c.get("positive_constraints", {}),
                "editorial_excerpt_summary": editorial_excerpt,
                "validation_status": "unverified",
                "generated_tests_checked": False,
                "cluster_quality": {
                    "solution_signature_agreement": round(float(signature_agreement), 4),
                    "positive_purity": round(float(positive_purity), 4),
                    "avg_intra_positive_cosine": round(float(avg_cos), 4),
                    "subtype_consistency": round(float(subtype_consistency), 4),
                    "editorial_consistency": round(float(editorial_consistency), 4),
                    "gate_passed": bool(gate_passed),
                    "manual_audit": "pending",
                },
                "reproducibility": {
                    "embedding_model": cfg.embedding.model,
                    "clustering": "kmeans_then_hdbscan" if cfg.cluster.use_hdbscan else "kmeans",
                    "random_seed": cfg.seed,
                    "data_source": "fixtures" if cfg.mvp.use_fixtures else "huggingface",
                },
            }
        )

    # ---- 人工抽查清单（文档"质检门槛与拒绝规则"节）----
    audit = _build_audit_list(final, q, cfg.seed)
    # 写出前移除内部辅助字段
    for c in final:
        c.pop("_avg_pos_conf", None)

    write_jsonl(final, output(cfg, "candidate_clusters_v1.jsonl"))
    write_jsonl(audit, output(cfg, "manual_audit_list.jsonl"))
    enough = "达标" if len(final) >= q.final_min_clusters else f"不足(<{q.final_min_clusters})"
    print(
        f"[s10] 写出 {len(final)} 个簇 -> data/output/candidate_clusters_v1.jsonl "
        f"(通过硬门槛 {n_pass}/{len(clusters)}, enforce_gates={q.enforce_gates}, 最终数量{enough})"
    )
    print(f"[s10] 人工抽查清单 {len(audit)} 个簇 -> data/output/manual_audit_list.jsonl")


def _build_audit_list(final: list[dict], q, seed: int) -> list[dict]:
    import random

    rng = random.Random(seed)
    selected: dict[str, str] = {}  # cluster_id -> reason

    # 1) borderline：平均正例置信度落在 [low, high]
    for c in final:
        conf = c.get("_avg_pos_conf", 0.0)
        if q.audit_borderline_low <= conf <= q.audit_borderline_high:
            selected[c["cluster_id"]] = "borderline_confidence"

    # 2) 每 family 至少抽 audit_min_per_family 个
    by_fam: dict[str, list[dict]] = {}
    for c in final:
        by_fam.setdefault(c["parent_family"], []).append(c)
    for fam, lst in by_fam.items():
        picks = rng.sample(lst, min(q.audit_min_per_family, len(lst)))
        for c in picks:
            selected.setdefault(c["cluster_id"], "family_quota")

    # 3) 全量 audit_sample_frac 随机抽样
    k = max(0, int(round(len(final) * q.audit_sample_frac)))
    for c in rng.sample(final, min(k, len(final))):
        selected.setdefault(c["cluster_id"], "random_sample")

    return [
        {"cluster_id": cid, "reason": reason, "manual_audit": "pending"}
        for cid, reason in selected.items()
    ]


if __name__ == "__main__":
    main()
