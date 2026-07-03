"""成本/时间估算器（dry-run，不调用任何付费 API / 不跑 Qwen）。

在真正开工前回答两个问题：
1. deepseek 标注要花多少 token / 多少钱？（朴素全标 vs 优化"只标代表"）
2. 第二轮 Qwen 真跑大概要多久？

做法：跑完全免费的 s01-s04（过滤+代表解+静态特征），用本地向量做
一次廉价预聚类，然后据此核算"优化策略下到底要标多少条"。
不会调用 deepseek，也不会跑 Qwen。

产物：data/output/cost_estimate.json + 终端报告
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from src.config import load_config
from src.llm.prompts import (
    build_editorial_sketch_messages,
    build_solution_signature_messages,
)
from src.utils.io import as_list, interim, output, read_parquet, write_jsonl


def _ensure_cheap_artifacts(cfg) -> None:
    """若缺少免费产物则跑 s01-s04（都不调 LLM）。"""
    from src.pipeline import (
        s01_ingest,
        s02_filter_problems,
        s03_select_accepted,
        s04_static_features,
    )

    if not interim(cfg, "static_feats.parquet").exists():
        print("[estimate] 缺免费产物，先跑 s01-s04 ...")
        s01_ingest.main()
        s02_filter_problems.main()
        s03_select_accepted.main()
        s04_static_features.main()


def _ntok(text: str, cpt: float) -> int:
    return int(len(text or "") / cpt)


def _messages_chars(messages: list[dict]) -> int:
    return sum(len(m.get("content", "")) for m in messages)


def _norm_code(src: str) -> str:
    return "".join((src or "").split())


def _cheap_precluster(cfg, sols: pd.DataFrame) -> pd.DataFrame:
    """用本地廉价向量(题面+原始代码+tags+静态提示)在 family 内预聚类。

    不依赖 deepseek 签名，纯粹为了核算"要标多少代表"。
    """
    from src.pipeline.s07_embed import Encoder
    from sklearn.cluster import KMeans

    enc = Encoder(cfg.embedding.model, cfg.embedding.dim, cfg.embedding.get("backend", "auto"))
    texts = [
        f"{r['statement'][:1500]}\nTAGS:{r['tags_str']}\n{r['static_hint']}\nCODE:\n{r['source'][:3000]}"
        for _, r in sols.iterrows()
    ]
    X = np.asarray(
        enc.encode(texts) if enc.kind == "sentence-transformers" else enc.encode(texts)
    )
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)

    sols = sols.reset_index(drop=True)
    sols["precluster"] = -1
    cid = 0
    for fam, grp in sols.groupby("problem_family"):
        idx = grp.index.tolist()
        n = len(idx)
        if n <= 2:
            for i in idx:
                sols.loc[i, "precluster"] = cid
            cid += 1
            continue
        k = int(np.clip(round(np.sqrt(n / 2)), 2, cfg.cluster.kmeans_k_max))
        k = min(k, n)
        labels = KMeans(n_clusters=k, n_init=10, random_state=cfg.seed).fit(X[idx]).labels_
        for local, lab in zip(idx, labels):
            sols.loc[local, "precluster"] = cid + int(lab)
        cid += k
    return sols


def main() -> None:
    cfg = load_config()
    est = cfg.estimate
    cpt = est.chars_per_token
    out_tok = est.out_tokens_per_call

    _ensure_cheap_artifacts(cfg)

    problems = read_parquet(interim(cfg, "problems_clean.parquet"))
    acc = read_parquet(interim(cfg, "accepted_repr.parquet"))
    static = read_parquet(interim(cfg, "static_feats.parquet")).set_index("solution_id")
    pidx = problems.set_index("problem_id")

    if acc.empty or problems.empty:
        print("[estimate] 无数据，先确认 s01-s04 是否产出")
        return

    # 组装每个解的辅助字段
    rows = []
    for _, r in acc.iterrows():
        sid, pid = r["solution_id"], str(r["problem_id"])
        if pid not in pidx.index:
            continue
        prow = pidx.loc[pid]
        srow = static.loc[sid] if sid in static.index else None
        rows.append(
            {
                "solution_id": sid,
                "problem_id": pid,
                "problem_family": prow["family"],
                "statement": prow["statement"],
                "tags_str": ", ".join(as_list(prow["tags"])),
                "language": r["language"],
                "source": str(r.get("source", "")),
                "time_limit": prow.get("time_limit"),
                "memory_limit": prow.get("memory_limit"),
                "static_hint": srow["static_hint"] if srow is not None else "",
                "static_feature_score": float(srow["static_feature_score"]) if srow is not None else 0.0,
                "code_hash": hashlib.md5(_norm_code(str(r.get("source", ""))).encode()).hexdigest(),
            }
        )
    sols = pd.DataFrame(rows)

    n_problems = problems["problem_id"].nunique()
    n_solutions = len(sols)

    # ---- 朴素策略：每题 1 次 sketch + 每解 1 次 signature ----
    naive_sketch_in = 0
    for _, p in problems.iterrows():
        msgs = build_editorial_sketch_messages(
            p["statement"], p["editorial"], as_list(p["tags"]), p.get("rating")
        )
        naive_sketch_in += _ntok("".join(m["content"] for m in msgs), cpt)
    naive_sig_in = 0
    for _, s in sols.iterrows():
        msgs = build_solution_signature_messages(
            s["statement"], s["source"], s["language"],
            s["time_limit"], s["memory_limit"], s["static_hint"],
        )
        naive_sig_in += _ntok("".join(m["content"] for m in msgs), cpt)

    naive_calls = n_problems + n_solutions
    naive_in = naive_sketch_in + naive_sig_in
    naive_out = naive_calls * out_tok

    # ---- 优化策略：去重 + 静态采信 + 只标代表 ----
    work = sols.copy()
    n_before_dedup = len(work)
    if est.dedup_near_duplicates:
        work = work.sort_values("static_feature_score", ascending=False)
        work = work.drop_duplicates(subset=["problem_id", "code_hash"], keep="first")
    n_after_dedup = len(work)

    # 静态强一致直接采信，不送 LLM
    trusted = work[work["static_feature_score"] >= est.static_trust_threshold]
    ambiguous = work[work["static_feature_score"] < est.static_trust_threshold]

    # 预聚类后每簇只取若干代表（在"模糊"集合里取，trusted 不必再标）
    work = _cheap_precluster(cfg, work)
    rep_cap = est.representatives_per_cluster
    reps = []
    for _, grp in work.groupby("precluster"):
        amb = grp[grp["static_feature_score"] < est.static_trust_threshold]
        amb = amb.sort_values("static_feature_score")  # 越不确定越优先标
        reps.append(amb.head(rep_cap))
    rep_df = pd.concat(reps) if reps else work.head(0)

    opt_sig_in = 0
    for _, s in rep_df.iterrows():
        msgs = build_solution_signature_messages(
            s["statement"], s["source"], s["language"],
            s["time_limit"], s["memory_limit"], s["static_hint"],
        )
        opt_sig_in += _ntok("".join(m["content"] for m in msgs), cpt)
    opt_label_problems = rep_df["problem_id"].nunique()
    opt_sketch_in = 0
    for pid in rep_df["problem_id"].unique():
        p = pidx.loc[str(pid)]
        msgs = build_editorial_sketch_messages(
            p["statement"], p["editorial"], as_list(p["tags"]), p.get("rating")
        )
        opt_sketch_in += _ntok("".join(m["content"] for m in msgs), cpt)

    opt_calls = opt_label_problems + len(rep_df)
    opt_in = opt_sketch_in + opt_sig_in
    opt_out = opt_calls * out_tok

    # ---- Qwen 第二轮时间 ----
    qwen_problems = est.qwen_target_clusters * est.qwen_problems_per_cluster
    qwen_gens = qwen_problems * est.qwen_samples_per_problem
    qwen_seconds = qwen_gens * est.qwen_seconds_per_sample / max(1, est.qwen_parallelism)

    def _money(tin: int, tout: int):
        if est.price_in_per_mtok is None or est.price_out_per_mtok is None:
            return None
        return round(tin / 1e6 * est.price_in_per_mtok + tout / 1e6 * est.price_out_per_mtok, 2)

    report = {
        "scope": {
            "data_source": "fixtures" if cfg.mvp.use_fixtures else "huggingface",
            "families": as_list(cfg.mvp.get("families")),
            "n_problems_clean": int(n_problems),
            "n_accepted_solutions": int(n_solutions),
        },
        "naive_label_all": {
            "llm_calls": int(naive_calls),
            "input_tokens": int(naive_in),
            "output_tokens": int(naive_out),
            "total_tokens": int(naive_in + naive_out),
            "est_usd": _money(naive_in, naive_out),
        },
        "optimized_deepseek_only": {
            "dedup": f"{n_before_dedup} -> {n_after_dedup}",
            "trusted_by_static": int(len(trusted)),
            "ambiguous_need_llm": int(len(ambiguous)),
            "representatives_labeled": int(len(rep_df)),
            "sketch_problems": int(opt_label_problems),
            "llm_calls": int(opt_calls),
            "input_tokens": int(opt_in),
            "output_tokens": int(opt_out),
            "total_tokens": int(opt_in + opt_out),
            "est_usd": _money(opt_in, opt_out),
        },
        "savings": {
            "token_reduction_x": round((naive_in + naive_out) / max(1, opt_in + opt_out), 1),
            "call_reduction_x": round(naive_calls / max(1, opt_calls), 1),
        },
        "qwen_round2": {
            "problems": int(qwen_problems),
            "generations": int(qwen_gens),
            "est_minutes": round(qwen_seconds / 60, 1),
            "assumptions": {
                "samples_per_problem": est.qwen_samples_per_problem,
                "seconds_per_sample": est.qwen_seconds_per_sample,
                "parallelism": est.qwen_parallelism,
            },
        },
    }

    write_jsonl([report], output(cfg, "cost_estimate.json"))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
