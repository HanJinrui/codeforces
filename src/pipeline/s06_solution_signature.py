"""s06: solution signature（deepseek 读 code）+ confidence 融合 + 阈值过滤。

confidence = 0.35*static + 0.35*llm + 0.20*editorial_agreement + 0.10*constraint_fit
保留 confidence >= 阈值的样本（kept=True）。

产物：interim/solution_signatures.parquet（含 kept 标记，下游用 kept 过滤）
"""
from __future__ import annotations

import json
import re

import pandas as pd

from src.config import load_config
from src.llm.client import LLMClient
from src.llm.prompts import build_solution_signature_messages
from src.schema import (
    SolutionSignature,
    canonicalize_family,
    canonicalize_subtype,
    normalize_subtype,
    safe_parse,
)
from src.utils.io import interim, read_parquet, write_parquet


def _agreement(sig_family: str, sig_subtype: str, sketch_family: str, sketch_subs: list[str]) -> float:
    if not sketch_family:
        return 0.5
    if sig_family != sketch_family:
        return 0.0
    # 先按受控规范子类型比对（"Interval DP" 与 "interval dp optimization" 归为同类）
    cs = canonicalize_subtype(sig_subtype)
    canon_subs = [canonicalize_subtype(x) for x in (sketch_subs or [])]
    if cs and cs != "unknown" and cs in canon_subs:
        return 1.0
    ns = normalize_subtype(sig_subtype)
    norm_subs = [normalize_subtype(x) for x in (sketch_subs or [])]
    if ns and ns in norm_subs:
        return 1.0
    # 词级重叠给部分分（容忍措辞差异，如 "bitmask dp" vs "dp bitmask subset"）
    toks = set(ns.split("_"))
    for s in norm_subs:
        if toks & set(s.split("_")):
            return 0.7
    return 0.5


def _cx_class(cx: str) -> str:
    """把复杂度字符串归一到一个量级类别。"""
    s = (cx or "").lower().replace(" ", "")
    if "2^n" in s or "2**n" in s or "1<<" in s or "n!" in s:
        return "exp"
    if "n^3" in s or "n*n*n" in s or "n3" in s:
        return "cubic"
    if "n^2" in s or "n*n" in s or "n2" in s:
        return "quad"
    if "nlog" in s or "logn" in s and "n" in s:
        return "nlogn"
    if "nlogn" in s:
        return "nlogn"
    if s in ("o(n)", "o(n+m)", "o(n+q)") or re.fullmatch(r"o\(n\+?\w*\)", s or ""):
        return "linear"
    if "log" in s:
        return "log"
    if "o(1)" in s:
        return "const"
    return "unknown"


def _constraint_fit(time_complexity: str, expected: str, rating) -> float:
    """复杂度是否满足题面限制与 rating 直觉（文档要求的量化版）。"""
    cx, ex = _cx_class(time_complexity), _cx_class(expected)
    if cx == "unknown":
        return 0.4
    if ex != "unknown":
        if cx == ex:
            return 1.0
        # 与 editorial 复杂度相邻一档算基本合理
        order = ["const", "log", "linear", "nlogn", "quad", "cubic", "exp"]
        try:
            return 0.7 if abs(order.index(cx) - order.index(ex)) == 1 else 0.5
        except ValueError:
            return 0.6
    # 没有 editorial 复杂度时，用 rating 直觉：高 rating 出现指数解更可疑
    try:
        rt = float(rating) if rating is not None else None
    except (TypeError, ValueError):
        rt = None
    if cx == "exp" and rt is not None and rt <= 1700:
        return 0.5
    return 0.75


def _make_mock(feats: dict, subtype_guess: str, static_score: float, language: str, family: str):
    evidence_map = {
        "bitmask": "iterate over subsets via 1<<n",
        "recursion_dfs": "post-order dfs aggregation",
        "adjacency": "adjacency-list graph build",
        "memoization": "memoized recursive transition",
        "digit_dp_signal": "digit position state with tight bound",
        "reverse_range": "reverse capacity loop (0/1 take-once)",
        "interval_loop": "transition by increasing interval length",
        "dp_2d": "2D dp table",
        "dp_1d": "1D rolling dp array",
    }
    evidence = [v for k, v in evidence_map.items() if feats.get(k)][:3] or ["dp transition"]
    ds = [k for k in ("dp_1d", "dp_2d", "heap", "adjacency") if feats.get(k)]

    def mock(_messages):
        return {
            "parent_family": family,
            "subtype": subtype_guess if subtype_guess != "unknown" else "generic",
            "auxiliary_skills": [],
            "core_state_or_invariant": f"dp state consistent with {subtype_guess}",
            "data_structures": ds or ["array"],
            "time_complexity": "",
            "space_complexity": "",
            "code_evidence": evidence,
            "closest_confusable_subtypes": [],
            "llm_reviewer_score": round(0.5 + 0.4 * static_score, 3),
        }

    return mock


def _drop_row(c: dict, w) -> dict:
    """未调用 LLM 的解（static 预过滤 / family 预算外）统一落 drop 行，kept=False。"""
    return {
        "solution_id": c["sid"], "problem_id": c["pid"], "language": c["language"],
        "problem_family": c["problem_family"],
        "parent_family": c["problem_family"],
        "subtype": canonicalize_subtype(c.get("subtype_guess", "unknown")),
        "subtype_raw": c.get("subtype_guess", "unknown"),
        "auxiliary_skills": "[]", "core_state_or_invariant": "",
        "data_structures": "[]", "time_complexity": "", "space_complexity": "",
        "code_evidence": "[]", "closest_confusable_subtypes": "[]",
        "static_feature_score": c["static_score"], "llm_reviewer_score": 0.0,
        "editorial_agreement": 0.0, "constraint_fit": 0.0,
        "confidence": round(w.static_feature_score * c["static_score"], 4),
        "tier": "drop", "kept": False,
    }


def main() -> None:
    cfg = load_config()
    acc = read_parquet(interim(cfg, "accepted_repr.parquet"))
    if acc.empty:
        write_parquet(pd.DataFrame(), interim(cfg, "solution_signatures.parquet"))
        print("[s06] 无代表解，跳过")
        return

    feats = read_parquet(interim(cfg, "static_feats.parquet")).set_index("solution_id")
    problems = read_parquet(interim(cfg, "problems_clean.parquet")).set_index("problem_id")
    sketch = read_parquet(interim(cfg, "editorial_sketch.parquet"))
    sketch_idx = sketch.set_index("problem_id") if not sketch.empty else None

    client = LLMClient(cfg, cache_namespace="solution_signature")
    print(f"[s06] LLM 模式={client.mode}")

    w = cfg.signature.weights
    thr = cfg.signature.confidence_threshold
    audit_low = cfg.signature.get("audit_low_threshold", 0.70)

    # token 预过滤下界：confidence <= w_static*static + (w_llm+w_ed+w_cf)。
    # static_score 低于该下界则即使其余分量全满分也进不了 pool，s06 LLM 调用注定浪费。
    prefilter = bool(cfg.signature.get("static_prefilter", True))
    rest_max = w.llm_reviewer_score + w.editorial_agreement + w.constraint_fit
    pool_floor = (thr - rest_max) / w.static_feature_score if w.static_feature_score else 0.0
    pool_floor = max(0.0, min(1.0, pool_floor))

    # 先批量构建请求；static 不可能入池的解直接预过滤为 drop，不调用 LLM
    requests, ctx, prefiltered = [], [], []
    for _, r in acc.iterrows():
        sid, pid = r["solution_id"], str(r["problem_id"])
        if pid not in problems.index:
            continue
        prow = problems.loc[pid]
        frow = feats.loc[sid] if sid in feats.index else None
        features = json.loads(frow["features_json"]) if frow is not None else {}
        subtype_guess = frow["subtype_guess"] if frow is not None else "unknown"
        static_score = float(frow["static_feature_score"]) if frow is not None else 0.3
        static_hint = frow["static_hint"] if frow is not None else ""

        cdict = {"sid": sid, "pid": pid, "language": r["language"],
                 "problem_family": prow["family"], "static_score": static_score,
                 "subtype_guess": subtype_guess}

        if prefilter and static_score < pool_floor:
            prefiltered.append(cdict)
            continue

        requests.append(
            {
                "cache_key": f"sig::{sid}",
                "messages": build_solution_signature_messages(
                    statement=prow["statement"],
                    code=str(r.get("source", "")),
                    language=r["language"],
                    time_limit=prow.get("time_limit"),
                    memory_limit=prow.get("memory_limit"),
                    static_hint=static_hint,
                ),
                "mock_fn": _make_mock(features, subtype_guess, static_score, r["language"], prow["family"]),
            }
        )
        ctx.append(cdict)

    # ---- family 均衡预算：按 editorial-sketch family 给 s06(贵) 设每类上限 ----
    # 目的：进入 pool 的 8 类数量均衡 + 不为某一类过度标注。kept 要求 sig==sketch family，
    # 故按 sketch family 均衡 s06 调用 ≈ 让 pool 按 signature family 均衡。
    # 组内按 static_score 降序保留（高 static = 更可能入池，省得最少）。0 = 不限。
    sig_budget = int(cfg.mvp.get("per_family_signature_budget") or 0)
    budget_drop: list[dict] = []
    fam_kept: dict = {}
    if sig_budget > 0 and requests:
        from collections import defaultdict

        groups = defaultdict(list)
        for i, c in enumerate(ctx):
            sf = "uncovered"
            if sketch_idx is not None and c["pid"] in sketch_idx.index:
                sf = canonicalize_family(sketch_idx.loc[c["pid"]]["sketch_parent_family"])
            if not sf or sf == "uncovered":
                sf = canonicalize_family(c["problem_family"])
            groups[sf].append(i)
        keep = set()
        for sf, idxs in groups.items():
            idxs.sort(key=lambda i: ctx[i]["static_score"], reverse=True)
            keep.update(idxs[:sig_budget])
            fam_kept[sf] = min(len(idxs), sig_budget)
            for i in idxs[sig_budget:]:
                budget_drop.append(ctx[i])
        requests = [requests[i] for i in range(len(requests)) if i in keep]
        ctx = [ctx[i] for i in range(len(ctx)) if i in keep]

    results = client.chat_json_many(requests)

    rows = []
    # 未调用 LLM 的解（static 预过滤 + family 预算外）统一落 drop 行，不消耗任何 token
    for c in prefiltered + budget_drop:
        rows.append(_drop_row(c, w))
    for c, result in zip(ctx, results):
        sid, pid = c["sid"], c["pid"]
        sig: SolutionSignature = safe_parse(SolutionSignature, result)

        if sketch_idx is not None and pid in sketch_idx.index:
            srow = sketch_idx.loc[pid]
            sketch_family = srow["sketch_parent_family"]
            sketch_subs = json.loads(srow["candidate_subtypes"])
            expected_cx = srow["expected_time_complexity"]
        else:
            sketch_family, sketch_subs, expected_cx = "", [], ""

        rating = problems.loc[pid].get("rating") if pid in problems.index else None
        editorial_agreement = _agreement(sig.parent_family, sig.subtype, sketch_family, sketch_subs)
        constraint_fit = _constraint_fit(sig.time_complexity, expected_cx, rating)
        llm_score = float(result.get("llm_reviewer_score", 0.7) or 0.7)
        static_score = c["static_score"]

        confidence = (
            w.static_feature_score * static_score
            + w.llm_reviewer_score * llm_score
            + w.editorial_agreement * editorial_agreement
            + w.constraint_fit * constraint_fit
        )
        # 文档三档分流
        if confidence >= thr:
            tier = "pool"
        elif confidence >= audit_low:
            tier = "audit"
        else:
            tier = "drop"

        rows.append(
            {
                "solution_id": sid,
                "problem_id": pid,
                "language": c["language"],
                "problem_family": c["problem_family"],
                "parent_family": sig.parent_family,
                "subtype": canonicalize_subtype(sig.subtype),
                "subtype_raw": sig.subtype,
                "auxiliary_skills": json.dumps(sig.auxiliary_skills, ensure_ascii=False),
                "core_state_or_invariant": sig.core_state_or_invariant,
                "data_structures": json.dumps(sig.data_structures, ensure_ascii=False),
                "time_complexity": sig.time_complexity,
                "space_complexity": sig.space_complexity,
                "code_evidence": json.dumps(sig.code_evidence, ensure_ascii=False),
                "closest_confusable_subtypes": json.dumps(
                    sig.closest_confusable_subtypes, ensure_ascii=False
                ),
                "static_feature_score": static_score,
                "llm_reviewer_score": llm_score,
                "editorial_agreement": editorial_agreement,
                "constraint_fit": constraint_fit,
                "confidence": round(confidence, 4),
                "tier": tier,
                "kept": tier == "pool",
            }
        )

    out = pd.DataFrame(rows)
    write_parquet(out, interim(cfg, "solution_signatures.parquet"))
    if not out.empty:
        tiers = out["tier"].value_counts().to_dict()
    else:
        tiers = {}
    n_llm = len(requests)
    n_pre = len(prefiltered)
    n_bud = len(budget_drop)
    total = n_pre + n_bud + n_llm
    saved = f"{n_pre + n_bud}/{total} ({(n_pre + n_bud) / max(total, 1):.0%})"
    print(
        f"[s06] 生成 {len(out)} 条 signature，三档分流={tiers} "
        f"(pool>= {thr}, audit>= {audit_low}) | LLM调用={n_llm} "
        f"省={saved} (static预过滤={n_pre}, family预算外={n_bud}, floor<{pool_floor:.3f})"
    )
    if sig_budget > 0:
        print(f"[s06] family 均衡预算={sig_budget}/类 | 各 sketch-family 实际送检={fam_kept}")


if __name__ == "__main__":
    main()
