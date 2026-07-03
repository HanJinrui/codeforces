"""s03: accepted 代表解抽样（每题 <=3 份），对齐文档 accept_repr_score 公式。

accept_repr_score = 0.30*language_priority + 0.20*runtime_rank
                  + 0.15*memory_rank + 0.20*structural_clarity + 0.15*novelty
其中 novelty 是"与已选解的结构差异"，在贪心选择时相对已选集合实时计算，
实现文档"代表解组合"表里的"结构差异较大 / 与前两者结构最不同"。

产物：interim/accepted_repr.parquet
"""
from __future__ import annotations

import re

import pandas as pd

from src.config import load_config
from src.utils.io import interim, raw, read_parquet, write_parquet

_TOKEN_RE = re.compile(r"[A-Za-z_]\w+")


def _norm_lang(raw_lang: str) -> str:
    s = (raw_lang or "").lower()
    if "python" in s or "pypy" in s:
        return "Python"
    if "c++" in s or "gnu" in s or "clang" in s or "g++" in s:
        return "C++"
    if s.startswith("java"):
        return "Java"
    return raw_lang or "Other"


def _rank_better_low(values: list[float]) -> list[float]:
    n = len(values)
    if n <= 1:
        return [1.0] * n
    order = sorted(range(n), key=lambda i: values[i])
    score = [0.0] * n
    for rank, idx in enumerate(order):
        score[idx] = 1.0 - rank / (n - 1)
    return score


def _clarity(source: str) -> float:
    loc = source.count("\n") + 1
    # 太短(可能压行/不完整)或太长都不够清晰，30-60 行附近最佳
    return max(0.1, min(1.0, 1.0 / (1.0 + abs(loc - 45) / 60.0)))


def _tokens(source: str) -> set[str]:
    return set(_TOKEN_RE.findall(source or ""))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def main() -> None:
    cfg = load_config()
    problems = read_parquet(interim(cfg, "problems_clean.parquet"))
    if problems.empty:
        write_parquet(pd.DataFrame(), interim(cfg, "accepted_repr.parquet"))
        print("[s03] 无题，跳过")
        return

    valid_ids = set(problems["problem_id"].astype(str))
    subs = read_parquet(raw(cfg, "submissions_accepted.parquet"))
    subs = subs[subs["problem_id"].astype(str).isin(valid_ids)].reset_index(drop=True)
    if subs.empty:
        write_parquet(pd.DataFrame(), interim(cfg, "accepted_repr.parquet"))
        print("[s03] 无 accepted，跳过")
        return

    w = cfg.accepted.weights
    max_keep = cfg.mvp.max_accepted_per_problem
    nov_w = w.novelty
    out_rows = []

    for pid, grp in subs.groupby("problem_id"):
        grp = grp.reset_index(drop=True)
        times = [float(x or 0) for x in grp["timeConsumedMillis"]]
        mems = [float(x or 0) for x in grp["memoryConsumedBytes"]]
        rt = _rank_better_low(times)
        mr = _rank_better_low(mems)

        cand = []
        for i, row in grp.iterrows():
            src = str(row.get("source", ""))
            lang = _norm_lang(row.get("programmingLanguage", ""))
            lang_pri = 1.0 if (cfg.accepted.prefer_python and lang == "Python") else (
                0.7 if lang == "C++" else 0.4
            )
            base = (
                w.language_priority * lang_pri
                + w.runtime_rank * rt[i]
                + w.memory_rank * mr[i]
                + w.structural_clarity * _clarity(src)
            )
            cand.append(
                {"i": i, "lang": lang, "row": row, "src": src,
                 "base": base, "tokens": _tokens(src)}
            )

        # 贪心选择：先保 1 Python，再优先补 C++，每步把 novelty(相对已选) 计入分数
        selected, used = [], set()
        if cfg.accepted.prefer_python:
            pys = [c for c in cand if c["lang"] == "Python"]
            if pys:
                best = max(pys, key=lambda c: c["base"])
                selected.append(best); used.add(best["i"])

        while len(selected) < max_keep:
            n_cpp = sum(1 for c in selected if c["lang"] == "C++")
            remaining = [c for c in cand if c["i"] not in used]
            if not remaining:
                break
            pool = remaining
            if n_cpp < cfg.accepted.cpp_keep:
                cpps = [c for c in remaining if c["lang"] == "C++"]
                if cpps:
                    pool = cpps

            def _score(c):
                if selected:
                    nov = 1.0 - max(_jaccard(c["tokens"], s["tokens"]) for s in selected)
                else:
                    nov = 1.0
                return c["base"] + nov_w * nov

            best = max(pool, key=_score)
            selected.append(best); used.add(best["i"])

        spid = str(pid).replace("/", "_")
        for k, c in enumerate(selected):
            row = c["row"]
            if selected[:k]:
                nov = 1.0 - max(_jaccard(c["tokens"], s["tokens"]) for s in selected[:k])
            else:
                nov = 1.0
            final_score = c["base"] + nov_w * nov
            out_rows.append(
                {
                    "solution_id": f"cf_{spid}_sub_{k}",
                    "problem_id": str(pid),
                    "language": c["lang"],
                    "programmingLanguage": row.get("programmingLanguage", ""),
                    "source": c["src"],
                    "verdict": row.get("verdict", "OK"),
                    "passed_test_count": int(row.get("passedTestCount") or 0),
                    "time_ms": float(row.get("timeConsumedMillis") or 0),
                    "memory_bytes": float(row.get("memoryConsumedBytes") or 0),
                    "novelty": round(nov, 4),
                    "accept_repr_score": round(final_score, 4),
                }
            )

    out = pd.DataFrame(out_rows)
    write_parquet(out, interim(cfg, "accepted_repr.parquet"))
    n_prob = out["problem_id"].nunique() if not out.empty else 0
    print(f"[s03] 选出 {len(out)} 份代表解，覆盖 {n_prob} 题")


if __name__ == "__main__":
    main()
