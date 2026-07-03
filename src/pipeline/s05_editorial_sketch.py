"""s05: editorial 解法草图（deepseek 只读题面+editorial+tags，不看 code）。

无 API key 时用确定性 mock：从 family + editorial 文本推断 subtype/复杂度，
保证离线可跑。结果按 problem_id 缓存。

产物：interim/editorial_sketch.parquet
"""
from __future__ import annotations

import json
import re

import pandas as pd

from src.config import load_config
from src.llm.client import LLMClient
from src.llm.prompts import build_editorial_sketch_messages
from src.schema import EditorialSketch, safe_parse
from src.utils.io import as_list, interim, read_parquet, write_parquet

_DP_KEYWORDS = {
    "背包": "knapsack_01",
    "knapsack": "knapsack_01",
    "区间": "interval_dp",
    "interval": "interval_dp",
    "树形": "tree_dp",
    "tree": "tree_dp",
    "状压": "bitmask_dp",
    "mask": "bitmask_dp",
    "数位": "digit_dp",
    "digit": "digit_dp",
}


def _guess_subtypes_from_text(text: str) -> list[str]:
    t = (text or "").lower()
    found = []
    for kw, sub in _DP_KEYWORDS.items():
        if kw.lower() in t and sub not in found:
            found.append(sub)
    return found[:3] or ["generic_dp"]


def _complexity(text: str) -> str:
    m = re.search(r"O\([^)]*\)", text or "")
    return m.group(0) if m else ""


def _make_mock(family: str, editorial: str):
    def mock(_messages):
        subs = _guess_subtypes_from_text(editorial)
        first_sentence = re.split(r"[。.]", editorial or "")[0][:120]
        return {
            "parent_family": family,
            "candidate_subtypes": subs,
            "core_invariant": first_sentence,
            "expected_time_complexity": _complexity(editorial),
            "confidence": 0.8 if editorial else 0.5,
        }

    return mock


def main() -> None:
    cfg = load_config()
    problems = read_parquet(interim(cfg, "problems_clean.parquet"))
    if problems.empty:
        write_parquet(pd.DataFrame(), interim(cfg, "editorial_sketch.parquet"))
        print("[s05] 无题，跳过")
        return

    client = LLMClient(cfg, cache_namespace="editorial_sketch")
    print(f"[s05] LLM 模式={client.mode}")

    requests, meta = [], []
    for _, r in problems.iterrows():
        pid = str(r["problem_id"])
        requests.append(
            {
                "cache_key": f"sketch::{pid}",
                "messages": build_editorial_sketch_messages(
                    statement=r["statement"],
                    editorial=r["editorial"],
                    tags=as_list(r["tags"]),
                    rating=r.get("rating"),
                ),
                "mock_fn": _make_mock(r["family"], r["editorial"]),
            }
        )
        meta.append(pid)

    results = client.chat_json_many(requests)

    rows = []
    for pid, result in zip(meta, results):
        sketch: EditorialSketch = safe_parse(EditorialSketch, result)
        rows.append(
            {
                "problem_id": pid,
                "sketch_parent_family": sketch.parent_family,
                "candidate_subtypes": json.dumps(sketch.candidate_subtypes, ensure_ascii=False),
                "core_invariant": sketch.core_invariant,
                "expected_time_complexity": sketch.expected_time_complexity,
                "sketch_confidence": sketch.confidence,
            }
        )

    out = pd.DataFrame(rows)
    write_parquet(out, interim(cfg, "editorial_sketch.parquet"))
    print(f"[s05] 生成 {len(out)} 条 editorial sketch")


if __name__ == "__main__":
    main()
