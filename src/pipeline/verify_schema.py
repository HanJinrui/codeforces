"""在联网机器上确认三个数据集的真实字段名，核对与本项目假设是否一致。

用法（需要能访问 huggingface.co）：
  python -m src.pipeline.verify_schema

它会拉每个数据集的一条样本，打印真实 keys，并对 s01 期望字段做"命中/缺失"检查。
若发现字段名漂移，只需在 s01_ingest._normalize_* 的 _pick 候选名里补上别名即可。
"""
from __future__ import annotations

from src.config import load_config

EXPECT_PROBLEM = [
    "id", "aliases", "title", "description", "input_format", "output_format",
    "interaction_format", "editorial", "rating", "tags", "time_limit",
    "memory_limit", "executable", "official_tests", "generated_tests",
]
EXPECT_SUB = [
    "problem_id", "source", "programmingLanguage", "verdict",
    "passedTestCount", "timeConsumedMillis", "memoryConsumedBytes",
]


def _peek(repo, name, split, revision):
    from datasets import load_dataset

    ds = load_dataset(repo, name=name, split=split, revision=revision, streaming=True)
    return next(iter(ds))


def _report(title, ex, expected):
    keys = sorted(ex.keys())
    print(f"\n=== {title} ===")
    print("实际字段:", keys)
    missing = [k for k in expected if k not in ex]
    print("期望但缺失:", missing or "（无，全部命中）")


def main() -> None:
    cfg = load_config()
    ds, rev = cfg.datasets, cfg.revisions

    try:
        ex = _peek(ds.codeforces, ds.codeforces_config, "train", rev.codeforces)
        _report("open-r1/codeforces (verifiable/train)", ex, EXPECT_PROBLEM)
    except Exception as exc:
        print("[codeforces] 拉取失败:", exc)

    for sub_name in ("selected_accepted", "selected_incorrect"):
        try:
            ex = _peek(ds.submissions, sub_name, "train", rev.submissions)
            _report(f"open-r1/codeforces-submissions ({sub_name})", ex, EXPECT_SUB)
        except Exception as exc:
            print(f"[submissions/{sub_name}] 拉取失败:", exc)


if __name__ == "__main__":
    main()
