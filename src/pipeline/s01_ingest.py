"""s01: 数据接入。

两条分支都产出**完全相同的 canonical schema**，让下游 s02+ 与数据源无关：
- use_fixtures=true：本地合成数据（离线跑通全流程）。
- use_fixtures=false：按固定 revision 从 HF 加载，隔离 test split，
  并按 family 预筛候选 problem_id 流式过滤 submissions。

真实字段名以官方数据卡为准，这里用 `_pick` 做容错（字段名漂移不致全链路返工）；
若要先确认字段名，在联网机器上跑 `python -m src.pipeline.verify_schema`。

产物：
  raw/problems_raw.parquet, raw/problems_test.parquet
  raw/submissions_accepted.parquet, raw/submissions_incorrect.parquet
  raw/_ingest_meta.json  (记录 revision，供产物 metadata 复现)
"""
from __future__ import annotations

import json
import os

import pandas as pd

from src.config import ensure_dirs, load_config, resolve_path
from src.utils.family_map import map_tags_to_family
from src.utils.io import as_list, raw, read_parquet, write_parquet

# canonical 问题列（fixtures 与 HF 两条分支都必须产出这些）
PROBLEM_COLS = [
    "id", "aliases", "contest_id", "title", "description", "input_format",
    "output_format", "note", "editorial", "rating", "tags", "time_limit",
    "memory_limit", "interaction_format", "executable", "official_tests",
    "n_official_tests", "official_tests_complete", "generated_checker", "generated_tests",
]
SUBMISSION_COLS = [
    "problem_id", "source", "programmingLanguage", "verdict",
    "passedTestCount", "timeConsumedMillis", "memoryConsumedBytes",
]


def _pick(ex: dict, *names, default=None):
    """按候选名取第一个存在且非 None 的字段（容错字段名漂移）。"""
    for n in names:
        if n in ex and ex[n] is not None:
            return ex[n]
    return default


def _count(val) -> int:
    if val is None:
        return 0
    if isinstance(val, int):
        return val
    try:
        return len(val)
    except Exception:
        return 0


def _normalize_problem(ex: dict, keep_tests: bool = True) -> dict:
    """keep_tests=False 时不存 official_tests 全量（仅存计数），避免 problems_raw 膨胀到 GB；
    s11 复验时只对最终入簇的小集合再按需从 HF 拉回测试。"""
    official = _pick(ex, "official_tests", "tests", default=[]) or []
    return {
        "id": str(_pick(ex, "id", "problem_id", default="")),
        "aliases": as_list(_pick(ex, "aliases", default=[])),
        "contest_id": _pick(ex, "contest_id", "contestId"),
        "title": _pick(ex, "title", default=""),
        "description": _pick(ex, "description", "statement", default=""),
        "input_format": _pick(ex, "input_format", "input", default=""),
        "output_format": _pick(ex, "output_format", "output", default=""),
        "note": _pick(ex, "note", "notes", default=""),
        "editorial": _pick(ex, "editorial", default="") or "",
        "rating": _pick(ex, "rating"),
        "tags": as_list(_pick(ex, "tags", default=[])),
        "time_limit": _pick(ex, "time_limit", "time_limit_seconds"),
        "memory_limit": _pick(ex, "memory_limit", "memory_limit_mb"),
        "interaction_format": _pick(ex, "interaction_format", "interaction", default="") or "",
        "executable": bool(_pick(ex, "executable", default=False)),
        "official_tests": official if keep_tests else [],
        "n_official_tests": _count(official),
        "official_tests_complete": bool(_pick(ex, "official_tests_complete", default=False)),
        "generated_checker": _pick(ex, "generated_checker", "checker", default="") or "",
        "generated_tests": _count(_pick(ex, "generated_tests", "generated_tests_count", default=0)),
    }


def _normalize_submission(ex: dict) -> dict:
    return {
        "problem_id": str(_pick(ex, "problem_id", "problemId", default="")),
        "source": _pick(ex, "source", "code", "solution", default=""),
        "programmingLanguage": _pick(ex, "programmingLanguage", "language", "lang", default=""),
        "verdict": _pick(ex, "verdict", default=""),
        "passedTestCount": _pick(ex, "passedTestCount", "passed_test_count", default=0),
        "timeConsumedMillis": _pick(ex, "timeConsumedMillis", "time_consumed_millis", default=0),
        "memoryConsumedBytes": _pick(ex, "memoryConsumedBytes", "memory_consumed_bytes", default=0),
    }


def _jsonify(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].apply(lambda x: json.dumps(as_list(x) if isinstance(x, (list, tuple)) else x, ensure_ascii=False))
    return df


def _write_meta(cfg) -> None:
    meta = {
        "data_source": "fixtures" if cfg.mvp.use_fixtures else "huggingface",
        "revisions": cfg.revisions.to_dict(),
        "families": as_list(cfg.mvp.get("families")),
    }
    resolve_path(str(raw(cfg, "_ingest_meta.json"))).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _from_fixtures(cfg) -> None:
    from src.utils.fixtures import generate_fixtures

    data = generate_fixtures(cfg.mvp.fixtures_n_problems, seed=cfg.seed)
    prob = pd.DataFrame([_normalize_problem(p) for p in data["problems"]])
    prob = _jsonify(prob, ["official_tests"])
    write_parquet(prob, raw(cfg, "problems_raw.parquet"))
    write_parquet(prob.head(0), raw(cfg, "problems_test.parquet"))
    write_parquet(
        pd.DataFrame([_normalize_submission(s) for s in data["accepted"]]),
        raw(cfg, "submissions_accepted.parquet"),
    )
    write_parquet(
        pd.DataFrame([_normalize_submission(s) for s in data["incorrect"]]),
        raw(cfg, "submissions_incorrect.parquet"),
    )
    print(
        f"[s01] fixtures: {len(prob)} 题, "
        f"{len(data['accepted'])} accepted, {len(data['incorrect'])} incorrect"
    )


def _from_hf(cfg) -> None:
    from datasets import load_dataset

    ds = cfg.datasets
    rev = cfg.revisions
    force = os.environ.get("FORCE_INGEST", "") not in ("", "0", "false", "False")

    def _load_split(split):
        raw_ds = load_dataset(
            ds.codeforces, name=ds.codeforces_config, split=split, revision=rev.codeforces
        )
        # keep_tests=False：不把全量 official_tests 落盘，避免 problems_raw 膨胀
        return pd.DataFrame([_normalize_problem(ex, keep_tests=False) for ex in raw_ds])

    # ---- 问题表（断点续跑：已存在则跳过，除非 FORCE_INGEST）----
    prob_raw_path = raw(cfg, "problems_raw.parquet")
    if not force and prob_raw_path.exists() and raw(cfg, "problems_test.parquet").exists():
        print("[s01] problems_raw/test 已存在，跳过问题表抓取（FORCE_INGEST=1 可强制）")
        cf_train = read_parquet(prob_raw_path)
    else:
        cf_train = _load_split("train")
        try:
            cf_test = _load_split("test")
        except Exception as exc:
            print(f"[s01] 警告：未取到 test split（{exc}），写空表占位")
            cf_test = cf_train.head(0)
        write_parquet(_jsonify(cf_train, ["official_tests"]), prob_raw_path)
        write_parquet(_jsonify(cf_test, ["official_tests"]), raw(cfg, "problems_test.parquet"))

    families = set(as_list(cfg.mvp.get("families")))
    candidate_ids = {
        str(row["id"])
        for _, row in cf_train.iterrows()
        if map_tags_to_family(as_list(row.get("tags"))) in families
    }
    print(f"[s01] HF problems={len(cf_train)} 候选题(family内)={len(candidate_ids)}")

    # ---- submissions（断点续跑：已存在则跳过流式重抓，开销最大）----
    for cfg_name, out_name in [
        ("selected_accepted", "submissions_accepted.parquet"),
        ("selected_incorrect", "submissions_incorrect.parquet"),
    ]:
        out_path = raw(cfg, out_name)
        if not force and out_path.exists():
            print(f"[s01] {out_name} 已存在，跳过流式重抓（FORCE_INGEST=1 可强制）")
            continue
        stream = load_dataset(
            ds.submissions, name=cfg_name, split="train",
            revision=rev.submissions, streaming=True,
        )
        rows, scanned = [], 0
        for ex in stream:
            scanned += 1
            if scanned > cfg.mvp.max_submissions_scan:
                break
            if scanned % 100000 == 0:
                print(f"[s01] {cfg_name}: 扫描 {scanned} 命中 {len(rows)} ...", flush=True)
            sub = _normalize_submission(ex)
            if sub["problem_id"] in candidate_ids:
                rows.append(sub)
        write_parquet(pd.DataFrame(rows, columns=SUBMISSION_COLS), out_path)
        print(f"[s01] {cfg_name}: 命中 {len(rows)} / 扫描 {scanned}")


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    if cfg.mvp.use_fixtures:
        _from_fixtures(cfg)
    else:
        _from_hf(cfg)
    _write_meta(cfg)


if __name__ == "__main__":
    main()
