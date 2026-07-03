"""s02: problem 级过滤 + CF-tag -> family 映射（对齐文档"problem-level 过滤规则"表）。

硬剔除：interactive / 非 executable / (official_tests_complete=False 且 generated_tests=0)。
软降级（仅降优先级不剔除）：editorial 空、tags 空、rating 越界。
alias 去重：命中重复题只保 canonical problem_id。
family 映射用文档 8 类；uncovered 自动落选。

产物：interim/problems_clean.parquet
"""
from __future__ import annotations

import json

import pandas as pd

from src.config import load_config
from src.utils.family_map import map_tags_to_family
from src.utils.io import as_list, interim, raw, read_parquet, write_parquet


def _parse_tests(val) -> int:
    if val is None:
        return 0
    if isinstance(val, str):
        try:
            return len(json.loads(val))
        except Exception:
            return 0
    try:
        return len(val)
    except Exception:
        return 0


def _build_statement(row) -> str:
    parts = [
        f"Title: {row.get('title', '')}",
        f"Description: {row.get('description', '')}",
        f"Input: {row.get('input_format', '')}",
        f"Output: {row.get('output_format', '')}",
        f"Note: {row.get('note', '')}",
    ]
    return "\n".join(p for p in parts if p)


def _dedup_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """alias 去重：同一别名组只保第一个 canonical（按 priority 降序优先保高质量者）。"""
    df = df.sort_values("priority", ascending=False).reset_index(drop=True)
    claimed: set[str] = set()
    keep_idx = []
    for i, row in df.iterrows():
        pid = str(row["problem_id"])
        aliases = {str(a) for a in as_list(row.get("aliases"))}
        group = aliases | {pid}
        if group & claimed:
            continue  # 该别名组已有 canonical
        claimed |= group
        keep_idx.append(i)
    return df.loc[keep_idx].reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    df = read_parquet(raw(cfg, "problems_raw.parquet"))
    n0 = len(df)

    families = set(as_list(cfg.mvp.get("families")))
    f = cfg.filter
    kept_rows = []
    dropped = {"interactive": 0, "not_executable": 0, "insufficient_tests": 0, "out_of_family": 0}

    for _, row in df.iterrows():
        if f.drop_interactive and str(row.get("interaction_format") or "").strip():
            dropped["interactive"] += 1
            continue
        if f.require_executable and not bool(row.get("executable", False)):
            dropped["not_executable"] += 1
            continue

        # 优先用 s01 预存的计数（HF 分支不落盘全量 official_tests）
        n_official = int(row.get("n_official_tests") or 0) or _parse_tests(row.get("official_tests"))
        n_generated = int(row.get("generated_tests") or 0)
        official_complete = bool(row.get("official_tests_complete", False))
        # 文档规则：official_tests_complete=False 且 generated_tests=0 -> 剔除
        if f.require_tests and (not official_complete) and n_generated == 0:
            dropped["insufficient_tests"] += 1
            continue

        tags = as_list(row.get("tags"))
        family = map_tags_to_family(tags)
        if family not in families:  # uncovered 或不在目标 8 类
            dropped["out_of_family"] += 1
            continue

        rating = row.get("rating")
        try:
            rating_ok = rating is not None and f.rating_min <= float(rating) <= f.rating_max
        except (TypeError, ValueError):
            rating_ok = False
        has_editorial = bool(str(row.get("editorial") or "").strip())
        has_tags = len(tags) > 0

        priority = (
            (1.0 if rating_ok else 0.4)
            + (0.5 if has_editorial else 0.0)
            + (0.3 if has_tags else 0.0)
        )

        kept_rows.append(
            {
                "problem_id": str(row["id"]),
                "aliases": as_list(row.get("aliases")),
                "contest_id": row.get("contest_id"),
                "title": row.get("title", ""),
                "statement": _build_statement(row),
                "editorial": row.get("editorial", "") or "",
                "rating": rating,
                "tags": tags,
                "family": family,
                "time_limit": row.get("time_limit"),
                "memory_limit": row.get("memory_limit"),
                "official_tests": row.get("official_tests"),
                "n_official_tests": n_official,
                "official_tests_complete": official_complete,
                "n_generated_tests": n_generated,
                "rating_in_range": rating_ok,
                "has_editorial": has_editorial,
                "priority": priority,
            }
        )

    clean = pd.DataFrame(kept_rows)
    avail_by_fam: dict = {}
    per_family = int(cfg.mvp.get("per_family_problems") or 0)
    if not clean.empty:
        clean = _dedup_aliases(clean)
        avail_by_fam = clean["family"].value_counts().to_dict()
        clean = clean.sort_values("priority", ascending=False)
        # 每 family 配额：先按 family 取 priority top-N（均衡各 family 规模、控 token），
        # 再用全局 max_problems 作总量天花板。per_family=0 时退回旧的全局 top-N。
        if per_family > 0:
            clean = clean.groupby("family", group_keys=False).head(per_family)
        clean = clean.head(cfg.mvp.max_problems).reset_index(drop=True)
        # aliases 列存 JSON 串，避免 parquet 嵌套问题
        clean["aliases"] = clean["aliases"].apply(lambda x: json.dumps(as_list(x), ensure_ascii=False))

    write_parquet(clean, interim(cfg, "problems_clean.parquet"))
    by_fam = clean["family"].value_counts().to_dict() if not clean.empty else {}
    # 各 family 展示「选取/可用」，便于发现题量偏少（达不到配额）的 family
    quota_view = {fam: f"{by_fam.get(fam, 0)}/{avail_by_fam.get(fam, 0)}" for fam in sorted(avail_by_fam)}
    print(
        f"[s02] {n0} -> {len(clean)} 题 | dropped={dropped} | "
        f"per_family={per_family or 'off'} | 各family(选/可用)={quota_view}"
    )
    short = [fam for fam, av in avail_by_fam.items() if per_family and av < per_family]
    if short:
        print(f"[s02] 提示：以下 family 可用题数 < 配额({per_family})，可能产簇偏少：{short}")


if __name__ == "__main__":
    main()
