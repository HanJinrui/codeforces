"""内部统一 schema 与 solution_signature 的结构定义。

用 pydantic 校验 LLM 返回的 JSON，解析失败时给出可控的默认值。
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator


def normalize_subtype(s: str) -> str:
    """把自由文本 subtype 归一为稳定 key：小写、非字母数字转下划线。

    例：'Interval DP' / 'interval DP' / 'interval_dp' -> 'interval_dp'。
    """
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unknown"


# 受控子类型词表：把 LLM 自由文本（数千个写法）归并到稳定的少量规范子类型。
# 仅做大小写/空格归一不够（"Constructive Greedy" / "greedy construction" / "ad-hoc
# construction" 实为同一机制），这里按"specific -> generic"有序做关键词子串匹配。
# 关键词均以 normalize_subtype 后的 snake_case 形式书写。
_CANON_SUBTYPE: list[tuple[str, tuple[str, ...]]] = [
    # ---- 具体 DP 变体（必须在 generic dp 之前）----
    ("binary_search_on_answer", ("binary_search_on_answer", "search_on_answer",
                                 "binary_search_the_answer", "parametric_search")),
    ("interval_dp", ("interval_dp",)),
    ("tree_dp", ("tree_dp", "rerooting", "reroot")),
    ("digit_dp", ("digit_dp",)),
    ("bitmask_dp", ("bitmask", "sos_dp", "subset_sum_dp", "sum_over_subset",
                    "profile_dp", "broken_profile")),
    ("knapsack_dp", ("knapsack",)),
    ("monotonic_queue_dp", ("monotonic_queue", "monotonic_deque", "deque_optimization")),
    ("convex_hull_trick_dp", ("convex_hull_trick", "li_chao", "cht")),
    ("divide_and_conquer_dp", ("divide_and_conquer_dp", "d_c_dp")),
    ("state_machine_dp", ("state_machine",)),
    ("probability_expectation_dp", ("expectation", "expected_value", "probability_dp")),
    # ---- 计数/数学 ----
    ("inclusion_exclusion", ("inclusion_exclusion",)),
    ("combinatorial_counting", ("combinator", "binomial", "n_choose_k", "stars_and_bars")),
    ("number_theory", ("number_theory", "modular", "sieve", "euler", "prime_factor", "gcd")),
    ("math_formula", ("mathematical_formula", "math_formula", "closed_form", "formula")),
    # ---- 搜索/数据结构机制 ----
    ("meet_in_the_middle", ("meet_in_the_middle", "meet_in_middle")),
    ("sliding_window", ("sliding_window",)),
    ("two_pointers", ("two_pointer",)),
    ("monotonic_stack", ("monotonic_stack",)),
    ("fenwick_tree", ("fenwick", "binary_indexed_tree", "bit_tree")),
    ("segment_tree", ("segment_tree", "lazy_propagation", "merge_sort_tree")),
    ("prefix_sum", ("prefix_sum", "difference_array", "partial_sum")),
    ("dsu_union_find", ("dsu", "union_find", "disjoint_set")),
    ("dijkstra_shortest_path", ("dijkstra", "shortest_path")),
    ("topological_sort", ("topological",)),
    # ---- Greedy / 排序 ----
    ("sort_then_scan", ("sort_then_scan", "sort_and_scan", "sort_then", "sort_scan")),
    ("interval_scheduling", ("interval_scheduling", "activity_selection")),
    ("greedy_exchange", ("exchange_argument",)),
    ("constructive", ("constructive", "construction", "ad_hoc", "pattern_based",
                      "case_based")),
    ("case_analysis", ("case_analysis",)),
    # ---- 通用枚举/模拟 ----
    ("frequency_counting", ("frequency", "counting_array", "count_occurrence")),
    ("simulation", ("simulation", "simulate")),
    ("brute_force", ("brute_force", "enumeration", "backtracking", "exhaustive")),
    # ---- 兜底 generic（必须放最后）----
    ("binary_search", ("binary_search",)),
    ("generic_dp", ("dynamic_programming", "_dp", "dp_")),
    ("greedy", ("greedy",)),
]


def canonicalize_subtype(raw: str) -> str:
    """把自由文本 subtype 归并到受控词表里的规范子类型，缓解碎片化。

    先 normalize（大小写/空格），再按 specific->generic 顺序做关键词子串匹配；
    命中返回规范名，全部未命中则回退到 normalize 结果（保留长尾信息）。
    """
    n = normalize_subtype(raw)
    if n in ("", "unknown"):
        return "unknown"
    for canon, keys in _CANON_SUBTYPE:
        for k in keys:
            if k in n:
                return canon
    return n

# 文档"工程目标与成功度量"节固定的 8 个 broad family（严格对齐文档）。
# uncovered = tags 映射不到任何 family 的题，显式排除而非硬塞。
BROAD_FAMILIES = [
    "Dynamic Programming",
    "Greedy Algorithms",
    "Sorting",
    "Complete Search",
    "Bit Manipulation",
    "Range Queries",
    "Amortized Analysis",
    "Data Structures",
    "uncovered",
]

# LLM 自由文本 family -> 受控 8 类的归一映射（键以小写书写）。
# 目的：让三套打标签者（tags 映射 / editorial sketch / solution signature）
# 在 family 层用同一词表，否则 "Brute Force" vs "Complete Search"、
# "Constructive Algorithms" vs "Greedy Algorithms" 这类纯命名差异会被误判为分歧。
_FAMILY_ALIASES = {
    "dp": "Dynamic Programming",
    "dynamic programming": "Dynamic Programming",
    "greedy": "Greedy Algorithms",
    "greedy algorithms": "Greedy Algorithms",
    "constructive": "Greedy Algorithms",
    "constructive algorithms": "Greedy Algorithms",
    "sorting": "Sorting",
    "sortings": "Sorting",
    "implementation": "Sorting",
    "complete search": "Complete Search",
    "brute force": "Complete Search",
    "brute-force": "Complete Search",
    "dfs and similar": "Complete Search",
    "divide and conquer": "Complete Search",
    "binary search": "Complete Search",
    "bit manipulation": "Bit Manipulation",
    "bitmasks": "Bit Manipulation",
    "bitwise operations": "Bit Manipulation",
    "range queries": "Range Queries",
    "segment tree": "Range Queries",
    "fenwick": "Range Queries",
    "sparse table": "Range Queries",
    "amortized analysis": "Amortized Analysis",
    "two pointers": "Amortized Analysis",
    "sliding window": "Amortized Analysis",
    "dsu": "Amortized Analysis",
    "data structures": "Data Structures",
    "graphs": "Data Structures",
    "graph": "Data Structures",
    "trees": "Data Structures",
}


def canonicalize_family(raw: str) -> str:
    """把自由文本 parent_family 归一到受控 8 类；无法识别返回 'uncovered'。"""
    s = (raw or "").strip().lower()
    if not s:
        return "uncovered"
    for f in BROAD_FAMILIES:
        if s == f.lower():
            return f
    return _FAMILY_ALIASES.get(s, "uncovered")


class EditorialSketch(BaseModel):
    """步骤5：仅看题面+editorial+tags（不看 code）得到的题级解法草图。"""

    parent_family: str = "uncovered"
    candidate_subtypes: list[str] = Field(default_factory=list)
    core_invariant: str = ""
    expected_time_complexity: str = ""
    confidence: float = 0.0

    @field_validator("confidence")
    @classmethod
    def _clip_conf(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class SolutionSignature(BaseModel):
    """步骤6：看 accepted code 得到的解法签名（聚类核心信号）。"""

    solution_id: str = ""
    problem_id: str = ""
    language: str = ""
    parent_family: str = "uncovered"
    subtype: str = "unknown"
    auxiliary_skills: list[str] = Field(default_factory=list)
    core_state_or_invariant: str = ""
    data_structures: list[str] = Field(default_factory=list)
    time_complexity: str = ""
    space_complexity: str = ""
    code_evidence: list[str] = Field(default_factory=list)
    closest_confusable_subtypes: list[str] = Field(default_factory=list)

    # 评分字段（由 s06 融合计算，不要求 LLM 返回）
    constraint_fit: float = 0.0
    static_feature_score: float = 0.0
    llm_reviewer_score: float = 0.0
    editorial_agreement: float = 0.0
    confidence: float = 0.0

    @field_validator(
        "constraint_fit",
        "static_feature_score",
        "llm_reviewer_score",
        "editorial_agreement",
        "confidence",
    )
    @classmethod
    def _clip(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


def safe_parse(model: type[BaseModel], data: dict[str, Any]) -> BaseModel:
    """宽松解析：未知字段忽略，缺失字段用默认值。"""
    try:
        return model.model_validate(data)
    except Exception:
        # 尽力字段过滤后重试
        allowed = set(model.model_fields.keys())
        filtered = {k: v for k, v in (data or {}).items() if k in allowed}
        try:
            return model.model_validate(filtered)
        except Exception:
            return model()
