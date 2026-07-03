"""CF tags -> broad family 映射（严格对齐 deep-research-report.md 的映射表）。

文档"工程目标与成功度量"节给出的 8 类 family 与示例映射：
  Dynamic Programming : dp, bitmasks, trees(DP 型)
  Greedy Algorithms   : greedy, constructive algorithms
  Sorting             : sortings, implementation(排序主导)
  Complete Search     : brute force, dfs and similar, meet-in-the-middle
  Bit Manipulation    : bitmasks, bitwise operations
  Range Queries       : data structures, segment tree, fenwick, sparse table
  Amortized Analysis  : two pointers, sliding window, dsu, monotonic
  Data Structures     : data structures, trees, queues, stacks, heaps

文档明确"映射不追求完美"，多个 family 会争抢同一个 tag（如 bitmasks、
data structures、trees）。这里用加权投票 + 确定性 tie-break 解决歧义，
并对完全映射不到的题返回 'uncovered'（显式排除，不硬塞）。
"""
from __future__ import annotations

from collections import defaultdict

DP = "Dynamic Programming"
GREEDY = "Greedy Algorithms"
SORTING = "Sorting"
SEARCH = "Complete Search"
BIT = "Bit Manipulation"
RANGE = "Range Queries"
AMORT = "Amortized Analysis"
DS = "Data Structures"
UNCOVERED = "uncovered"

# tag -> [(family, weight), ...]；权重反映文档里的主/次归属。
TAG_TO_FAMILY: dict[str, list[tuple[str, float]]] = {
    "dp": [(DP, 1.0)],
    "bitmasks": [(BIT, 0.6), (DP, 0.4)],
    "trees": [(DS, 0.6), (DP, 0.4)],
    "greedy": [(GREEDY, 1.0)],
    "constructive algorithms": [(GREEDY, 1.0)],
    "sortings": [(SORTING, 1.0)],
    "implementation": [(SORTING, 0.5)],
    "brute force": [(SEARCH, 1.0)],
    "dfs and similar": [(SEARCH, 1.0)],
    "meet-in-the-middle": [(SEARCH, 1.0)],
    "bitwise operations": [(BIT, 1.0)],
    "data structures": [(DS, 0.6), (RANGE, 0.4)],
    "segment tree": [(RANGE, 1.0)],
    "fenwick": [(RANGE, 1.0)],
    "sparse table": [(RANGE, 1.0)],
    "two pointers": [(AMORT, 1.0)],
    "sliding window": [(AMORT, 1.0)],
    "dsu": [(AMORT, 0.6), (DS, 0.4)],
    "monotonic": [(AMORT, 1.0)],
    "queues": [(DS, 1.0)],
    "stacks": [(DS, 1.0)],
    "heaps": [(DS, 1.0)],
}

# 平票时的确定性优先级：更"具体"的 family 优先于通用的 Data Structures/Sorting。
FAMILY_PRIORITY = [
    BIT, RANGE, AMORT, SEARCH, DP, GREEDY, SORTING, DS,
]
_PRIO = {f: i for i, f in enumerate(FAMILY_PRIORITY)}


def map_tags_to_family(tags: list[str] | None) -> str:
    """加权投票得 broad family；映射不到任何 family 时返回 'uncovered'。"""
    if not tags:
        return UNCOVERED
    scores: dict[str, float] = defaultdict(float)
    for tag in tags:
        for fam, w in TAG_TO_FAMILY.get(str(tag).strip().lower(), []):
            scores[fam] += w
    if not scores:
        return UNCOVERED
    # 最高分；平票按 FAMILY_PRIORITY（index 越小越优先）
    best = max(scores.items(), key=lambda kv: (kv[1], -_PRIO.get(kv[0], 999)))
    return best[0]
