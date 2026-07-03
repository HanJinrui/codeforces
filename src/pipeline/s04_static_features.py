"""s04: 静态特征抽取（对齐文档"静态特征"表，覆盖全部 8 family）。

文档定位：静态特征不独立完成分类，而是给 s06 的 LLM reviewer 一个
低成本、可解释的先验。因此这里抽取控制流/数据结构/数组模式/排序/图/位运算/
复杂度线索全类别信号，产出 subtype_guess（弱先验）+ static_feature_score。

Python/C++ 都用正则；若安装了 tree-sitter 则用它更准地估计循环嵌套深度。

产物：interim/static_feats.parquet
"""
from __future__ import annotations

import json
import re

import pandas as pd

from src.config import load_config
from src.utils.io import interim, read_parquet, write_parquet


def _ts_max_loop_depth(source: str) -> int | None:
    """若 tree-sitter 可用，估计最大循环嵌套深度；否则返回 None。"""
    try:
        from tree_sitter import Parser
        from tree_sitter_python import language as py_language
    except Exception:
        return None
    try:
        parser = Parser()
        try:
            from tree_sitter import Language

            parser.language = Language(py_language())
        except Exception:
            parser.set_language(py_language())  # 旧 API
        tree = parser.parse(bytes(source, "utf-8"))

        loops = {"for_statement", "while_statement"}

        def depth(node, cur=0):
            d = cur + (1 if node.type in loops else 0)
            best = d
            for ch in node.children:
                best = max(best, depth(ch, d if node.type in loops else cur))
            return best

        return depth(tree.root_node)
    except Exception:
        return None


def extract_features(source: str) -> dict:
    s = source or ""
    nows = s.replace(" ", "")
    feats = {
        "loc": s.count("\n") + 1,
        "n_for": len(re.findall(r"\bfor\b", s)),
        "n_while": len(re.findall(r"\bwhile\b", s)),
        # 控制流
        "binary_search": bool(re.search(r"bisect|while\s+l\w*\s*[<][=]?\s*r|mid\s*=\s*\(", s)),
        "recursion_dfs": bool(re.search(r"def\s+dfs|void\s+dfs|\bdfs\s*\(|setrecursionlimit", s)),
        "bfs": bool(re.search(r"\bbfs\b|deque\(\)|queue<", s)),
        # 数据结构
        "heap": bool(re.search(r"heapq|priority_queue", s)),
        "fenwick": bool(re.search(r"fenwick|lowbit|x\s*&\s*-x|\bbit\[", s)),
        "segment_tree": bool(re.search(r"segment|seg_?tree|build\(|push_?down|push_?up", s)),
        "deque": bool(re.search(r"deque|monotonic", s)),
        "set_map": bool(re.search(r"\bset\(|\bdict\(|unordered_map|map<|set<", s)),
        "adjacency": bool(re.search(r"\.append\(\s*\w+\s*\)|push_back|\badj\b|\bg\[", s)),
        "dsu": bool(re.search(r"\bfind\(|\bunion\(|parent\[|\bdsu\b|union_find", s)),
        "shortest_path": bool(re.search(r"dijkstra|bellman|spfa|\bdist\[", s)),
        "topo": bool(re.search(r"indeg|topo|topolog", s)),
        # 数组模式
        "dp_2d": bool(re.search(r"dp\[[^\]]+\]\[[^\]]+\]|\[\[", s)),
        "dp_1d": bool(re.search(r"\bdp\[", s)),
        "rolling_array": bool(re.search(r"dp\[i\s*&\s*1\]|prev.*cur|cur.*prev|i%2", s)),
        "prefix_sum": bool(re.search(r"prefix|presum|pref\[|accumulate|partial_sum", s)),
        "difference_array": bool(re.search(r"\bdiff\[|\bdelta\[", s)),
        "interval_loop": bool(re.search(r"for\s+length\s+in\s+range|for\s*\(\s*int\s+len", s)),
        # 排序
        "custom_comparator": bool(re.search(r"sort\(key=|cmp_to_key|sort\([^)]*\[\]|comparator|operator<", s)),
        "sort_scan": bool(re.search(r"\.sort\(|sort\(", s)),
        # 位运算
        "bitmask": bool(re.search(r"1\s*<<|\bmask\b|\(mask", s)),
        "popcount": bool(re.search(r"bit_count|popcount|__builtin_popcount", s)),
        "xor": "^" in nows,
        # 复杂度线索
        "pow2_hint": bool(re.search(r"1\s*<<\s*n|2\s*\*\*\s*n", s)),
        "memoization": bool(re.search(r"lru_cache|\bmemo\b|@cache", s)),
        "digit_dp_signal": bool(re.search(r"\btight\b|digits\[pos\]|s\[pos\]", s)),
    }
    d = _ts_max_loop_depth(s)
    if d is not None:
        feats["max_loop_depth"] = d
    return feats


def guess_subtype(feats: dict) -> tuple[str, float]:
    """跨 family 的弱先验 subtype 猜测。强匹配给高分，否则交给 LLM。"""
    # dp 细分
    if feats.get("bitmask") and feats.get("dp_1d"):
        return "bitmask_dp", 0.9
    if feats.get("memoization") and feats.get("digit_dp_signal"):
        return "digit_dp", 0.9
    if feats.get("recursion_dfs") and feats.get("adjacency") and feats.get("dp_1d"):
        return "tree_dp", 0.85
    if feats.get("interval_loop") and feats.get("dp_2d"):
        return "interval_dp", 0.85
    if feats.get("dp_1d") and feats.get("rolling_array"):
        return "knapsack_or_linear_dp", 0.8
    # 其他 family
    if feats.get("shortest_path") and feats.get("heap"):
        return "dijkstra_shortest_path", 0.85
    if feats.get("dsu"):
        return "dsu_union_find", 0.85
    if feats.get("segment_tree"):
        return "segment_tree", 0.85
    if feats.get("fenwick"):
        return "fenwick_bit", 0.85
    if feats.get("deque"):
        return "monotonic_deque", 0.8
    if feats.get("binary_search"):
        return "binary_search", 0.8
    if feats.get("topo"):
        return "topological_sort", 0.8
    if feats.get("prefix_sum"):
        return "prefix_sum_scan", 0.7
    if feats.get("custom_comparator") or feats.get("sort_scan"):
        return "sort_then_scan", 0.6
    if feats.get("dp_2d") or feats.get("dp_1d"):
        return "generic_dp", 0.5
    return "unknown", 0.3


def build_hint(feats: dict, subtype_guess: str) -> str:
    active = [k for k, v in feats.items() if isinstance(v, bool) and v]
    extra = []
    if "max_loop_depth" in feats:
        extra.append(f"max_loop_depth={feats['max_loop_depth']}")
    return f"subtype_guess={subtype_guess}; signals=[{', '.join(active)}]" + (
        "; " + ", ".join(extra) if extra else ""
    )


def main() -> None:
    cfg = load_config()
    acc = read_parquet(interim(cfg, "accepted_repr.parquet"))
    if acc.empty:
        write_parquet(pd.DataFrame(), interim(cfg, "static_feats.parquet"))
        print("[s04] 无代表解，跳过")
        return

    rows = []
    for _, r in acc.iterrows():
        feats = extract_features(str(r.get("source", "")))
        sub, score = guess_subtype(feats)
        rows.append(
            {
                "solution_id": r["solution_id"],
                "problem_id": r["problem_id"],
                "language": r["language"],
                "subtype_guess": sub,
                "static_feature_score": score,
                "static_hint": build_hint(feats, sub),
                "features_json": json.dumps(feats, ensure_ascii=False),
            }
        )

    out = pd.DataFrame(rows)
    write_parquet(out, interim(cfg, "static_feats.parquet"))
    dist = out["subtype_guess"].value_counts().to_dict()
    print(f"[s04] 抽取 {len(out)} 份静态特征 (subtype_guess={dist})")


if __name__ == "__main__":
    main()
