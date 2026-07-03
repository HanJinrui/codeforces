"""editorial_sketch 与 solution_signature 两个严格 JSON prompt。"""
from __future__ import annotations

from src.schema import BROAD_FAMILIES

_FAMILY_LIST = ", ".join(BROAD_FAMILIES)

EDITORIAL_SKETCH_SYSTEM = (
    "你是竞赛算法题解分析器。你只阅读题面、editorial 与 tags，"
    "不会看到任何代码。请推断这道题官方/主流解法的算法机制。"
    "严格只输出一个 JSON 对象，不要任何解释或 markdown 代码块。"
)

EDITORIAL_SKETCH_USER_TEMPLATE = """请分析下面这道 Codeforces 题，输出 JSON。

字段固定为：
- parent_family: 必须从这个集合里选一个 [{families}]
- candidate_subtypes: 1-3 个尽量窄的 subtype 字符串（如 "knapsack_01", "interval_dp"）
- core_invariant: 一句话说清算法维护的核心状态/不变量
- expected_time_complexity: 形如 "O(n log n)"
- confidence: 0-1 的浮点数

题面（标题/描述/输入输出/note）：
{statement}

Editorial（可能为空）：
{editorial}

Tags：{tags}
Rating：{rating}
"""

SOLUTION_SIGNATURE_SYSTEM = (
    "你是算法解法审稿器。你只阅读题面、约束和一份 accepted 代码，"
    "不要复述题解，请判断这份代码实际使用的主算法机制。"
    "严格只输出一个 JSON 对象，不要任何解释或 markdown 代码块。"
)

SOLUTION_SIGNATURE_USER_TEMPLATE = """请审阅下面这份 accepted 代码，输出 JSON。

字段固定为：
- parent_family: 必须从这个集合里选一个 [{families}]
- subtype: 尽量窄，不要输出 broad family 词本身
- auxiliary_skills: 0-3 个辅助技能
- core_state_or_invariant: 一句话说清核心状态/不变量
- data_structures: 用到的关键数据结构列表
- time_complexity: 形如 "O(n log n)"
- space_complexity: 形如 "O(n)"
- code_evidence: 恰好 3 条最能支撑判断的代码证据（短语）
- closest_confusable_subtypes: 1-2 个最容易误判成的相邻 subtype
- llm_reviewer_score: 你对本次判断的置信度 0-1

额外要求：
- subtype 必须尽量窄；若多技能组合，给主技能 + 辅助技能
- 若无法确定，降低 llm_reviewer_score 并在 subtype 用 "unknown"

题面与约束：
{statement}
TimeLimit: {time_limit}  MemoryLimit: {memory_limit}

语言：{language}
静态特征提示（仅供参考，可纠正）：{static_hint}

代码：
{code}
"""


def build_editorial_sketch_messages(
    statement: str, editorial: str, tags: list[str], rating, max_chars: int = 6000
) -> list[dict]:
    user = EDITORIAL_SKETCH_USER_TEMPLATE.format(
        families=_FAMILY_LIST,
        statement=(statement or "")[:max_chars],
        editorial=(editorial or "（无）")[:max_chars],
        tags=", ".join(tags or []) or "（无）",
        rating=rating if rating is not None else "（未知）",
    )
    return [
        {"role": "system", "content": EDITORIAL_SKETCH_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_solution_signature_messages(
    statement: str,
    code: str,
    language: str,
    time_limit,
    memory_limit,
    static_hint: str,
    max_stmt_chars: int = 4000,
    max_code_chars: int = 8000,
) -> list[dict]:
    user = SOLUTION_SIGNATURE_USER_TEMPLATE.format(
        families=_FAMILY_LIST,
        statement=(statement or "")[:max_stmt_chars],
        time_limit=time_limit if time_limit is not None else "?",
        memory_limit=memory_limit if memory_limit is not None else "?",
        language=language or "?",
        static_hint=static_hint or "（无）",
        code=(code or "")[:max_code_chars],
    )
    return [
        {"role": "system", "content": SOLUTION_SIGNATURE_SYSTEM},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# M2: 喂给小模型（Qwen2.5-Coder）的竞赛解题 prompt（用于收集真实失败例）
# ---------------------------------------------------------------------------
QWEN_SYSTEM = (
    "You are an expert competitive programmer. Read the problem and write a "
    "correct, efficient solution. Read from standard input and write to standard "
    "output. Put the final solution in a single fenced code block."
)

QWEN_USER_TEMPLATE = """Solve this competitive programming problem.

{statement}

Constraints: time limit {time_limit}s, memory limit {memory_limit} MB.

Write a complete {language} program that reads from stdin and writes to stdout.
Return ONLY one fenced code block with the full program."""


def build_qwen_messages(statement: str, time_limit, memory_limit, language: str = "Python",
                        max_stmt_chars: int = 6000) -> list[dict]:
    user = QWEN_USER_TEMPLATE.format(
        statement=(statement or "")[:max_stmt_chars],
        time_limit=time_limit if time_limit is not None else "?",
        memory_limit=memory_limit if memory_limit is not None else "?",
        language=language,
    )
    return [
        {"role": "system", "content": QWEN_SYSTEM},
        {"role": "user", "content": user},
    ]
