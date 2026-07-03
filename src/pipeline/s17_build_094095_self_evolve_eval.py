"""Build a probation self-evolved 094/095 skill eval package.

The package keeps the runtime flow unchanged: Qwen first generates a
problem-specific spec, then Qwen generates code from that spec.  The only
experiment variable is the offline skill asset:

* base: original s13 094/095 single_skill_v2 plus original compact recipe.
* evolved: base plus probation spec exemplars and an evolved compact recipe
  distilled from the transfer-positive gap ledger.

By default transfer positives are used only as evolution evidence.  Validation
uses the prior unseen-neighbor six-pack so this script does not prove a subtype
on the same problems that triggered it.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


DEFAULT_ROUTER_ROOT = Path("/home/hjr/algo-skill-factory/skill_router_mvp")
DEFAULT_STRONG_EXPORT = DEFAULT_ROUTER_ROOT / "experiments" / "cf_s13_strong_094095_20260630_1205"
DEFAULT_TRANSFER_POSITIVES = Path("data/output/cf_s13_094095_transfer_positive_selected_20260702.jsonl")
DEFAULT_TESTS_DIR = Path("data/generated_tests/generated_tests")

CLUSTER_TO_SKILL = {
    "Sorting|sorting_binary_search|095": "single.cf_sorting_sort_and_binsearch_count_c095.v2",
    "Sorting|sorting_combinatorial_formula|094": "single.cf_sorting_sorting_combinatorial_formula_c094.v2",
}

DEFAULT_VALIDATION_PROBLEMS = [
    {
        "source_problem_id": "1336/B",
        "cluster_id": "Sorting|sorting_binary_search|095",
        "selection_reason": "unseen near-neighbor held out from 094/095 evolution evidence",
    },
    {
        "source_problem_id": "1379/C",
        "cluster_id": "Sorting|sorting_binary_search|095",
        "selection_reason": "unseen near-neighbor held out from 094/095 evolution evidence",
    },
    {
        "source_problem_id": "1904/B",
        "cluster_id": "Sorting|sorting_binary_search|095",
        "selection_reason": "unseen near-neighbor held out from 094/095 evolution evidence",
    },
    {
        "source_problem_id": "1827/A",
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "selection_reason": "unseen near-neighbor held out from 094/095 evolution evidence",
    },
    {
        "source_problem_id": "1833/F",
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "selection_reason": "unseen near-neighbor held out from 094/095 evolution evidence",
    },
    {
        "source_problem_id": "1550/D",
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "selection_reason": "unseen near-neighbor held out from 094/095 evolution evidence",
    },
]


def _binding_card(
    *,
    goal: str,
    inputs: list[str],
    state: list[str],
    transition: str,
    answer: str,
    complexity: str,
    boundaries: list[str],
    primary_skill: str,
) -> dict[str, Any]:
    return {
        "problem_goal": goal,
        "input_objects": inputs,
        "constraint_scale": [complexity, "sum of n is large enough that quadratic enumeration is invalid"],
        "primary_algorithm": primary_skill,
        "auxiliary_algorithms": [],
        "state_definition": state,
        "transition_or_decision_rule": transition,
        "initialization": ["parse all test cases", "prepare the sorted or combinatorial state before counting"],
        "answer_extraction": answer,
        "complexity": complexity,
        "boundary_conditions": boundaries,
    }


EVOLUTION_PATTERNS: dict[str, dict[str, Any]] = {
    "1166/C": {
        "cluster_id": "Sorting|sorting_binary_search|095",
        "subtype_id": "cf095.sorted_abs_pair_bound_count.v1",
        "subtype_name": "pair counting by sorted two-pointer or bisect",
        "activation": [
            "Transform values to a single comparable numeric array, sort it, then count unordered pairs satisfying a monotone inequality.",
            "For each left value, the valid partner range is contiguous in sorted order and can be counted by two pointers or bisect.",
        ],
        "exemplar": {
            "version": "v1",
            "source_kind": "curated",
            "problem_pattern": "Count unordered pairs after applying a value transform and sorting the transformed array.",
            "skill_applicability": "Use when a pair predicate becomes a contiguous partner interval after sorting; do not enumerate all pairs.",
            "binding_card": _binding_card(
                goal="count unordered pairs satisfying a monotone transformed-value inequality",
                inputs=["one numeric array", "a pair validity inequality over transformed values"],
                state=["transformed values", "sorted transformed values", "running pair count"],
                transition=(
                    "For each left sorted position, find the largest or bounded right position that "
                    "keeps the pair predicate true, then add only partners with j > i."
                ),
                answer="print the total number of valid unordered pairs",
                complexity="O(n log n) or O(n) after sorting",
                boundaries=["duplicate transformed values", "zero valid partners", "do not count a value with itself"],
                primary_skill=CLUSTER_TO_SKILL["Sorting|sorting_binary_search|095"],
            ),
            "implementation_recipe": [
                "Transform every input value into the comparable value used by the predicate.",
                "Sort the transformed values.",
                "Sweep the left index and use bisect or a monotone right pointer to count the valid suffix interval.",
                "Subtract positions at or before the left index so each unordered pair is counted once.",
                "Accumulate the count in 64-bit integer arithmetic.",
            ],
            "core_transition": "ans += max(0, right_bound_index - left_index)",
            "io_contract_notes": "Use standard input and output; handle multiple test cases when present.",
            "complexity_target": "O(n log n) time, O(n) space.",
            "edge_cases": ["all values equal", "the valid interval is empty", "the valid interval reaches the array end"],
            "wrong_approaches": ["Do not use O(n^2) pair enumeration.", "Do not count both (i,j) and (j,i)."],
        },
        "recipe_steps": [
            "For transformed pair counts, sort once and count a contiguous partner interval for every left index.",
            "Use bisect_left/bisect_right when the condition is a value range; use a moving pointer for one-sided bounds.",
            "Only add partners with later sorted positions to avoid self-pairs and double-counting.",
        ],
        "hints": ["Use Python bisect for closed ranges.", "Store the answer in int; pair counts can exceed 32-bit."],
        "edge_cases": ["duplicate values", "empty interval", "all pairs valid"],
        "wrong_traps": ["O(n^2) pair loops", "including the current element in its own partner count"],
    },
    "1324/D": {
        "cluster_id": "Sorting|sorting_binary_search|095",
        "subtype_id": "cf095.sorted_difference_positive_pair_count.v1",
        "subtype_name": "pair counting by sorted difference threshold",
        "activation": [
            "Build one derived value per index, sort derived values, and count pairs whose sum or threshold relation is positive.",
            "For each derived value, binary search the first partner that makes the pair predicate true.",
        ],
        "exemplar": {
            "version": "v1",
            "source_kind": "curated",
            "problem_pattern": "Count pairs after reducing two aligned arrays to one derived difference array.",
            "skill_applicability": "Use when the pair condition depends only on the sum or ordering of derived per-index values.",
            "binding_card": _binding_card(
                goal="count index pairs whose derived values satisfy a positive threshold predicate",
                inputs=["two aligned numeric arrays or two numeric roles per index", "pair threshold predicate"],
                state=["derived value for each index", "sorted derived values", "pair count"],
                transition=(
                    "For each sorted derived value x, binary search the first later value y such that "
                    "x + y satisfies the strict threshold, and add all later valid partners."
                ),
                answer="print the number of valid pairs",
                complexity="O(n log n) time, O(n) space",
                boundaries=["strict versus non-strict threshold", "negative and zero derived values", "duplicate derived values"],
                primary_skill=CLUSTER_TO_SKILL["Sorting|sorting_binary_search|095"],
            ),
            "implementation_recipe": [
                "Compute the derived difference or score for every index.",
                "Sort the derived values.",
                "For each position i, binary search in positions greater than i for the first valid partner.",
                "Add n - first_valid_position to the answer when such a partner exists.",
                "Preserve strict inequality exactly as stated.",
            ],
            "core_transition": "first = bisect_right(sorted_values, -x, lo=i+1); ans += n - first",
            "io_contract_notes": "Use standard input and output.",
            "complexity_target": "O(n log n) time, O(n) space.",
            "edge_cases": ["threshold is strict", "all derived values non-positive", "all derived values positive"],
            "wrong_approaches": ["Do not sort original arrays independently when indices are aligned.", "Do not use >= for a strict > condition."],
        },
        "recipe_steps": [
            "When two aligned arrays define a pair predicate, collapse each index to one derived value before sorting.",
            "For strict positive-sum predicates, search the first later partner greater than the negated current value.",
            "Keep the original alignment only for computing derived values; pair counting happens on the sorted derived array.",
        ],
        "hints": ["Use bisect_right for strict > -x.", "Never independently sort two aligned arrays before deriving c[i]."],
        "edge_cases": ["strict inequality boundary", "zero derived values", "negative-only array"],
        "wrong_traps": ["Sorting the two source arrays independently", "off-by-one at the first valid partner"],
    },
    "1538/C": {
        "cluster_id": "Sorting|sorting_binary_search|095",
        "subtype_id": "cf095.sorted_pair_range_count.v1",
        "subtype_name": "pair counting by sorted bisect range",
        "activation": [
            "Sort one array and count pairs whose sum lies in a closed interval.",
            "For each left value, the valid right values form a closed value range searched by bisect.",
        ],
        "exemplar": {
            "version": "v1",
            "source_kind": "curated",
            "problem_pattern": "Count sorted-array pairs whose sum lies inside a closed numeric interval.",
            "skill_applicability": "Use when fixing one value turns the partner condition into lower and upper value bounds.",
            "binding_card": _binding_card(
                goal="count unordered pairs with sum or combined value in a required interval",
                inputs=["one numeric array", "lower and upper bounds for pair sum"],
                state=["sorted array", "lower partner bound", "upper partner bound", "pair count"],
                transition=(
                    "For each left index i, search the suffix for values in [low - a[i], high - a[i]] "
                    "and add the number of positions in that range."
                ),
                answer="print the total pair count",
                complexity="O(n log n) time, O(n) space",
                boundaries=["closed interval endpoints", "partner search must start at i+1", "duplicate values"],
                primary_skill=CLUSTER_TO_SKILL["Sorting|sorting_binary_search|095"],
            ),
            "implementation_recipe": [
                "Sort the array for each test case.",
                "For every left index, compute the required lower and upper partner values.",
                "Use bisect_left for the lower bound and bisect_right for the upper bound with lo=i+1.",
                "Add right_pos - left_pos to the answer.",
                "Print the accumulated count.",
            ],
            "core_transition": "ans += bisect_right(a, upper, lo=i+1) - bisect_left(a, lower, lo=i+1)",
            "io_contract_notes": "Use standard input and output; handle multiple test cases.",
            "complexity_target": "O(n log n) time, O(n) space.",
            "edge_cases": ["lower bound equals upper bound", "no suffix value is valid", "many duplicate values"],
            "wrong_approaches": ["Do not start the bisect range at zero.", "Do not use bisect_left for the upper inclusive endpoint."],
        },
        "recipe_steps": [
            "For closed pair-sum intervals, fix the left index and turn the right value into [L-a[i], R-a[i]].",
            "Call bisect_left and bisect_right on the suffix starting at i+1.",
            "Add the interval length, not the endpoint index.",
        ],
        "hints": ["Use lo=i+1 in both bisect calls.", "Use bisect_right for the inclusive upper endpoint."],
        "edge_cases": ["closed interval endpoints", "duplicate values at bounds", "empty suffix"],
        "wrong_traps": ["Counting j <= i", "exclusive upper-bound off-by-one"],
    },
    "1444/B": {
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "subtype_id": "cf094.sorted_combinatorial_difference_sum.v1",
        "subtype_name": "sorted combinatorial difference-sum",
        "activation": [
            "After sorting, the objective is a fixed difference between high-rank and low-rank values multiplied by a combinatorial factor.",
            "The combinatorial count is independent of individual values once ranks are fixed.",
        ],
        "exemplar": {
            "version": "v1",
            "source_kind": "curated",
            "problem_pattern": "Sort values, compute a rank-based difference sum, then multiply by a combination count modulo a prime.",
            "skill_applicability": "Use when sorting separates values into low/high ranks and all valid selections share one combinatorial multiplier.",
            "binding_card": _binding_card(
                goal="compute a modulo-weighted sum of differences between sorted high and low ranks",
                inputs=["an even-sized numeric array", "selection size or rank split", "modulus"],
                state=["sorted values", "rank-based difference sum", "precomputed factorials and inverse factorials"],
                transition=(
                    "Sum the contribution of high-ranked values minus low-ranked values under the sorted split, "
                    "then multiply by the rank-independent binomial factor."
                ),
                answer="print the modulo-normalized weighted difference sum",
                complexity="O(n log n + max_n) time, O(max_n) space for combinations",
                boundaries=["negative difference before modulo", "large n factorial precomputation", "duplicate values"],
                primary_skill=CLUSTER_TO_SKILL["Sorting|sorting_combinatorial_formula|094"],
            ),
            "implementation_recipe": [
                "Precompute factorials and inverse factorials modulo the required prime.",
                "Sort the values.",
                "Compute the sorted high-rank minus low-rank difference sum.",
                "Compute the binomial multiplier for the number of valid selections.",
                "Multiply the two terms and print the result modulo the prime.",
            ],
            "core_transition": "answer = (sum_high_ranks - sum_low_ranks) * C(total_rank_choices, chosen_count) mod MOD",
            "io_contract_notes": "Use standard input and output.",
            "complexity_target": "O(n log n + max_n) time, O(max_n) space.",
            "edge_cases": ["difference sum is negative before modulo", "all values equal", "n is minimal"],
            "wrong_approaches": ["Do not enumerate subsets.", "Do not forget the global binomial multiplier."],
        },
        "recipe_steps": [
            "When sorting fixes low/high ranks, compute the rank difference sum directly.",
            "Precompute combinations modulo the required prime.",
            "Multiply the value-dependent rank sum by the value-independent combination factor.",
        ],
        "hints": ["Normalize subtraction with modulo.", "Precompute factorials up to the needed maximum."],
        "edge_cases": ["all values equal", "negative modulo", "minimum rank split"],
        "wrong_traps": ["Enumerating subsets", "missing the global combination multiplier"],
    },
    "1462/E2": {
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "subtype_id": "cf094.sorted_window_combination_count.v1",
        "subtype_name": "window combination count",
        "activation": [
            "Sort values and for each anchor count how many later values stay within a bounded window.",
            "The contribution of one anchor is a binomial term choosing the remaining elements from the valid window.",
        ],
        "exemplar": {
            "version": "v1",
            "source_kind": "curated",
            "problem_pattern": "Count fixed-size groups from sorted values where max-min is bounded.",
            "skill_applicability": "Use when fixing the minimum value makes all valid remaining choices lie in one sorted window.",
            "binding_card": _binding_card(
                goal="count fixed-size combinations whose sorted window satisfies a range constraint",
                inputs=["one numeric array", "group size", "maximum allowed value span", "modulus"],
                state=["sorted values", "right boundary for each left anchor", "combination table", "answer sum"],
                transition=(
                    "For each left anchor, move or search the right boundary of values within the allowed span, "
                    "then add C(window_size - 1, group_size - 1)."
                ),
                answer="print the sum of valid window combination counts modulo the modulus",
                complexity="O(n log n + max_n) or O(n + max_n) after sorting",
                boundaries=["not enough values in the window", "duplicates inside the window", "window boundary exactly equals the span"],
                primary_skill=CLUSTER_TO_SKILL["Sorting|sorting_combinatorial_formula|094"],
            ),
            "implementation_recipe": [
                "Sort the values.",
                "Precompute combinations or factorials modulo the required prime.",
                "For each left anchor, find the first index beyond the allowed max-min span.",
                "Let available be the number of later elements in the valid window.",
                "If available is at least group_size - 1, add C(available, group_size - 1).",
            ],
            "core_transition": "ans += C(right_exclusive - left_index - 1, group_size - 1) mod MOD",
            "io_contract_notes": "Use standard input and output; process all test cases.",
            "complexity_target": "O(n log n + max_n) time, O(max_n) space.",
            "edge_cases": ["window contains too few elements", "right boundary at array end", "equal values"],
            "wrong_approaches": ["Do not count original-order subarrays.", "Do not choose the anchor again in C(available, m-1)."],
        },
        "recipe_steps": [
            "For bounded max-min group counts, sort and fix the minimum as the left anchor.",
            "Find the right-exclusive boundary with a pointer or bisect.",
            "Add C(number_of_later_values_in_window, group_size-1), not C(window_size, group_size).",
        ],
        "hints": ["The fixed anchor is already selected.", "Use modular combinations for each valid window."],
        "edge_cases": ["available < group_size - 1", "boundary exactly equal to allowed span", "all values equal"],
        "wrong_traps": ["Counting contiguous subarrays in input order", "choosing the anchor twice"],
    },
    "1876/B": {
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "subtype_id": "cf094.sorted_power_contribution_formula.v1",
        "subtype_name": "power contribution formula",
        "activation": [
            "Each candidate value contributes according to its rank or group size after sorting, weighted by powers of two.",
            "The final answer is a sum of value contributions rather than explicit subset enumeration.",
        ],
        "exemplar": {
            "version": "v1",
            "source_kind": "curated",
            "problem_pattern": "Aggregate per-value contributions with powers of two after deriving and sorting contribution values.",
            "skill_applicability": "Use when every subset-like choice can be counted by rank-based power weights after sorting grouped values.",
            "binding_card": _binding_card(
                goal="sum rank-based value contributions where each value is selected in a power-of-two number of constructions",
                inputs=["base values or derived contribution values", "grouping rule", "modulus"],
                state=["derived contribution per index or group", "sorted contribution values", "powers of two", "answer sum"],
                transition=(
                    "Derive the contribution value for each position or group, sort/group equal contributions, "
                    "and add value * power_weight(rank or group boundary) modulo the prime."
                ),
                answer="print the contribution sum modulo the required modulus",
                complexity="O(n log n + preprocessing) time, O(n) space",
                boundaries=["equal contribution values", "zero contribution group", "power exponent at zero"],
                primary_skill=CLUSTER_TO_SKILL["Sorting|sorting_combinatorial_formula|094"],
            ),
            "implementation_recipe": [
                "Compute the derived contribution value for each index or group using the problem-specific rule.",
                "Sort or group the derived contributions in the order required by the formula.",
                "Precompute powers of two modulo the required prime.",
                "For each sorted rank or equal-value group, compute how many constructions first include that contribution.",
                "Add value times its power weight modulo the prime.",
            ],
            "core_transition": "answer += contribution_value * (pow2[right_rank] - pow2[left_rank]) mod MOD",
            "io_contract_notes": "Use standard input and output.",
            "complexity_target": "O(n log n) time plus any linear or divisor preprocessing required by the derived values.",
            "edge_cases": ["equal values form one group", "rank interval has length zero", "large modulo subtraction"],
            "wrong_approaches": ["Do not enumerate subsets.", "Do not apply power weights before sorting/grouping contributions."],
        },
        "recipe_steps": [
            "For subset-like contribution sums, first derive the per-index or per-group contribution values.",
            "Sort or group contribution values before assigning power-of-two weights.",
            "Use rank/group boundaries to compute how many constructions contribute each value.",
        ],
        "hints": ["Precompute powers of two modulo MOD.", "Normalize pow2 differences with modulo."],
        "edge_cases": ["equal contribution groups", "zero-length rank interval", "large n power table"],
        "wrong_traps": ["Enumerating subsets", "assigning powers before sorting/grouping"],
    },
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _problem_key(problem_id: str) -> str:
    return "cf_" + re.sub(r"[^A-Za-z0-9]+", "_", problem_id).strip("_")


def _rating_bucket(rating: Any) -> str:
    try:
        value = float(rating)
    except (TypeError, ValueError):
        return ""
    if value < 1300:
        return "easy"
    if value < 1900:
        return "medium"
    return "hard"


def _clean_tags(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    try:
        return [str(item) for item in list(value)]
    except TypeError:
        return []


def _load_tests(tests_dir: Path, problem_id: str, limit: int) -> tuple[list[str], list[str]]:
    contest = problem_id.split("/", 1)[0]
    path = tests_dir / f"test_cases_{contest}.parquet"
    if not path.exists():
        return [], []
    df = pd.read_parquet(path)
    rows = df[df["problem_id"] == problem_id].sort_values("test_i")
    if limit > 0:
        rows = rows.head(limit)
    return [str(x) for x in rows["input"].tolist()], [str(x) for x in rows["output"].tolist()]


def _load_best_solution(accepted: pd.DataFrame, problem_id: str) -> str:
    rows = accepted[accepted["problem_id"] == problem_id].sort_values(
        "accept_repr_score", ascending=False
    )
    if rows.empty:
        return ""
    return str(rows.iloc[0].get("source") or "")


def _dedupe(items: list[Any], limit: int = 0) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for item in items:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True) if isinstance(item, (dict, list)) else str(item)
        if not key.strip() or key in seen:
            continue
        seen.add(key)
        out.append(item)
        if limit and len(out) >= limit:
            break
    return out


def _load_recipe_overlay(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    overlay = {}
    for row in _read_jsonl(path):
        skill_id = str(row.get("skill_id") or "")
        recipe = row.get("qwen_codegen_recipe_compact") or {}
        if skill_id and recipe:
            overlay[skill_id] = recipe
    return overlay


def _load_transfer_evidence(path: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(path)
    evidence: list[dict[str, Any]] = []
    for row in rows:
        problem_id = str(row.get("source_problem_id") or "")
        pattern = EVOLUTION_PATTERNS.get(problem_id)
        if pattern is None:
            raise SystemExit(f"transfer positive has no evolution pattern mapping: {problem_id}")
        cluster_id = str(row.get("cluster_id") or "")
        if cluster_id != pattern["cluster_id"]:
            raise SystemExit(f"cluster mismatch for {problem_id}: {cluster_id} != {pattern['cluster_id']}")
        skill_id = CLUSTER_TO_SKILL[cluster_id]
        evidence.append(
            {
                **row,
                "skill_id": skill_id,
                "subtype_id": pattern["subtype_id"],
                "subtype_name": pattern["subtype_name"],
                "evolution_role": "probation_subtype_evidence",
                "generalization_policy": "not used as final validation by default",
            }
        )
    return evidence


def _patterns_for_skill(evidence_rows: list[dict[str, Any]], skill_id: str) -> list[dict[str, Any]]:
    patterns = []
    for row in evidence_rows:
        if row["skill_id"] == skill_id:
            patterns.append(EVOLUTION_PATTERNS[str(row["source_problem_id"])])
    return patterns


def _build_evolved_recipe(
    skill_id: str,
    base_recipe: dict[str, Any] | None,
    patterns: list[dict[str, Any]],
) -> dict[str, Any]:
    base = copy.deepcopy(base_recipe or {})
    base_slots = base.get("binding_slots") if isinstance(base.get("binding_slots"), dict) else {}
    activation = _dedupe(
        list(base.get("activation_signals") or [])
        + [item for pattern in patterns for item in pattern["activation"]],
        limit=14,
    )
    implementation_steps = _dedupe(
        [
            "First bind the current statement to one concrete evolved subtype; do not mix incompatible counting formulas.",
            "Name the counted objects, sorted order, contribution formula, and answer object before coding.",
        ]
        + list(base.get("implementation_recipe_template") or [])[:5]
        + [step for pattern in patterns for step in pattern["recipe_steps"]],
        limit=16,
    )
    hints = _dedupe(list(base.get("python_impl_hints") or []) + [hint for pattern in patterns for hint in pattern["hints"]], limit=14)
    edges = _dedupe(list(base.get("edge_case_checks") or []) + [edge for pattern in patterns for edge in pattern["edge_cases"]], limit=14)
    traps = _dedupe(list(base.get("wrong_template_traps") or []) + [trap for pattern in patterns for trap in pattern["wrong_traps"]], limit=14)
    return {
        "version": "cf_s13_094095_self_evolved_probation_v1",
        "activation_signals": activation,
        "binding_slots": {
            "input_objects": _dedupe(
                list(base_slots.get("input_objects") or [])
                + ["current problem values transformed into the selected subtype's sorted state"],
                limit=8,
            ),
            "state_objects": _dedupe(
                list(base_slots.get("state_objects") or [])
                + ["sorted values, window boundaries, prefix sums, combinations, or powers required by the selected subtype"],
                limit=8,
            ),
            "decision_object": str(base_slots.get("decision_object") or "selected sorted counting or combinatorial contribution subtype"),
            "answer_object": str(base_slots.get("answer_object") or "the requested count or modulo contribution sum"),
        },
        "implementation_recipe_template": implementation_steps,
        "core_transition_template": (
            "Select exactly one subtype: sorted pair interval count, sorted difference-sum, "
            "sorted window combination count, or sorted power contribution formula; then apply its closed-form count."
        ),
        "state_update_invariants": _dedupe(
            list(base.get("state_update_invariants") or [])
            + [
                "The sorted order must make every counted partner/window/contribution interval contiguous.",
                "The combinatorial multiplier must count choices not values already fixed by the anchor.",
                "Every contribution is counted once under the chosen rank or window convention.",
            ],
            limit=10,
        ),
        "python_impl_hints": hints,
        "edge_case_checks": edges,
        "wrong_template_traps": traps,
        "self_check_micro_cases": _dedupe(
            list(base.get("self_check_micro_cases") or [])
            + [
                "For n=2 pair counting, at most one unordered pair can be added.",
                "For a fixed anchor in a group count, the anchor itself must not be chosen again.",
                "For modulo subtraction, add MOD before taking the final modulo.",
            ],
            limit=10,
        ),
    }


def _embed_base_recipe(
    rows: list[dict[str, Any]],
    recipe_overlay: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        copied = copy.deepcopy(row)
        skill_id = str(copied.get("skill_id") or "")
        if skill_id in recipe_overlay:
            copied["qwen_codegen_recipe_compact"] = recipe_overlay[skill_id]
        out.append(copied)
    return out


def _build_evolved_skill_rows(
    base_rows: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    recipe_overlay: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    evolved_rows = []
    for row in base_rows:
        evolved = copy.deepcopy(row)
        skill_id = str(evolved.get("skill_id") or "")
        patterns = _patterns_for_skill(evidence_rows, skill_id)
        if not patterns:
            evolved_rows.append(evolved)
            continue
        base_recipe = recipe_overlay.get(skill_id) or evolved.get("qwen_codegen_recipe_compact")
        evolved["qwen_codegen_recipe_compact"] = _build_evolved_recipe(skill_id, base_recipe, patterns)
        evolved["qwen_spec_exemplars"] = [copy.deepcopy(pattern["exemplar"]) for pattern in patterns]
        evolved.setdefault("quality", {})
        evolved["quality"] = {
            **(evolved.get("quality") or {}),
            "status": "probation",
            "source_status": str((evolved.get("quality") or {}).get("status") or ""),
            "evolution_status": "candidate_generated_from_transfer_positive_gap_ledger",
        }
        evolved["self_evolution"] = {
            "method": "cf_s13_094095_transfer_gap_distillation_v1",
            "status": "probation",
            "evidence_problem_ids": [
                str(item["source_problem_id"])
                for item in evidence_rows
                if item["skill_id"] == skill_id
            ],
            "subtype_ids": [pattern["subtype_id"] for pattern in patterns],
            "leakage_policy": "evidence_only; default validation excludes these source_problem_ids",
            "promotion_requirement": (
                "Improve spec/binding stability and generated-test pass metrics on held-out validation "
                "without regression on the original 094/095 skill behavior."
            ),
        }
        decision = evolved.setdefault("decision_contract", {})
        decision["observable_signals"] = _dedupe(
            list(decision.get("observable_signals") or [])
            + [signal for pattern in patterns for signal in pattern["activation"]],
            limit=16,
        )
        verification = evolved.setdefault("verification_contract", {})
        verification["wrong_template_traps"] = _dedupe(
            list(verification.get("wrong_template_traps") or [])
            + [trap for pattern in patterns for trap in pattern["wrong_traps"]],
            limit=16,
        )
        evolved_rows.append(evolved)
    return evolved_rows


def _load_validation_selection(path: Path | None, *, transfer_smoke: bool, evidence_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if path is not None:
        selected = _read_jsonl(path)
    elif transfer_smoke:
        selected = [
            {
                "source_problem_id": row["source_problem_id"],
                "cluster_id": row["cluster_id"],
                "selection_reason": "transfer-positive smoke only; not a held-out generalization check",
            }
            for row in evidence_rows
        ]
    else:
        selected = DEFAULT_VALIDATION_PROBLEMS
    required = {"source_problem_id", "cluster_id", "selection_reason"}
    missing = [
        {"row": index + 1, "missing": sorted(required - set(row))}
        for index, row in enumerate(selected)
        if not required.issubset(row)
    ]
    if missing:
        raise SystemExit(f"validation selection has incomplete rows: {missing}")
    return selected


def _build_eval_rows(
    selected: list[dict[str, Any]],
    problems: pd.DataFrame,
    accepted: pd.DataFrame,
    tests_dir: Path,
    tests_per_problem: int,
    *,
    evidence_problem_ids: set[str],
    transfer_smoke: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_rows: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    for item in selected:
        source_problem_id = str(item["source_problem_id"])
        cluster_id = str(item["cluster_id"])
        if cluster_id not in CLUSTER_TO_SKILL:
            dropped_rows.append({**item, "reason": "unsupported_cluster"})
            continue
        if source_problem_id not in problems.index:
            dropped_rows.append({**item, "reason": "missing_problem"})
            continue
        inputs, outputs = _load_tests(tests_dir, source_problem_id, tests_per_problem)
        if not inputs or not outputs:
            dropped_rows.append({**item, "reason": "no_generated_tests"})
            continue
        problem = problems.loc[source_problem_id]
        skill_id = CLUSTER_TO_SKILL[cluster_id]
        eval_problem_id = _problem_key(source_problem_id)
        rating = problem.get("rating")
        tags = _clean_tags(problem.get("tags"))
        in_evolution_evidence = source_problem_id in evidence_problem_ids
        split_name = "transfer_positive_smoke" if transfer_smoke else "heldout_unseen_neighbor"
        manifest_rows.append(
            {
                "problem_id": eval_problem_id,
                "source_problem_id": source_problem_id,
                "source_dataset": "CodeForces",
                "split": split_name,
                "source": "open-r1/codeforces",
                "difficulty": None if pd.isna(rating) else float(rating),
                "difficulty_bucket": _rating_bucket(rating),
                "problem_statement": str(problem.get("statement") or ""),
                "reference_solutions": [_load_best_solution(accepted, source_problem_id)],
                "original_skill_types": [cluster_id.rsplit("|", 2)[1]],
                "original_tags": tags,
                "candidate_families": ["sorting"],
                "scope": "single",
                "primary_family": "sorting",
                "is_multi_skill_candidate": False,
                "input_output": {"inputs": inputs, "outputs": outputs},
                "metadata": {
                    "cluster_id": cluster_id,
                    "skill_id": skill_id,
                    "title": str(problem.get("title") or source_problem_id),
                    "selection_reason": str(item["selection_reason"]),
                    "self_evolution_eval": True,
                    "in_evolution_evidence": in_evolution_evidence,
                    "test_count": len(inputs),
                },
            }
        )
        annotation_rows.append(
            {
                "problem_id": eval_problem_id,
                "source_problem_id": source_problem_id,
                "scope": "single",
                "difficulty_bucket": _rating_bucket(rating),
                "problem_summary": str(problem.get("title") or source_problem_id),
                "candidate_skill_ids": [skill_id],
                "gold_skill_ids": [skill_id],
                "out_of_bank": False,
                "annotation_reason": str(item["selection_reason"]),
                "review_status": "reviewed",
                "label_source": (
                    "cf_s13_094095_transfer_positive_smoke"
                    if transfer_smoke
                    else "cf_s13_094095_self_evolve_heldout_heuristic"
                ),
                "cluster_id": cluster_id,
            }
        )
        audit_rows.append(
            {
                **item,
                "eval_problem_id": eval_problem_id,
                "skill_id": skill_id,
                "title": str(problem.get("title") or source_problem_id),
                "tags": tags,
                "rating": None if pd.isna(rating) else float(rating),
                "test_count": len(inputs),
                "in_evolution_evidence": in_evolution_evidence,
                "generalization_claim_allowed": bool(not in_evolution_evidence and not transfer_smoke),
            }
        )
    return manifest_rows, annotation_rows, audit_rows, dropped_rows


def _build_config(
    base_config: Path,
    output_dir: Path,
    manifest_path: Path,
    skill_v2_path: Path,
    *,
    name: str,
    tests_per_problem: int,
) -> dict[str, Any]:
    with base_config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg.setdefault("experiment", {})
    cfg["experiment"]["name"] = name
    cfg["experiment"]["bank_version"] = name
    cfg["experiment"]["use_single_skill_v2"] = True
    cfg.setdefault("paths", {})
    cfg["paths"]["single_skill_bank_v2"] = str(skill_v2_path)
    cfg["paths"]["single_eval_manifest"] = str(manifest_path)
    cfg["paths"]["output_dir"] = str(output_dir)
    cfg["paths"]["runs_dir"] = str(output_dir / "runs")
    cfg["paths"]["reports_dir"] = str(output_dir / "reports")
    cfg["paths"]["diagnostics_dir"] = str(output_dir / "diagnostics")
    cfg["paths"]["skill_recipe_overlay"] = ""
    cfg["paths"]["skill_spec_exemplar_overlay"] = ""
    cfg.setdefault("routing", {})
    cfg["routing"]["codegen_prompt_variant"] = "binding_recipe_compact_plus_skill_recipe"
    cfg.setdefault("evaluation", {})
    cfg["evaluation"]["samples_per_problem"] = 1
    cfg["evaluation"]["max_tests_per_problem"] = tests_per_problem
    return cfg


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir
    if output_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "transfer_smoke" if args.transfer_smoke else "heldout"
        output_dir = args.router_root / "experiments" / f"cf_s13_094095_self_evolve_{suffix}_{stamp}"
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output dir: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runs").mkdir(exist_ok=True)
    (output_dir / "reports").mkdir(exist_ok=True)
    (output_dir / "diagnostics").mkdir(exist_ok=True)

    base_skill_path = args.strong_export / "cf_s13_strong_094095.single_skill_v2.jsonl"
    base_recipe_path = args.strong_export / "cf_s13_strong_094095.recipe_overlay.jsonl"
    base_rows_raw = _read_jsonl(base_skill_path)
    recipe_overlay = _load_recipe_overlay(base_recipe_path)
    evidence_rows = _load_transfer_evidence(args.transfer_positives)
    evidence_problem_ids = {str(row["source_problem_id"]) for row in evidence_rows}

    base_rows = _embed_base_recipe(base_rows_raw, recipe_overlay)
    evolved_rows = _build_evolved_skill_rows(base_rows, evidence_rows, recipe_overlay)
    selected = _load_validation_selection(
        args.validation_selected_problems_jsonl,
        transfer_smoke=args.transfer_smoke,
        evidence_rows=evidence_rows,
    )
    if not args.transfer_smoke:
        leaked = [row for row in selected if str(row["source_problem_id"]) in evidence_problem_ids]
        if leaked:
            raise SystemExit(
                "held-out validation selection overlaps evolution evidence; "
                f"use --transfer-smoke if this is intentional: {leaked}"
            )

    problems = pd.read_parquet(args.problems).set_index("problem_id")
    accepted = pd.read_parquet(args.accepted)
    manifest_rows, annotation_rows, audit_rows, dropped_rows = _build_eval_rows(
        selected,
        problems,
        accepted,
        args.generated_tests_dir,
        args.tests_per_problem,
        evidence_problem_ids=evidence_problem_ids,
        transfer_smoke=args.transfer_smoke,
    )
    if not manifest_rows:
        raise SystemExit("no validation rows were built")

    prefix = "cf_s13_094095_self_evolve"
    base_skill_out = output_dir / f"{prefix}.base.single_skill_v2.jsonl"
    evolved_skill_out = output_dir / f"{prefix}.evolved.single_skill_v2.jsonl"
    evidence_out = output_dir / f"{prefix}.evolution_evidence.jsonl"
    manifest_path = output_dir / f"{prefix}.manifest.jsonl"
    annotation_path = output_dir / f"{prefix}.annotations.jsonl"
    audit_path = output_dir / f"{prefix}.validation_audit.jsonl"
    dropped_path = output_dir / f"{prefix}.dropped.jsonl"
    base_config_path = output_dir / "config_base.yaml"
    evolved_config_path = output_dir / "config_evolved.yaml"
    report_path = output_dir / "export_report.json"

    _write_jsonl(base_skill_out, base_rows)
    _write_jsonl(evolved_skill_out, evolved_rows)
    _write_jsonl(evidence_out, evidence_rows)
    _write_jsonl(manifest_path, manifest_rows)
    _write_jsonl(annotation_path, annotation_rows)
    _write_jsonl(audit_path, audit_rows)
    _write_jsonl(dropped_path, dropped_rows)

    base_config = _build_config(
        args.base_config,
        output_dir,
        manifest_path,
        base_skill_out,
        name="cf_s13_094095_self_evolve_base",
        tests_per_problem=args.tests_per_problem,
    )
    evolved_config = _build_config(
        args.base_config,
        output_dir,
        manifest_path,
        evolved_skill_out,
        name="cf_s13_094095_self_evolve_probation_v1",
        tests_per_problem=args.tests_per_problem,
    )
    with base_config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(base_config, fh, allow_unicode=True, sort_keys=False)
    with evolved_config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(evolved_config, fh, allow_unicode=True, sort_keys=False)

    run_base = (
        "CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python scripts/run_eval.py "
        f"--config {base_config_path} --manifest {manifest_path} --annotations {annotation_path} "
        "--scope single --modes forced_gold_qwen_self_spec_baseline_v9 --samples 1 "
        "--codegen-prompt-variant binding_recipe_compact_plus_skill_recipe "
        "--model-device-map auto --run-tag cf_s13_094095_selfevolve_base_s1"
    )
    run_evolved = (
        "CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python scripts/run_eval.py "
        f"--config {evolved_config_path} --manifest {manifest_path} --annotations {annotation_path} "
        "--scope single --modes forced_gold_qwen_self_spec_baseline_v9 --samples 1 "
        "--codegen-prompt-variant binding_recipe_compact_plus_skill_recipe "
        "--model-device-map auto --run-tag cf_s13_094095_selfevolve_probation_v1_s1"
    )
    subtype_summary: dict[str, list[str]] = {}
    for row in evidence_rows:
        subtype_summary.setdefault(str(row["skill_id"]), []).append(str(row["subtype_id"]))
    report = {
        "output_dir": str(output_dir),
        "validation_policy": (
            "transfer_positive_smoke_not_generalization"
            if args.transfer_smoke
            else "heldout_unseen_neighbor_excludes_evolution_evidence"
        ),
        "transfer_positive_count": len(evidence_rows),
        "validation_count": len(manifest_rows),
        "dropped_count": len(dropped_rows),
        "tests_per_problem": args.tests_per_problem,
        "evolved_subtypes_by_skill": {key: sorted(set(value)) for key, value in subtype_summary.items()},
        "paths": {
            "base_config": str(base_config_path),
            "evolved_config": str(evolved_config_path),
            "manifest": str(manifest_path),
            "annotations": str(annotation_path),
            "base_single_skill_v2": str(base_skill_out),
            "evolved_single_skill_v2": str(evolved_skill_out),
            "evolution_evidence": str(evidence_out),
            "validation_audit": str(audit_path),
            "dropped": str(dropped_path),
        },
        "run_commands": {
            "base": run_base,
            "evolved": run_evolved,
        },
    }
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-root", type=Path, default=DEFAULT_ROUTER_ROOT)
    parser.add_argument("--strong-export", type=Path, default=DEFAULT_STRONG_EXPORT)
    parser.add_argument("--transfer-positives", type=Path, default=DEFAULT_TRANSFER_POSITIVES)
    parser.add_argument("--validation-selected-problems-jsonl", type=Path, default=None)
    parser.add_argument("--transfer-smoke", action="store_true")
    parser.add_argument("--problems", type=Path, default=Path("data/interim/problems_clean.parquet"))
    parser.add_argument("--accepted", type=Path, default=Path("data/interim/accepted_repr.parquet"))
    parser.add_argument("--generated-tests-dir", type=Path, default=DEFAULT_TESTS_DIR)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_ROUTER_ROOT / "config.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tests-per-problem", type=int, default=6)
    result = run(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
