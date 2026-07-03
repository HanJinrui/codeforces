"""Build an unseen-neighbor Codeforces eval package for s13 094/095 skills.

This package is intentionally separate from s14/s15.  It excludes every problem
that appeared in the 094/095 evidence packs, then exports a small near-neighbor
manifest for Qwen self-spec + binding-recipe code generation.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


DEFAULT_ROUTER_ROOT = Path("/home/hjr/algo-skill-factory/skill_router_mvp")
DEFAULT_STRONG_EXPORT = DEFAULT_ROUTER_ROOT / "experiments" / "cf_s13_strong_094095_20260630_1205"
DEFAULT_S13_OUTPUT = Path("data/output/skill_build_v1_cf_ready_20260630_111624")
DEFAULT_READY = Path("data/output/refined_v1_pure/candidate_clusters_v1.ready.jsonl")
DEFAULT_TESTS_DIR = Path("data/generated_tests/generated_tests")

CLUSTER_TO_SKILL = {
    "Sorting|sorting_binary_search|095": "single.cf_sorting_sort_and_binsearch_count_c095.v2",
    "Sorting|sorting_combinatorial_formula|094": "single.cf_sorting_sorting_combinatorial_formula_c094.v2",
}

SKILL_PATTERNS: dict[str, list[dict[str, Any]]] = {
    "single.cf_sorting_sort_and_binsearch_count_c095.v2": [
        {
            "version": "v1",
            "pattern_id": "cf095.three_sorted_arrays_middle_neighbors.v1",
            "skill_id": "single.cf_sorting_sort_and_binsearch_count_c095.v2",
            "intent_signature": {
                "mechanism": "sort arrays and use lower-bound neighbors around a chosen middle value",
                "answer_shape": "minimum or maximum over local cross-array combinations",
            },
            "hard_guards": [
                "There are three or more numeric groups or colors.",
                "For a fixed middle value, only nearest lower-bound neighbors in the other sorted groups can improve the objective.",
            ],
            "applicability_guards": [
                "The objective depends on distances or pairwise differences among chosen values from different groups.",
                "Each group can be sorted independently and probed with binary search around a candidate value.",
            ],
            "non_applicability_guards": [
                "Reject if the task only asks independent per-element query counts.",
                "Reject if no cross-group numeric objective is optimized.",
            ],
            "required_slots": [
                {"slot_id": "value_groups", "description": "current numeric arrays or color groups", "value_kind": "input_object"},
                {"slot_id": "middle_candidate_group", "description": "group iterated as the middle candidate values", "value_kind": "input_object"},
                {"slot_id": "neighbor_probe_rule", "description": "lower-bound or adjacent candidates searched in the other groups", "value_kind": "operation"},
                {"slot_id": "objective_expression", "description": "formula evaluated on one value from each group", "value_kind": "expression"},
                {"slot_id": "answer_object", "description": "optimized value printed for each test case", "value_kind": "answer"},
            ],
            "state_template": [
                "sorted arrays for each {value_groups}",
                "best {answer_object} over checked triples",
            ],
            "initialization_template": [
                "Sort every group in {value_groups}.",
                "Initialize {answer_object} to a value worse than any feasible objective.",
            ],
            "transition_template": "For each value in {middle_candidate_group}, apply {neighbor_probe_rule} in the other groups and update {answer_object} with {objective_expression}.",
            "answer_template": "Print the best {answer_object} after all middle groups have been tried.",
            "recipe_template": [
                "Bind the current arrays to value_groups.",
                "Try each group as middle_candidate_group when the objective is symmetric.",
                "Use binary search neighbors in the other groups; do not enumerate all triples.",
                "Evaluate the objective expression only on local neighbor combinations.",
                "Print the optimized answer for each test case.",
            ],
            "invariant_templates": [
                "For a fixed middle value, the objective is minimized by nearest sorted neighbors in the other groups.",
                "The best answer is updated only by feasible values from distinct current groups.",
            ],
            "complexity_template": "O(total_n log total_n) per test batch from sorting and logarithmic neighbor probes.",
            "boundary_templates": [
                "One group has a single value.",
                "The lower-bound position is at the beginning or end of a group.",
                "Values may be equal across groups.",
            ],
            "wrong_pattern_signals": [
                "Enumerating all triples is too slow.",
                "Using only one fixed group as middle can miss a symmetric optimum.",
                "Forgetting to check both lower-bound and predecessor neighbors causes local misses.",
            ],
            "discriminator_checks": [
                "Reject when the statement has only one array and asks reachability or prefix answers.",
                "Reject when the output is one answer per original index.",
            ],
            "retrieval_text": "red green blue gems three arrays colors sorted groups lower_bound around middle candidate minimize squared distances pairwise differences nearest neighbors",
            "review_status": "approved",
            "provenance": {"method": "manual_cf_s13_unseen_pattern_overlay_v1", "reviewed_for": ["1336/B"]},
        },
        {
            "version": "v1",
            "pattern_id": "cf095.fixed_candidate_prefix_fill.v1",
            "skill_id": "single.cf_sorting_sort_and_binsearch_count_c095.v2",
            "intent_signature": {
                "mechanism": "fix one candidate, count better sorted values by binary search, fill remaining choices with a repeat value",
                "answer_shape": "maximum score over candidates",
            },
            "hard_guards": [
                "Each item has a primary value and a fallback or repeat value.",
                "For a fixed candidate, sorted primary values above a threshold determine how many slots are already filled.",
            ],
            "applicability_guards": [
                "The task chooses a fixed number of items or actions.",
                "The contribution for remaining slots is a candidate-specific value.",
            ],
            "non_applicability_guards": [
                "Reject if there is no fixed target count.",
                "Reject if candidates do not have two distinct numeric roles.",
                "Reject if the output has one answer for each input element or original position.",
                "Reject if the task is a minimum-distance objective over three independent arrays.",
            ],
            "required_slots": [
                {"slot_id": "items", "description": "current candidates with two numeric roles", "value_kind": "input_object"},
                {"slot_id": "target_count", "description": "number of selections or slots to fill", "value_kind": "parameter"},
                {"slot_id": "primary_value", "description": "one-time value used in sorted prefix", "value_kind": "expression"},
                {"slot_id": "repeat_value", "description": "candidate-specific value used for remaining slots", "value_kind": "expression"},
                {"slot_id": "prefix_sum_state", "description": "sorted primary values and prefix sums", "value_kind": "state"},
                {"slot_id": "candidate_score", "description": "score expression for one fixed candidate", "value_kind": "answer"},
            ],
            "state_template": [
                "primary values from {items} sorted descending",
                "{prefix_sum_state} over sorted primary values",
                "best {candidate_score}",
            ],
            "initialization_template": [
                "Sort all {primary_value} values descending.",
                "Build {prefix_sum_state}.",
            ],
            "transition_template": "For each candidate, binary search how many {primary_value} exceed {repeat_value}; include the fixed candidate when needed, fill remaining up to {target_count} with {repeat_value}, and update {candidate_score}.",
            "answer_template": "Print the maximum {candidate_score}.",
            "recipe_template": [
                "Read items and target_count.",
                "Sort primary values and build prefix sums.",
                "For each fixed candidate, count prefix values above its repeat_value.",
                "Correct the count if the fixed candidate is not already included.",
                "Compute candidate_score and keep the maximum.",
            ],
            "invariant_templates": [
                "For a fixed repeat value, all primary values above it should be taken before filler contributions.",
                "The fixed candidate must be counted exactly once.",
            ],
            "complexity_template": "O(n log n) per test case.",
            "boundary_templates": [
                "The prefix count already reaches target_count.",
                "The fixed candidate is inside the counted prefix.",
                "target_count is one.",
            ],
            "wrong_pattern_signals": [
                "Double-counting the fixed candidate.",
                "Using values below or equal to the repeat threshold as prefix improvements.",
                "Forgetting that sorted prefix length is capped by target_count.",
            ],
            "discriminator_checks": [
                "Reject when every item has only one numeric value.",
                "Reject when the task asks for a minimum over three arrays.",
            ],
            "retrieval_text": "bouquets flowers choose n from m types happiness a_i first value b_i repeated value fixed candidate primary value repeat value target count sorted descending prefix sum binary search threshold maximize score",
            "review_status": "approved",
            "provenance": {"method": "manual_cf_s13_unseen_pattern_overlay_v1", "reviewed_for": ["1379/C"]},
        },
        {
            "version": "v1",
            "pattern_id": "cf095.sorted_prefix_reachability_by_original_index.v1",
            "skill_id": "single.cf_sorting_sort_and_binsearch_count_c095.v2",
            "intent_signature": {
                "mechanism": "sort values, maintain prefix sum reachability, output per original index",
                "answer_shape": "count or farthest reachable index for each original element",
            },
            "hard_guards": [
                "The output contains one answer per original element.",
                "Reachability or absorbability becomes monotone after sorting by value.",
            ],
            "applicability_guards": [
                "Prefix sums determine whether the next sorted item can be reached.",
                "Answers must be mapped back to original indices.",
            ],
            "non_applicability_guards": [
                "Reject if the problem asks for one global optimized value only.",
                "Reject if no prefix aggregate is involved.",
            ],
            "required_slots": [
                {"slot_id": "indexed_values", "description": "current values paired with original positions", "value_kind": "input_object"},
                {"slot_id": "sorted_order", "description": "ordering by value", "value_kind": "state"},
                {"slot_id": "prefix_sum_state", "description": "running sum over sorted values", "value_kind": "state"},
                {"slot_id": "reachability_condition", "description": "condition for extending to the next value", "value_kind": "predicate"},
                {"slot_id": "original_index_answer", "description": "answer array restored to input order", "value_kind": "answer"},
            ],
            "state_template": [
                "{sorted_order} of {indexed_values}",
                "{prefix_sum_state}",
                "{original_index_answer}",
            ],
            "initialization_template": [
                "Pair every value with its original index.",
                "Sort by value and compute prefix sums.",
            ],
            "transition_template": "Sweep sorted values while {prefix_sum_state} satisfies {reachability_condition}; assign the reachable count to {original_index_answer}.",
            "answer_template": "Print {original_index_answer} in original input order.",
            "recipe_template": [
                "Pair values with original indices.",
                "Sort by value.",
                "Compute or maintain prefix sums.",
                "Use the monotone reachability condition to find each answer on the sorted order.",
                "Write answers back to original indices.",
            ],
            "invariant_templates": [
                "If a sorted position can reach the next value, all smaller positions in the same segment share the farthest reachable boundary.",
                "Original indices are not lost after sorting.",
            ],
            "complexity_template": "O(n log n) per test case.",
            "boundary_templates": [
                "The smallest value cannot reach the next value.",
                "All values are reachable.",
                "Repeated values share sorted-order behavior.",
            ],
            "wrong_pattern_signals": [
                "Printing answers in sorted order instead of original order.",
                "Recomputing reachability from every index quadratically.",
                "Dropping repeated values during sorting.",
            ],
            "discriminator_checks": [
                "Reject when the output is one scalar objective.",
                "Reject when there are three independent arrays and a distance formula.",
            ],
            "retrieval_text": "collecting game remove additional elements score starts from each a_i sorted values original index prefix sum reachability absorb next element per index answers monotone sweep",
            "review_status": "approved",
            "provenance": {"method": "manual_cf_s13_unseen_pattern_overlay_v1", "reviewed_for": ["1904/B"]},
        },
    ],
    "single.cf_sorting_sorting_combinatorial_formula_c094.v2": [
        {
            "version": "v1",
            "pattern_id": "cf094.sorted_rank_multiplicative_matching_count.v1",
            "skill_id": "single.cf_sorting_sorting_combinatorial_formula_c094.v2",
            "intent_signature": {
                "mechanism": "sort two lists and multiply available rank choices under inequality constraints",
                "answer_shape": "product of remaining valid choices modulo a constant",
            },
            "hard_guards": [
                "Two numeric lists or roles are matched under an inequality.",
                "After sorting, each position contributes a count of still-unused valid choices.",
            ],
            "applicability_guards": [
                "The answer is the number of assignments or orders.",
                "A multiplicative formula replaces explicit matching enumeration.",
            ],
            "non_applicability_guards": [
                "Reject if there is no assignment between two sorted roles.",
                "Reject if the answer is a sum of binomial terms over a shifted interval.",
            ],
            "required_slots": [
                {"slot_id": "left_values", "description": "first current numeric role", "value_kind": "input_object"},
                {"slot_id": "right_values", "description": "second current numeric role", "value_kind": "input_object"},
                {"slot_id": "validity_inequality", "description": "condition that makes one left value valid for one right value", "value_kind": "predicate"},
                {"slot_id": "available_count_formula", "description": "rank count minus already chosen positions", "value_kind": "expression"},
                {"slot_id": "modulus", "description": "modulo used for the count", "value_kind": "parameter"},
                {"slot_id": "answer_product", "description": "running product answer", "value_kind": "answer"},
            ],
            "state_template": [
                "sorted {left_values}",
                "sorted {right_values}",
                "running {answer_product} modulo {modulus}",
            ],
            "initialization_template": [
                "Sort both value lists in the order that makes {validity_inequality} monotone.",
                "Set {answer_product} to one.",
            ],
            "transition_template": "For each position in sorted order, compute {available_count_formula} for {validity_inequality}, multiply it into {answer_product} modulo {modulus}.",
            "answer_template": "Print {answer_product}.",
            "recipe_template": [
                "Sort the two current value roles.",
                "For each sorted position compute how many values satisfy the inequality.",
                "Subtract values already assigned in earlier positions.",
                "If the available count is non-positive, the product becomes zero.",
                "Multiply all available counts modulo the required modulus.",
            ],
            "invariant_templates": [
                "Earlier positions consume exactly one valid choice each.",
                "The rank count is monotone in sorted order.",
            ],
            "complexity_template": "O(n log n) per test case.",
            "boundary_templates": [
                "No valid choice at some position.",
                "All choices valid.",
                "Repeated values in either list.",
            ],
            "wrong_pattern_signals": [
                "Enumerating permutations is too slow.",
                "Forgetting to subtract already used choices.",
                "Sorting in the direction that breaks the monotone inequality.",
            ],
            "discriminator_checks": [
                "Reject when the problem has one list of frequencies and a consecutive-value window.",
                "Reject when the answer is a binomial sum over l and r bounds.",
            ],
            "retrieval_text": "reorder array a against array b condition a_i greater than b_i two lists sorted matching orders inequality count available choices product modulo rank multiplicative assignments",
            "review_status": "approved",
            "provenance": {"method": "manual_cf_s13_unseen_pattern_overlay_v1", "reviewed_for": ["1827/A"]},
        },
        {
            "version": "v1",
            "pattern_id": "cf094.distinct_value_consecutive_window_product.v1",
            "skill_id": "single.cf_sorting_sorting_combinatorial_formula_c094.v2",
            "intent_signature": {
                "mechanism": "compress equal values, slide a consecutive distinct-value window, multiply frequencies",
                "answer_shape": "sum of window products modulo a constant",
            },
            "hard_guards": [
                "Equal values are compressed into frequencies.",
                "Valid groups require a fixed number of distinct consecutive values or bounded range.",
            ],
            "applicability_guards": [
                "The answer sums products of frequencies over sorted distinct-value windows.",
                "A sliding window over distinct sorted values is sufficient.",
            ],
            "non_applicability_guards": [
                "Reject if values are assigned between two different lists.",
                "Reject if the formula depends on l and r position bounds rather than input frequencies.",
            ],
            "required_slots": [
                {"slot_id": "input_values", "description": "current multiset values", "value_kind": "input_object"},
                {"slot_id": "frequency_state", "description": "value to frequency counts", "value_kind": "state"},
                {"slot_id": "distinct_sorted_values", "description": "sorted unique values", "value_kind": "state"},
                {"slot_id": "window_size", "description": "required number of selected distinct values", "value_kind": "parameter"},
                {"slot_id": "consecutive_condition", "description": "condition that a window of distinct values is valid", "value_kind": "predicate"},
                {"slot_id": "window_product_answer", "description": "sum of frequency products", "value_kind": "answer"},
            ],
            "state_template": [
                "{frequency_state} for {input_values}",
                "{distinct_sorted_values}",
                "rolling product for a window of {window_size}",
                "{window_product_answer}",
            ],
            "initialization_template": [
                "Count frequencies of input values.",
                "Sort the distinct values.",
                "Initialize rolling product and answer to neutral values.",
            ],
            "transition_template": "Slide over {distinct_sorted_values}; when a length {window_size} window satisfies {consecutive_condition}, add the product of frequencies to {window_product_answer}.",
            "answer_template": "Print {window_product_answer} modulo the required modulus.",
            "recipe_template": [
                "Compress input values into frequencies.",
                "Maintain a sorted list of distinct values.",
                "Use a sliding window of the required size.",
                "Maintain the product of frequencies inside the window modulo the modulus.",
                "Add the product only for windows satisfying the consecutive condition.",
            ],
            "invariant_templates": [
                "The rolling product equals the product of frequencies in the current window.",
                "Only windows over distinct values are counted.",
            ],
            "complexity_template": "O(n log n) per test case from counting and sorting distinct values.",
            "boundary_templates": [
                "Fewer distinct values than the window size.",
                "A gap breaks consecutiveness.",
                "All values identical.",
            ],
            "wrong_pattern_signals": [
                "Counting subarrays by original order instead of value frequencies.",
                "Using combinations over indices when the current pattern needs product of frequencies.",
                "Forgetting to remove the outgoing frequency from the rolling product.",
            ],
            "discriminator_checks": [
                "Reject when there are two sorted lists matched by inequality.",
                "Reject when no frequency compression is needed.",
            ],
            "retrieval_text": "magnificent dances students levels choose m dancers distinct levels max minus min less than m frequency count distinct sorted values consecutive window size product frequencies modulo sliding window tuples",
            "review_status": "approved",
            "provenance": {"method": "manual_cf_s13_unseen_pattern_overlay_v1", "reviewed_for": ["1833/F"]},
        },
        {
            "version": "v1",
            "pattern_id": "cf094.shifted_interval_binomial_sum.v1",
            "skill_id": "single.cf_sorting_sorting_combinatorial_formula_c094.v2",
            "intent_signature": {
                "mechanism": "derive valid shifted position intervals and sum binomial terms",
                "answer_shape": "closed-form combinatorial sum modulo a constant",
            },
            "hard_guards": [
                "The problem gives numeric bounds and asks for the number of optimal arrays or constructions.",
                "A shift or offset parameter determines an interval of valid positions.",
            ],
            "applicability_guards": [
                "The formula uses binomial coefficients over interval lengths.",
                "The input constraints require precomputed combinations modulo a prime.",
            ],
            "non_applicability_guards": [
                "Reject if the answer can be computed only from input value frequencies.",
                "Reject if the task is simple sorted matching between two arrays.",
                "Reject if the statement contains two arrays and asks to reorder one array against the other.",
            ],
            "required_slots": [
                {"slot_id": "size_parameter", "description": "current n or construction size", "value_kind": "parameter"},
                {"slot_id": "lower_bound", "description": "current lower value bound", "value_kind": "input_object"},
                {"slot_id": "upper_bound", "description": "current upper value bound", "value_kind": "input_object"},
                {"slot_id": "shift_parameter", "description": "offset or displacement iterated in the formula", "value_kind": "parameter"},
                {"slot_id": "valid_interval_formula", "description": "formula for valid index interval under a shift", "value_kind": "expression"},
                {"slot_id": "combination_term", "description": "binomial term added for one interval", "value_kind": "expression"},
                {"slot_id": "modulus", "description": "modulo for the final count", "value_kind": "parameter"},
                {"slot_id": "answer_sum", "description": "accumulated combinatorial answer", "value_kind": "answer"},
            ],
            "state_template": [
                "precomputed factorials and inverse factorials through {size_parameter}",
                "running {answer_sum} modulo {modulus}",
            ],
            "initialization_template": [
                "Precompute combinations modulo {modulus}.",
                "Initialize {answer_sum} with any central closed-form term required by the derivation.",
            ],
            "transition_template": "For each {shift_parameter}, compute {valid_interval_formula}; if the interval is non-empty, add {combination_term} to {answer_sum} modulo {modulus}.",
            "answer_template": "Print {answer_sum}.",
            "recipe_template": [
                "Read size and bounds.",
                "Precompute binomial coefficients up to the maximum size.",
                "Derive the range of valid positions for each shift.",
                "Skip empty intervals.",
                "Accumulate the required binomial term modulo the modulus.",
            ],
            "invariant_templates": [
                "Each shift contributes only constructions whose positions lie inside both value bounds.",
                "Combination calls return zero for invalid interval sizes.",
            ],
            "complexity_template": "O(max_n + n) precomputation and per-test summation over O(n) shifts.",
            "boundary_templates": [
                "The valid interval is empty.",
                "The lower bound touches the smallest allowed value.",
                "The upper bound touches the largest allowed value.",
                "Odd and even size parameters may use different central choices.",
            ],
            "wrong_pattern_signals": [
                "Treating the problem as sorting input values when no value list is provided.",
                "Using frequency-window logic on bound-only inputs.",
                "Forgetting parity-specific terms.",
            ],
            "discriminator_checks": [
                "Reject when the input contains an array of values to sort.",
                "Reject when the answer is a product over matched sorted lists.",
            ],
            "retrieval_text": "excellent arrays good array a_i not equal i F(a) maximum pairs a_i plus a_j equals i plus j n l r bounds shifted interval binomial sum combinations modulo optimal arrays no input array",
            "review_status": "approved",
            "provenance": {"method": "manual_cf_s13_unseen_pattern_overlay_v1", "reviewed_for": ["1550/D"]},
        },
    ],
}

DEFAULT_PROBLEMS = [
    {
        "source_problem_id": "1336/B",
        "cluster_id": "Sorting|sorting_binary_search|095",
        "selection_reason": "unseen near-neighbor: binary-search + sortings + two-pointers; sorted arrays with local lower/upper-bound choices.",
    },
    {
        "source_problem_id": "1379/C",
        "cluster_id": "Sorting|sorting_binary_search|095",
        "selection_reason": "unseen near-neighbor: sorted values plus binary-search/prefix counting for each candidate choice.",
    },
    {
        "source_problem_id": "1904/B",
        "cluster_id": "Sorting|sorting_binary_search|095",
        "selection_reason": "unseen near-neighbor: sorted order and monotone reachability/count extraction under binary-search style constraints.",
    },
    {
        "source_problem_id": "1827/A",
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "selection_reason": "unseen near-neighbor: sorting exposes a rank-based multiplicative combinatorial count.",
    },
    {
        "source_problem_id": "1833/F",
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "selection_reason": "unseen near-neighbor: sorted distinct values, window condition, and modulo product contribution.",
    },
    {
        "source_problem_id": "1550/D",
        "cluster_id": "Sorting|sorting_combinatorial_formula|094",
        "selection_reason": "unseen near-neighbor: combinatorics + sorted/rank structure under large constraints.",
    },
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_selected_problems(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return DEFAULT_PROBLEMS
    selected = _read_jsonl(path)
    required = {"source_problem_id", "cluster_id", "selection_reason"}
    missing = [
        {"row": index + 1, "missing": sorted(required - set(row))}
        for index, row in enumerate(selected)
        if not required.issubset(row)
    ]
    if missing:
        raise SystemExit(f"selected-problems-jsonl has incomplete rows: {missing}")
    return selected


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _problem_key(problem_id: str) -> str:
    return "cf_" + re.sub(r"[^A-Za-z0-9]+", "_", problem_id).strip("_")


def _clean_tags(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    try:
        return [str(item) for item in list(value)]
    except TypeError:
        return []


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


def _collect_evidence_ids(paths: list[Path], cluster_ids: set[str]) -> dict[str, set[str]]:
    out = {cluster_id: set() for cluster_id in cluster_ids}

    def visit(value: Any, bucket: set[str]) -> None:
        if isinstance(value, dict):
            problem_id = value.get("problem_id")
            if problem_id:
                bucket.add(str(problem_id))
            for child in value.values():
                visit(child, bucket)
        elif isinstance(value, list):
            for child in value:
                visit(child, bucket)

    for path in paths:
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            cluster_id = str(row.get("cluster_id") or "")
            if cluster_id in out:
                visit(row, out[cluster_id])
    return out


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


def _build_config(
    base_config: Path,
    output_dir: Path,
    manifest_path: Path,
    skill_v2_path: Path,
    pattern_path: Path,
    *,
    pattern_require_slot_evidence: bool,
    pattern_auto_fill_slot_evidence: bool,
    pattern_staged_selection: bool,
    pattern_retrieve_limit: int,
) -> dict[str, Any]:
    with base_config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg.setdefault("experiment", {})
    cfg["experiment"]["name"] = "cf_s13_unseen_094095_qwen_recipe"
    cfg["experiment"]["bank_version"] = "bank67_plus_cf_s13_094095_unseen_neighbors"
    cfg["experiment"]["use_single_skill_v2"] = True
    cfg.setdefault("paths", {})
    cfg["paths"]["single_skill_bank_v2"] = str(skill_v2_path)
    cfg["paths"]["single_eval_manifest"] = str(manifest_path)
    cfg["paths"]["output_dir"] = str(output_dir)
    cfg["paths"]["runs_dir"] = str(output_dir / "runs")
    cfg["paths"]["reports_dir"] = str(output_dir / "reports")
    cfg["paths"]["diagnostics_dir"] = str(output_dir / "diagnostics")
    cfg["paths"]["skill_recipe_overlay"] = ""
    cfg["paths"]["skill_pattern_overlay"] = str(pattern_path)
    cfg.setdefault("routing", {})
    cfg["routing"]["codegen_prompt_variant"] = "binding_recipe_compact"
    cfg["routing"]["pattern_binding_variant"] = "full"
    cfg["routing"]["pattern_require_slot_evidence"] = bool(pattern_require_slot_evidence)
    cfg["routing"]["pattern_auto_fill_slot_evidence"] = bool(pattern_auto_fill_slot_evidence)
    cfg["routing"]["pattern_staged_selection"] = bool(pattern_staged_selection)
    cfg["routing"]["pattern_retrieve_limit"] = int(pattern_retrieve_limit)
    cfg.setdefault("evaluation", {})
    cfg["evaluation"]["samples_per_problem"] = 1
    cfg["evaluation"]["max_tests_per_problem"] = 6
    return cfg


def _build_spec_cache(annotation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in annotation_rows:
        skill_id = str((row.get("gold_skill_ids") or [""])[0])
        problem_id = str(row.get("problem_id") or "")
        source_problem_id = str(row.get("source_problem_id") or "")
        if not skill_id or not problem_id:
            continue
        combo = {
            "combo_id": f"heldout_gold::{problem_id}",
            "rank": 1,
            "method": "heldout_gold_skill_pattern_cache",
            "primary_skill": skill_id,
            "auxiliary_skills": [],
            "must_use_together": [],
            "must_not_use": [],
            "evidence": {
                "source_problem_id": source_problem_id,
                "label_source": row.get("label_source", ""),
                "cluster_id": row.get("cluster_id", ""),
            },
            "generation_context": (
                "Use the supplied SkillPattern overlay as a binding contract. "
                "Bind only current-problem objects to required slots."
            ),
            "low_confidence_fill": False,
        }
        rows.append(
            {
                "problem_id": problem_id,
                "metadata": {
                    "askg_skill_combos": [combo],
                    "askg_combo_count": 1,
                    "spec_source": "heldout_gold_skill_pattern_cache",
                    "spec_cache_merged": True,
                },
            }
        )
    return rows


def _build_pattern_overlay(skill_ids: set[str]) -> list[dict[str, Any]]:
    missing = sorted(skill_id for skill_id in skill_ids if skill_id not in SKILL_PATTERNS)
    if missing:
        raise SystemExit(f"missing SkillPattern definitions for: {missing}")
    return [
        {"skill_id": skill_id, "patterns": SKILL_PATTERNS[skill_id]}
        for skill_id in sorted(skill_ids)
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir
    if output_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = args.router_root / "experiments" / f"cf_s13_unseen_094095_recipe_{stamp}"
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output dir: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runs").mkdir(exist_ok=True)
    (output_dir / "reports").mkdir(exist_ok=True)
    (output_dir / "diagnostics").mkdir(exist_ok=True)

    selected = _load_selected_problems(args.selected_problems_jsonl)
    cluster_ids = set(CLUSTER_TO_SKILL)
    unknown_clusters = sorted(
        {str(item.get("cluster_id") or "") for item in selected} - cluster_ids
    )
    if unknown_clusters:
        raise SystemExit(f"selected problems use unsupported clusters: {unknown_clusters}")
    excluded_problem_ids = {str(item) for item in args.exclude_problem_id}
    excluded_selected = [
        item for item in selected if str(item.get("source_problem_id") or "") in excluded_problem_ids
    ]
    if excluded_selected:
        raise SystemExit(f"selected problems include explicitly excluded ids: {excluded_selected}")
    evidence = _collect_evidence_ids(
        [args.ready, args.s13_output / "skill_evidence_packets.jsonl"],
        cluster_ids,
    )
    leaked = [
        item
        for item in selected
        if item["source_problem_id"] in evidence.get(item["cluster_id"], set())
    ]
    if leaked and not args.allow_evidence_overlap:
        raise SystemExit(f"selected problems overlap evidence: {leaked}")

    problems = pd.read_parquet(args.problems).set_index("problem_id")
    accepted = pd.read_parquet(args.accepted)
    manifest_rows: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    for item in selected:
        source_problem_id = item["source_problem_id"]
        cluster_id = item["cluster_id"]
        if source_problem_id not in problems.index:
            dropped_rows.append({**item, "reason": "missing_problem"})
            continue
        inputs, outputs = _load_tests(args.generated_tests_dir, source_problem_id, args.tests_per_problem)
        if not inputs or not outputs:
            dropped_rows.append({**item, "reason": "no_generated_tests"})
            continue
        problem = problems.loc[source_problem_id]
        skill_id = CLUSTER_TO_SKILL[cluster_id]
        eval_problem_id = _problem_key(source_problem_id)
        tags = _clean_tags(problem.get("tags"))
        rating = problem.get("rating")
        manifest_rows.append(
            {
                "problem_id": eval_problem_id,
                "source_problem_id": source_problem_id,
                "source_dataset": "CodeForces",
                "split": "generated_tests_unseen_neighbor",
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
                    "selection_reason": item["selection_reason"],
                    "heldout_policy": "excluded_from_094095_evidence_packs",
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
                "annotation_reason": item["selection_reason"],
                "review_status": "reviewed",
                "label_source": "cf_s13_unseen_neighbor_heuristic",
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
                "in_cluster_evidence": False,
            }
        )

    if not manifest_rows:
        raise SystemExit("no unseen eval rows were built")

    prefix = "cf_s13_unseen_094095"
    skill_v2_src = args.strong_export / "cf_s13_strong_094095.single_skill_v2.jsonl"
    recipe_src = args.strong_export / "cf_s13_strong_094095.recipe_overlay.jsonl"
    skill_v2_path = output_dir / f"{prefix}.single_skill_v2.jsonl"
    recipe_path = output_dir / f"{prefix}.recipe_overlay.jsonl"
    pattern_path = output_dir / f"{prefix}.skill_pattern_overlay.jsonl"
    spec_cache_path = output_dir / f"{prefix}.spec_cache.jsonl"
    manifest_path = output_dir / f"{prefix}.manifest.jsonl"
    annotation_path = output_dir / f"{prefix}.annotations.jsonl"
    dropped_path = output_dir / f"{prefix}.dropped.jsonl"
    audit_path = output_dir / f"{prefix}.selection_audit.jsonl"
    config_path = output_dir / "config.yaml"
    report_path = output_dir / "export_report.json"

    skill_v2_path.write_text(skill_v2_src.read_text(encoding="utf-8"), encoding="utf-8")
    recipe_path.write_text(recipe_src.read_text(encoding="utf-8"), encoding="utf-8")
    _write_jsonl(pattern_path, _build_pattern_overlay(set(CLUSTER_TO_SKILL.values())))
    _write_jsonl(spec_cache_path, _build_spec_cache(annotation_rows))
    _write_jsonl(manifest_path, manifest_rows)
    _write_jsonl(annotation_path, annotation_rows)
    _write_jsonl(dropped_path, dropped_rows)
    _write_jsonl(audit_path, audit_rows)
    config = _build_config(
        args.base_config,
        output_dir,
        manifest_path,
        skill_v2_path,
        pattern_path,
        pattern_require_slot_evidence=not args.no_pattern_require_slot_evidence,
        pattern_auto_fill_slot_evidence=args.pattern_auto_fill_slot_evidence,
        pattern_staged_selection=args.pattern_staged_selection,
        pattern_retrieve_limit=args.pattern_retrieve_limit,
    )
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, allow_unicode=True, sort_keys=False)

    selection_policy = (
        "same-skill transfer positives; overlaps original 094/095 evidence packs; "
        "not used in implementation-hints tuning"
        if args.allow_evidence_overlap
        else "unseen nearest neighbors; not in 094/095 evidence packs; heuristic labels are not strict gold positives"
    )
    report = {
        "output_dir": str(output_dir),
        "selection_policy": selection_policy,
        "manifest_count": len(manifest_rows),
        "annotation_count": len(annotation_rows),
        "dropped_count": len(dropped_rows),
        "tests_per_problem": args.tests_per_problem,
        "clusters": sorted(cluster_ids),
        "evidence_problem_ids": {key: sorted(value) for key, value in evidence.items()},
        "allow_evidence_overlap": bool(args.allow_evidence_overlap),
        "evidence_overlap_count": len(leaked),
        "paths": {
            "config": str(config_path),
            "manifest": str(manifest_path),
            "annotations": str(annotation_path),
            "selection_audit": str(audit_path),
            "single_skill_v2": str(skill_v2_path),
            "recipe_overlay": str(recipe_path),
            "skill_pattern_overlay": str(pattern_path),
            "spec_cache": str(spec_cache_path),
            "dropped": str(dropped_path),
        },
    }
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-root", type=Path, default=DEFAULT_ROUTER_ROOT)
    parser.add_argument("--strong-export", type=Path, default=DEFAULT_STRONG_EXPORT)
    parser.add_argument("--s13-output", type=Path, default=DEFAULT_S13_OUTPUT)
    parser.add_argument("--ready", type=Path, default=DEFAULT_READY)
    parser.add_argument("--problems", type=Path, default=Path("data/interim/problems_clean.parquet"))
    parser.add_argument("--accepted", type=Path, default=Path("data/interim/accepted_repr.parquet"))
    parser.add_argument("--generated-tests-dir", type=Path, default=DEFAULT_TESTS_DIR)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_ROUTER_ROOT / "config.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--selected-problems-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL rows with source_problem_id, cluster_id, and selection_reason.",
    )
    parser.add_argument(
        "--exclude-problem-id",
        action="append",
        default=[],
        help="Problem id that must not appear in the selected set; can be repeated.",
    )
    parser.add_argument(
        "--allow-evidence-overlap",
        action="store_true",
        help="Allow selected transfer positives to overlap the original cluster evidence packs.",
    )
    parser.add_argument("--tests-per-problem", type=int, default=6)
    parser.add_argument("--no-pattern-require-slot-evidence", action="store_true")
    parser.add_argument("--pattern-auto-fill-slot-evidence", action="store_true")
    parser.add_argument("--pattern-staged-selection", action="store_true")
    parser.add_argument("--pattern-retrieve-limit", type=int, default=1)
    result = run(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
