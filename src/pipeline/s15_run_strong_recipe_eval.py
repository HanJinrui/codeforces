"""Run forced recipe-codegen eval for the two strong s13 Codeforces skills."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_EXPORT_DIR = Path(
    "/home/hjr/algo-skill-factory/skill_router_mvp/experiments/"
    "cf_s13_strong_094095_20260630_1205"
)
DEFAULT_S13_OUTPUT = Path("data/output/skill_build_v1_cf_ready_20260630_111624")
DEFAULT_ROUTER_ROOT = Path("/home/hjr/algo-skill-factory/skill_router_mvp")
DEFAULT_BASELINE_RUN_TAG = "cf_s13_strong_094095_direct_vs_forced_legacy_s1"
ROUTER_ALIAS = "skill_router_mvp_src"
MOD_1E9_7 = "1000000007"
MOD_998 = "998244353"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _clean_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            out.append(text)
    return out


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = " ".join(str(item or "").split()).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _first_failure(execution: dict[str, Any]) -> dict[str, str]:
    for test in execution.get("per_test") or []:
        if not test.get("passed"):
            return {
                "reason": str(test.get("reason") or ""),
                "stderr": str(test.get("stderr") or "").strip()[:500],
                "stdout": str(test.get("stdout") or "").strip()[:300],
                "expected": str(test.get("expected") or "").strip()[:300],
            }
    return {}


def _install_router_package(router_root: Path) -> None:
    src_dir = router_root.resolve() / "src"
    init_path = src_dir / "__init__.py"
    if not init_path.exists():
        raise SystemExit(f"router src package not found: {src_dir}")
    existing = sys.modules.get(ROUTER_ALIAS)
    if existing is not None and str(src_dir) in list(getattr(existing, "__path__", [])):
        return
    spec = importlib.util.spec_from_file_location(
        ROUTER_ALIAS,
        init_path,
        submodule_search_locations=[str(src_dir)],
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"could not load router package from {init_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[ROUTER_ALIAS] = module
    spec.loader.exec_module(module)


def _router_api(router_root: Path) -> dict[str, Any]:
    _install_router_package(router_root)
    return {
        "load_settings": importlib.import_module(f"{ROUTER_ALIAS}.config").load_settings,
        "PromptBuilder": importlib.import_module(f"{ROUTER_ALIAS}.prompt_builder").PromptBuilder,
        "QwenLocalClient": importlib.import_module(f"{ROUTER_ALIAS}.qwen_client").QwenLocalClient,
        "CodeGenerator": importlib.import_module(f"{ROUTER_ALIAS}.generator").CodeGenerator,
        "PythonExecutor": importlib.import_module(f"{ROUTER_ALIAS}.executor").PythonExecutor,
        "io_contract_hint": importlib.import_module(f"{ROUTER_ALIAS}.executor").io_contract_hint,
        "CodegenSkillSpec": importlib.import_module(f"{ROUTER_ALIAS}.schemas").CodegenSkillSpec,
    }


SPECIALIZATIONS: dict[str, dict[str, Any]] = {
    "cf_1538_C": {
        "objective": "Count pairs i < j with l <= a[i] + a[j] <= r for each test case.",
        "input_variables": ["t", "n", "l", "r", "array a of length n"],
        "state_variables": ["sorted array a", "current left index i", "binary-search range in suffix i+1..n-1"],
        "decision_variables": ["low target l - a[i]", "high target r - a[i]", "valid suffix interval [L, R]"],
        "constraints": [
            "Sum of n over test cases is at most 2e5; O(n log n) per total input is required.",
            "Use Python int for the answer because the number of pairs can exceed 32-bit.",
        ],
        "input_objects": [
            "Each test case gives n, l, r and an array a.",
            "The pair condition is a range on a[i] + a[j], so for fixed i the valid j values form one sorted suffix interval.",
        ],
        "state_definition": [
            "Sort a ascending.",
            "For each index i, search only in positions greater than i to enforce i < j.",
        ],
        "initialization": [
            "Use `from bisect import bisect_left, bisect_right`.",
            "For each test case, set ans = 0 after sorting a.",
        ],
        "transition": (
            "For each i, set lo = l - a[i] and hi = r - a[i]. "
            "L = bisect_left(a, lo, i + 1), R_exclusive = bisect_right(a, hi, i + 1); "
            "add max(0, R_exclusive - L)."
        ),
        "answer": "Print ans for each test case on its own line.",
        "recipe": [
            "Parse all integers from stdin; first integer is t.",
            "For each case read n, l, r, then n values.",
            "Sort the array ascending.",
            "For every i from 0 to n-1, use bisect_left and bisect_right with lo=i+1 to count partners in [l-a[i], r-a[i]].",
            "Append the integer answer for the case; finally print newline-joined answers.",
        ],
        "self_tests": [
            "n=3, a=[1,2,3], l=3, r=4 gives 2 pairs.",
            "If l and r are equal, bisect_left and bisect_right must still count exact sums.",
        ],
        "wrong": [
            "Do not use a single two-pointer pass that counts all sums in [l,r] at once; it is easy to count invalid lower-bound pairs.",
            "Do not binary search the whole array without lo=i+1; that counts self-pairs or duplicates pairs.",
        ],
    },
    "cf_1166_C": {
        "objective": "Count unordered pairs whose absolute-value intervals satisfy the legend condition.",
        "input_variables": ["n", "array a of n distinct integers"],
        "state_variables": ["absolute values b = sorted(abs(a[i]))"],
        "decision_variables": ["largest j with b[j] <= 2*b[i]"],
        "constraints": [
            "n is at most 2e5, so sorting plus one binary search per element is acceptable.",
            "Input values can be negative; the algorithm uses absolute values.",
        ],
        "input_objects": [
            "The condition is equivalent to max(abs(x), abs(y)) <= 2 * min(abs(x), abs(y)).",
            "After converting all values to abs, sort them ascending.",
        ],
        "state_definition": [
            "b is the sorted list of absolute values.",
            "For fixed i, all valid j > i are b[j] <= 2*b[i].",
        ],
        "initialization": [
            "Use `from bisect import bisect_right`.",
            "Read n and the n integers; set b = sorted(abs(x) for x in a).",
        ],
        "transition": (
            "For each i, pos = bisect_right(b, 2*b[i], i + 1); "
            "add pos - i - 1 to the answer."
        ),
        "answer": "Print the total number of unordered valid pairs.",
        "recipe": [
            "Parse n and the array.",
            "Convert every value to abs before sorting.",
            "For each i, count later values at most twice b[i] with bisect_right.",
            "Sum counts in a Python int and print it.",
        ],
        "self_tests": [
            "For absolute values [1,2,4], valid pairs are (1,2) and (2,4), not (1,4).",
            "Negative inputs must behave the same as their absolute values.",
        ],
        "wrong": [
            "Do not sort signed values directly; the problem is about absolute values.",
            "Do not count ordered pairs; only j > i should be counted.",
        ],
    },
    "cf_1324_D": {
        "objective": "Count topic pairs i < j where a[i] + a[j] > b[i] + b[j].",
        "input_variables": ["n", "array a", "array b"],
        "state_variables": ["c[i] = a[i] - b[i]", "sorted c"],
        "decision_variables": ["first j > i with c[j] > -c[i]"],
        "constraints": [
            "n is at most 2e5, so O(n log n) is required.",
            "The answer can be O(n^2); use Python int.",
        ],
        "input_objects": [
            "Transform the inequality into c[i] + c[j] > 0 where c[i] = a[i] - b[i].",
            "After sorting c, valid partners for each i form a suffix.",
        ],
        "state_definition": [
            "c is sorted ascending.",
            "For fixed i, all j after bisect_right(c, -c[i]) are valid.",
        ],
        "initialization": [
            "Use `from bisect import bisect_right`.",
            "Build c with zip(a, b), then sort c.",
        ],
        "transition": (
            "For each i, pos = bisect_right(c, -c[i], i + 1); "
            "add n - pos because c[j] must be strictly greater than -c[i]."
        ),
        "answer": "Print the total number of good pairs.",
        "recipe": [
            "Read n, then arrays a and b.",
            "Compute diff list c[i] = a[i] - b[i] and sort it.",
            "For each i, binary-search the first later diff greater than -c[i].",
            "Add all later elements from that position to the end.",
        ],
        "self_tests": [
            "Strict > means use bisect_right(c, -c[i]), not bisect_left.",
            "If all c values are non-positive, the answer can still be non-zero when two negatives sum positive is impossible; check zero boundary carefully.",
        ],
        "wrong": [
            "Do not compare a and b independently after sorting; only the difference array preserves the pair condition.",
            "Do not use >= 0; the original inequality is strict.",
        ],
    },
    "cf_1444_B": {
        "objective": "Sum partition costs over all ways to split 2n numbers into two subsequences of length n.",
        "input_variables": ["n", "array a of length 2n"],
        "state_variables": ["sorted array a", "sum of lower half", "sum of upper half", "combination factor C(2n,n)"],
        "decision_variables": ["position of each value in lower or upper half"],
        "constraints": [
            "n is at most 150000; use O(n log n) sorting and O(n) factorial precompute.",
            f"All arithmetic in the final answer is modulo {MOD_998}.",
        ],
        "input_objects": [
            "After sorting, the total per partition depends on sum(upper n) - sum(lower n).",
            "The statement counts different choices of indices for subsequence p; there are C(2n,n) such partitions.",
        ],
        "state_definition": [
            "a is sorted ascending.",
            "diff = sum(a[n:]) - sum(a[:n]).",
            "comb = C(2n, n) modulo 998244353.",
        ],
        "initialization": [
            f"Set MOD = {MOD_998}.",
            "Precompute factorials and inverse factorials up to 2*n, or compute C(2n,n) with factorials.",
            "Use pow(x, MOD-2, MOD) for modular inverse.",
        ],
        "transition": (
            "The coefficient for the sorted half-difference is C(2n,n). "
            "Answer = diff % MOD * coefficient % MOD."
        ),
        "answer": "Print the modulo answer.",
        "recipe": [
            "Read n and 2*n values; sort ascending.",
            "Compute diff = sum(largest n values) - sum(smallest n values).",
            "Precompute factorial and inverse factorial arrays up to 2*n.",
            "Compute comb = C(2*n, n).",
            "Print diff * comb modulo 998244353.",
        ],
        "self_tests": [
            "n=1, a=[1,4] gives two partitions each cost 3; answer is 6.",
            "For n=1, diff=3 and C(2,1)=2, so do not divide the combination coefficient by 2.",
        ],
        "wrong": [
            "Do not enumerate partitions.",
            "Do not divide by 2; the problem treats the selected index set for p as the partition identity.",
            "Do not use integer division on a modular combination.",
        ],
    },
    "cf_1462_E2": {
        "objective": "Count m-index tuples where max(a chosen) - min(a chosen) <= k modulo 1e9+7.",
        "input_variables": ["t", "n", "m", "k", "array a"],
        "state_variables": ["sorted array a", "right pointer or bisect boundary", "nCr table"],
        "decision_variables": ["number of elements after i within a[i] + k"],
        "constraints": [
            "Total n over test cases is at most 2e5; precompute factorials once up to max n.",
            f"All answers are modulo {MOD_1E9_7}.",
        ],
        "input_objects": [
            "After sorting, fix a[i] as the minimum selected value.",
            "Among later elements <= a[i] + k, choose m-1 of them.",
        ],
        "state_definition": [
            "a is sorted ascending.",
            "For each left index i, r is the first index with a[r] > a[i] + k.",
            "cnt = r - i - 1 available later elements.",
        ],
        "initialization": [
            "Use MOD = 1000000007.",
            "Precompute factorial and inverse factorial up to the maximum n in the input.",
            "Define nCr(n, r) returning 0 if r < 0 or r > n.",
        ],
        "transition": "For each i, add C(r - i - 1, m - 1), where r = bisect_right(a, a[i] + k).",
        "answer": "Print one answer per test case.",
        "recipe": [
            "Parse all test cases first or scan once to know maximum n for factorial precompute.",
            "For each case, sort a.",
            "For each i, find r = bisect_right(a, a[i] + k, i + 1).",
            "Add nCr(r - i - 1, m - 1) modulo 1e9+7.",
            "Print answers line by line.",
        ],
        "self_tests": [
            "If m == 1, every single element is a valid tuple, so answer is n.",
            "When r - i - 1 < m - 1, nCr must return 0.",
        ],
        "wrong": [
            "Do not use C(r-i, m); a[i] is already fixed as the minimum, so choose only m-1 later elements.",
            "Do not recompute modular inverses inside the O(n) loop.",
        ],
    },
    "cf_1876_B": {
        "objective": "Sum the maximum reachable value over all non-empty choices of black indices.",
        "input_variables": ["n", "array a indexed from 1"],
        "state_variables": [
            "best[i] = max original a[j] over multiples j of i",
            "sorted best values",
            "powers of two modulo 998244353",
        ],
        "decision_variables": ["group of equal sorted best values", "coefficient for choosing at least one value from a group"],
        "constraints": [
            "n is at most 1e5; harmonic multiples loops sum to O(n log n).",
            f"All arithmetic in the final sum is modulo {MOD_998}.",
        ],
        "input_objects": [
            "If index i is black, every multiple of i becomes black or green, so its score contribution uses the maximum a over multiples of i.",
            "After replacing each i by best[i], choosing black indices becomes choosing a non-empty subset of best values; the score is the maximum selected best value.",
        ],
        "state_definition": [
            "For every i from 1 to n, update best[i] with values at multiples 2i, 3i, ...",
            "Sort best[1..n] ascending.",
            "For equal value group [l, r] in 0-based sorted order, coefficient is 2^l * (2^(r-l+1) - 1).",
        ],
        "initialization": [
            f"Set MOD = {MOD_998}.",
            "Use 1-based indexing for the multiples loop.",
            "Precompute pow2[i] = 2^i mod MOD for i=0..n.",
        ],
        "transition": (
            "First compute best[i] = max(original_a[j] for j multiple of i), assigning to best[i] only. "
            "After sorting best, scan equal-value groups. For group start l and length g, "
            "add value * pow2[l] * (pow2[g] - 1) modulo MOD."
        ),
        "answer": "Print the modulo sum.",
        "recipe": [
            "Read n and a[1..n].",
            "For each i, compute best[i] = max(a[i], a[2*i], a[3*i], ...); the assignment target is best[i], not best[j].",
            "Sort best[1..n] ascending.",
            "Precompute powers of two modulo 998244353.",
            "Group equal values with 0-based start l and length g; add value * pow2[l] * (pow2[g]-1).",
            "Print the accumulated answer modulo 998244353.",
        ],
        "self_tests": [
            "For n=1, the answer is a[1].",
            "Equal best values must be grouped; otherwise the same maximum value is over-counted.",
            "For n=2 and a=[1,10], best=[10,10], so all three non-empty choices score 10 and the answer is 30.",
        ],
        "wrong": [
            "Do not use the original a values directly after sorting; first replace each index by the maximum over its multiples.",
            "Do not propagate a divisor value into best[j]; the multiples loop must gather multiples into best[i].",
            "Do not use only the group length in the coefficient; values smaller than this group contribute the pow2[l] factor.",
            "Do not count the empty black-index set.",
        ],
    },
}


def _contract_maps(s13_output: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_skill: dict[str, dict[str, Any]] = {}
    by_cluster: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(s13_output / "skill_contracts.validated.jsonl"):
        skill_id = str(row.get("skill_id") or "")
        cluster_id = str(row.get("cluster_id") or "")
        if skill_id:
            by_skill[skill_id] = row
        if cluster_id:
            by_cluster[cluster_id] = row
    return by_skill, by_cluster


def _overlay_map(export_dir: Path) -> dict[str, dict[str, Any]]:
    path = export_dir / "cf_s13_strong_094095.recipe_overlay.jsonl"
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        skill_id = str(row.get("skill_id") or "")
        if skill_id:
            out[skill_id] = row.get("qwen_codegen_recipe_compact") or {}
    return out


def _annotation_map(export_dir: Path) -> dict[str, dict[str, Any]]:
    path = export_dir / "cf_s13_strong_094095.annotations.jsonl"
    return {str(row.get("problem_id") or ""): row for row in _read_jsonl(path)}


def _generic_skill_text(contract: dict[str, Any], overlay: dict[str, Any]) -> dict[str, list[str] | str]:
    decision = contract.get("decision_contract") or {}
    derivation = contract.get("derivation_contract") or {}
    implementation = contract.get("implementation_contract") or {}
    verification = contract.get("verification_contract") or {}
    binding_slots = overlay.get("binding_slots") if isinstance(overlay.get("binding_slots"), dict) else {}
    return {
        "activation": _clean_list(overlay.get("activation_signals") or decision.get("observable_signals")),
        "input_objects": _clean_list(binding_slots.get("input_objects") or implementation.get("specialization_slots")),
        "state_objects": _clean_list(binding_slots.get("state_objects") or [derivation.get("state_definition")]),
        "recipe": _clean_list(overlay.get("implementation_recipe_template") or derivation.get("transition_rules")),
        "transition": str(overlay.get("core_transition_template") or derivation.get("core_invariant") or ""),
        "invariants": _clean_list(overlay.get("state_update_invariants") or [derivation.get("core_invariant")]),
        "hints": _clean_list(overlay.get("python_impl_hints") or implementation.get("python_impl_hints")),
        "edge_cases": _clean_list(overlay.get("edge_case_checks") or verification.get("edge_cases")),
        "wrong": _clean_list(overlay.get("wrong_template_traps") or verification.get("wrong_template_traps")),
        "self_checks": _clean_list(overlay.get("self_check_micro_cases") or verification.get("self_checks")),
        "rejections": _clean_list(decision.get("rejection_rules")),
        "time": str(implementation.get("time_complexity") or ""),
        "space": str(implementation.get("space_complexity") or ""),
    }


def _build_spec(
    problem: dict[str, Any],
    annotation: dict[str, Any],
    contract: dict[str, Any],
    overlay: dict[str, Any],
) -> dict[str, Any]:
    problem_id = str(problem.get("problem_id") or "")
    special = SPECIALIZATIONS.get(problem_id)
    if special is None:
        raise SystemExit(f"missing problem specialization for {problem_id}")
    skill_id = str((annotation.get("gold_skill_ids") or problem.get("metadata", {}).get("skill_id") or [""])[0])
    generic = _generic_skill_text(contract, overlay)
    title = str((problem.get("metadata") or {}).get("title") or problem_id)
    why_positive = str((problem.get("metadata") or {}).get("why_positive") or annotation.get("annotation_reason") or "")
    time_complexity = str((contract.get("implementation_contract") or {}).get("time_complexity") or "")
    space_complexity = str((contract.get("implementation_contract") or {}).get("space_complexity") or "")
    complexity = " ".join(part for part in [time_complexity, space_complexity] if part).strip()
    if not complexity:
        complexity = "O(n log n) or better for the stated constraints."

    required_data_structures = _dedupe(
        [
            *special["state_variables"],
            *generic["state_objects"],
            *generic["hints"],
        ]
    )
    required_loops = _dedupe([*special["recipe"], *generic["recipe"]])
    required_invariants = _dedupe([special["transition"], *generic["invariants"]])
    required_boundaries = _dedupe([*special["constraints"], *generic["edge_cases"]])
    forbidden = _dedupe(
        [
            "Do not use O(n^2), O(2^n), or partition/subset enumeration for the large constraints.",
            *special["wrong"],
            *generic["rejections"],
        ]
    )
    self_tests = _dedupe([*special["self_tests"], *generic["self_checks"]])
    counterexamples = _dedupe([*special["wrong"], *generic["wrong"]])

    return {
        "primary_skill": skill_id,
        "skill_applicability": (
            f"{title}: {why_positive} Use this skill because the problem-specific binding "
            f"reduces the task to {special['transition']}"
        ),
        "problem_to_skill_binding": {
            "input_variables": special["input_variables"],
            "state_variables": special["state_variables"],
            "decision_variables": special["decision_variables"],
            "objective": special["objective"],
            "constraints_meaning": special["constraints"],
        },
        "binding_card": {
            "problem_goal": special["objective"],
            "input_objects": _dedupe([*special["input_objects"], *generic["input_objects"]]),
            "constraint_scale": _dedupe([*special["constraints"], *generic["activation"]]),
            "primary_algorithm": str(contract.get("mechanism_id") or skill_id),
            "auxiliary_algorithms": [],
            "state_definition": _dedupe([*special["state_definition"], *generic["state_objects"]]),
            "transition_or_decision_rule": special["transition"],
            "initialization": special["initialization"],
            "answer_extraction": special["answer"],
            "complexity": complexity,
            "boundary_conditions": _dedupe([*special["self_tests"], *generic["edge_cases"]]),
        },
        "implementation_contract": {
            "required_data_structures": required_data_structures,
            "required_loops_or_recursions": required_loops,
            "required_invariants": required_invariants,
            "required_boundaries": required_boundaries,
            "forbidden_complexities": forbidden,
            "io_format_notes": "Standard input/output. Print exactly the requested integer answer(s), newline-separated when there are multiple test cases.",
            "self_tests": self_tests,
            "counterexamples": counterexamples,
        },
        "implementation_recipe": _dedupe([*special["recipe"], *generic["recipe"], *generic["hints"]]),
        "core_formula_or_transition": special["transition"],
        "necessary_formula_derivation": why_positive,
        "sample_walkthrough": "Use the self-tests in Constraints as micro-checks while implementing.",
        "known_wrong_approaches": forbidden,
        "implementation_invariant_check": required_invariants,
        "edge_cases": required_boundaries,
        "io_contract_notes": "stdio",
        "complexity_target": complexity,
        "must_use_together": [],
        "must_not_use": [
            {"skill_id": "bruteforce_enumeration", "reason": "violates the stated constraints"},
            {"skill_id": "legacy_hint_only", "reason": "this experiment requires explicit binding recipe injection"},
        ],
        "implementation_risks": counterexamples,
    }


def _summarize_run_rows(rows: list[dict[str, Any]], *, mode_key: str = "mode") -> dict[str, Any]:
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_mode[str(row.get(mode_key) or "")].append(row)
    out: dict[str, Any] = {}
    for mode, mode_rows in by_mode.items():
        reason_counts: Counter[str] = Counter()
        passed = 0
        total_tests = 0
        passed_tests = 0
        per_problem = {}
        for row in mode_rows:
            if "execution" in row:
                execution = row["execution"]
            else:
                sample = (row.get("samples") or [{}])[0]
                attempts = sample.get("attempts") or [{}]
                final_idx = int(sample.get("final_attempt") or 0)
                execution = attempts[final_idx].get("execution") or {}
            passed += int(bool(execution.get("all_passed")))
            total_tests += int(execution.get("num_tests") or 0)
            passed_tests += int(execution.get("num_passed") or 0)
            reason_counts.update({str(k): int(v) for k, v in (execution.get("reason_summary") or {}).items()})
            per_problem[str(row.get("problem_id") or "")] = {
                "all_passed": bool(execution.get("all_passed")),
                "num_passed": int(execution.get("num_passed") or 0),
                "num_tests": int(execution.get("num_tests") or 0),
                "reason_summary": execution.get("reason_summary") or {},
                "first_failure": _first_failure(execution),
            }
        problems = len(mode_rows)
        out[mode] = {
            "problems": problems,
            "passed_problems": passed,
            "pass_at_1": (passed / problems) if problems else 0.0,
            "passed_tests": passed_tests,
            "total_tests": total_tests,
            "test_pass_rate": (passed_tests / total_tests) if total_tests else 0.0,
            "reason_counts": dict(sorted(reason_counts.items())),
            "per_problem": per_problem,
        }
    return out


def _load_baseline_summary(export_dir: Path, run_tag: str) -> dict[str, Any]:
    run_path = export_dir / "runs" / f"{run_tag}.jsonl"
    if not run_path.exists():
        return {}
    return _summarize_run_rows(_read_jsonl(run_path))


def run(args: argparse.Namespace) -> dict[str, Any]:
    export_dir = args.export_dir.resolve()
    s13_output = args.s13_output.resolve()
    if args.output_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = args.router_root / "experiments" / f"cf_s13_strong_094095_recipe_{stamp}"
    else:
        output_dir = args.output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise SystemExit(f"refusing to overwrite non-empty output dir without --resume: {output_dir}")
    (output_dir / "runs").mkdir(parents=True, exist_ok=True)
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    (output_dir / "diagnostics" / "prompts").mkdir(parents=True, exist_ok=True)

    api = _router_api(args.router_root)
    overrides: dict[str, Any] = {}
    if args.model_device_map:
        overrides["model"] = {"device_map": args.model_device_map}
    if args.model_dtype:
        overrides.setdefault("model", {})
        overrides["model"]["dtype"] = args.model_dtype
    settings = api["load_settings"](export_dir / "config.yaml", overrides=overrides)
    prompts = api["PromptBuilder"](settings)
    llm = api["QwenLocalClient"](settings)
    generator = api["CodeGenerator"](settings, llm, prompts)
    executor = api["PythonExecutor"](settings)
    CodegenSkillSpec = api["CodegenSkillSpec"]
    io_contract_hint = api["io_contract_hint"]

    manifest_rows = _read_jsonl(export_dir / "cf_s13_strong_094095.manifest.jsonl")
    if args.limit > 0:
        manifest_rows = manifest_rows[: args.limit]
    annotations = _annotation_map(export_dir)
    contracts_by_skill, contracts_by_cluster = _contract_maps(s13_output)
    overlays = _overlay_map(export_dir)

    spec_rows: list[dict[str, Any]] = []
    for problem in manifest_rows:
        problem_id = str(problem.get("problem_id") or "")
        annotation = annotations.get(problem_id)
        if not annotation:
            raise SystemExit(f"missing annotation for {problem_id}")
        skill_id = str((annotation.get("gold_skill_ids") or [""])[0])
        contract = contracts_by_skill.get(skill_id)
        if not contract:
            cluster_id = str(annotation.get("cluster_id") or (problem.get("metadata") or {}).get("cluster_id") or "")
            contract = contracts_by_cluster.get(cluster_id)
        if not contract:
            raise SystemExit(f"missing s13 contract for {problem_id} / {skill_id}")
        spec = _build_spec(problem, annotation, contract, overlays.get(skill_id, {}))
        validated = CodegenSkillSpec.model_validate(spec).model_dump(mode="json")
        spec_rows.append(
            {
                "problem_id": problem_id,
                "source_problem_id": problem.get("source_problem_id", ""),
                "skill_id": skill_id,
                "metadata": {
                    "title": (problem.get("metadata") or {}).get("title", ""),
                    "cluster_id": (problem.get("metadata") or {}).get("cluster_id", ""),
                    "spec_source": "deterministic_s13_contract_plus_problem_recipe",
                },
                "askg_codegen_specs": [validated],
                "spec_status": ["valid"],
                "binding_status": ["valid"],
                "contract_status": ["valid"],
            }
        )

    specs_path = output_dir / "cf_s13_strong_094095.recipe_specs.jsonl"
    _write_jsonl(specs_path, spec_rows)
    if args.dry_run:
        return {
            "status": "dry_run",
            "output_dir": str(output_dir),
            "specs": str(specs_path),
            "problems": len(spec_rows),
        }

    run_tag = args.run_tag or f"cf_s13_strong_094095_forced_recipe_s{args.samples}"
    run_path = output_dir / "runs" / f"{run_tag}.jsonl"
    partial_path = output_dir / "runs" / f"{run_tag}.partial.jsonl"
    rows: list[dict[str, Any]] = []
    completed: set[tuple[str, int]] = set()
    if args.resume and partial_path.exists():
        rows = _read_jsonl(partial_path)
        for row in rows:
            completed.add((str(row.get("problem_id") or ""), int(row.get("sample_index") or 0)))
        print(f"[s15] resume loaded {len(rows)} completed sample rows", flush=True)

    specs_by_problem = {row["problem_id"]: row for row in spec_rows}
    for index, problem in enumerate(manifest_rows, start=1):
        problem_id = str(problem.get("problem_id") or "")
        spec_data = (specs_by_problem[problem_id]["askg_codegen_specs"] or [])[0]
        spec = CodegenSkillSpec.model_validate(spec_data)
        io_hint = io_contract_hint(problem)
        system, user = prompts.code_askg_binding_recipe_compact(
            str(problem.get("problem_statement") or ""),
            spec,
            io_hint,
        )
        prompt_hash = hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest()
        prompt_path = output_dir / "diagnostics" / "prompts" / f"{problem_id}.prompt.txt"
        if not prompt_path.exists():
            prompt_path.write_text(system + "\n\n" + user, encoding="utf-8")
        for sample_index in range(args.samples):
            if (problem_id, sample_index) in completed:
                continue
            print(f"[s15] recipe {index}/{len(manifest_rows)} {problem_id} sample={sample_index}", flush=True)
            started = time.perf_counter()
            seed = int(settings.seed) + index * 100 + sample_index
            code = generator.askg_binding_recipe_compact(
                str(problem.get("problem_statement") or ""),
                spec,
                sample_index=sample_index,
                seed=seed,
                io_hint=io_hint,
            )
            execution = executor.execute(code, dict(problem.get("input_output") or {}))
            latency_ms = int((time.perf_counter() - started) * 1000)
            execution_json = execution.model_dump(mode="json")
            row = {
                "problem_id": problem_id,
                "source_problem_id": problem.get("source_problem_id", ""),
                "scope": problem.get("scope", "single"),
                "mode": "forced_gold_binding_recipe_compact",
                "sample_index": sample_index,
                "sample_id": f"r{sample_index}",
                "bank_version": settings.bank_version,
                "model_name": llm.model_name,
                "selected_skill_ids": [spec_data["primary_skill"]],
                "code": code,
                "execution": execution_json,
                "latency_ms": latency_ms,
                "metadata": {
                    "effective_mode": "forced_gold_binding_recipe_compact",
                    "difficulty_bucket": problem.get("difficulty_bucket", ""),
                    "title": (problem.get("metadata") or {}).get("title", ""),
                    "prompt_hash": prompt_hash,
                    "prompt_path": str(prompt_path),
                    "spec_status": "valid",
                    "binding_status": "valid",
                    "contract_status": "valid",
                },
                "spec": spec_data,
            }
            rows.append(row)
            _write_jsonl(partial_path, rows)

    _write_jsonl(run_path, rows)
    partial_path.unlink(missing_ok=True)

    recipe_summary = _summarize_run_rows(rows)
    baseline_summary = _load_baseline_summary(export_dir, args.baseline_run_tag)
    comparison = {
        **baseline_summary,
        **recipe_summary,
    }
    metrics = {
        "manifest": str(export_dir / "cf_s13_strong_094095.manifest.jsonl"),
        "source_export_dir": str(export_dir),
        "s13_output": str(s13_output),
        "run": str(run_path),
        "specs": str(specs_path),
        "mode": "forced_gold_binding_recipe_compact",
        "metrics": recipe_summary,
        "comparison": comparison,
    }
    metrics_path = output_dir / "reports" / f"{run_tag}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return {
        "status": "done",
        "output_dir": str(output_dir),
        "run": str(run_path),
        "metrics": str(metrics_path),
        "specs": str(specs_path),
        "summary": recipe_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--s13-output", type=Path, default=DEFAULT_S13_OUTPUT)
    parser.add_argument("--router-root", type=Path, default=DEFAULT_ROUTER_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--baseline-run-tag", default=DEFAULT_BASELINE_RUN_TAG)
    parser.add_argument("--model-device-map", default="")
    parser.add_argument("--model-dtype", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.samples <= 0:
        raise SystemExit("--samples must be positive")
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
