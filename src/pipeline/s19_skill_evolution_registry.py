"""s19: build an evidence-gated skill evolution registry from completed runs.

This stage is intentionally offline. It reads completed pattern-codegen runs,
expected binding labels, and baseline runs, then emits:

* per-strategy problem attribution rows
* a primary evolution registry that separates skill/codegen/selector/verifier updates
* candidate promotion decisions
* selector/rejector patches
* a markdown experiment report

It does not mutate durable skills.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_ROUTER_ROOT = Path("/home/hjr/algo-skill-factory/skill_router_mvp")
DEFAULT_SUPPORT_EXP = DEFAULT_ROUTER_ROOT / "experiments" / "cf_high_quality_094095_unseen12_20260703"
DEFAULT_HELDOUT_EXP = DEFAULT_ROUTER_ROOT / "experiments" / "cf_high_quality_094095_pattern_evolve_holdout_smoke_20260703"
DEFAULT_LABELS = DEFAULT_SUPPORT_EXP / "cf_high_quality_094095.pattern_evolution_expected_bindings_v1.jsonl"
DEFAULT_OUTPUT_DIR = Path("data/output/skill_evolution/cf_094095_evidence_gated_20260703")


@dataclass(frozen=True)
class Strategy:
    name: str
    support_run: Path
    heldout_run: Path


DEFAULT_STRATEGIES = [
    Strategy(
        "pattern_v1",
        DEFAULT_SUPPORT_EXP / "runs" / "cf_high_quality_094095_unseen12_skill_pattern_evolve_v1_s3.jsonl",
        DEFAULT_HELDOUT_EXP / "runs" / "cf_high_quality_094095_pattern_evolve_holdout_smoke_skill_pattern_v1_s3.jsonl",
    ),
    Strategy(
        "retrieval_gate",
        DEFAULT_SUPPORT_EXP / "runs" / "cf_high_quality_094095_unseen12_skill_pattern_evolve_v1_retrieval_gate_s3.jsonl",
        DEFAULT_HELDOUT_EXP / "runs" / "cf_high_quality_094095_pattern_evolve_holdout_smoke_skill_pattern_v1_retrieval_gate_s3.jsonl",
    ),
    Strategy(
        "none_select",
        DEFAULT_SUPPORT_EXP / "runs" / "cf_high_quality_094095_unseen12_skill_pattern_evolve_v1_none_select_s3.jsonl",
        DEFAULT_HELDOUT_EXP / "runs" / "cf_high_quality_094095_pattern_evolve_holdout_smoke_skill_pattern_v1_none_select_s3.jsonl",
    ),
    Strategy(
        "prebinding_veto",
        DEFAULT_SUPPORT_EXP / "runs" / "cf_high_quality_094095_unseen12_skill_pattern_evolve_v1_prebinding_veto_s3.jsonl",
        DEFAULT_HELDOUT_EXP / "runs" / "cf_high_quality_094095_pattern_evolve_holdout_smoke_skill_pattern_v1_prebinding_veto_s3.jsonl",
    ),
    Strategy(
        "conservative_none",
        DEFAULT_SUPPORT_EXP / "runs" / "cf_high_quality_094095_unseen12_skill_pattern_evolve_v1_conservative_none_s3.jsonl",
        DEFAULT_HELDOUT_EXP / "runs" / "cf_high_quality_094095_pattern_evolve_holdout_smoke_skill_pattern_v1_conservative_none_s3.jsonl",
    ),
    Strategy(
        "bind_all_preveto",
        DEFAULT_SUPPORT_EXP / "runs" / "cf_high_quality_094095_unseen12_skill_pattern_evolve_v1_bind_all_preveto_s3.jsonl",
        DEFAULT_HELDOUT_EXP / "runs" / "cf_high_quality_094095_pattern_evolve_holdout_smoke_skill_pattern_v1_bind_all_preveto_s3.jsonl",
    ),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_runs(paths: list[Path]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            problem_id = str(row.get("problem_id") or "").strip()
            if not problem_id:
                raise ValueError(f"Run row in {path} is missing problem_id.")
            rows[problem_id] = row
    return rows


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        problem_id = str(row.get("problem_id") or "").strip()
        if not problem_id:
            raise ValueError(f"Label row in {path} is missing problem_id.")
        labels[problem_id] = row
    return labels


def meta(row: dict[str, Any], key: str, default: Any = None) -> Any:
    return (row.get("metadata") or {}).get(key, default)


def selected_pattern(row: dict[str, Any]) -> str:
    for pattern_id in meta(row, "selected_pattern_ids", []) or []:
        pattern_id = str(pattern_id or "").strip()
        if pattern_id:
            return pattern_id
    return ""


def candidate_patterns(row: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for group in meta(row, "pattern_candidate_ids", []) or []:
        if isinstance(group, list):
            out.extend(str(item) for item in group if str(item or "").strip())
        elif str(group or "").strip():
            out.append(str(group))
    return out


def verifier_accepted(row: dict[str, Any]) -> bool:
    return any(bool(item and item.get("accepted")) for item in meta(row, "pattern_verification", []) or [])


def ir_accepted(row: dict[str, Any]) -> bool:
    return any(bool(item and item.get("accepted")) for item in meta(row, "executable_ir_validation", []) or [])


def short_frame(row: dict[str, Any]) -> dict[str, Any]:
    frame = meta(row, "problem_frame", {}) or {}
    return {
        "objective": frame.get("objective", ""),
        "output_object": frame.get("output_object", ""),
        "input_objects": list(frame.get("input_objects") or [])[:6],
        "operations_and_relations": list(frame.get("operations_and_relations") or [])[:8],
    }


def sample_outcomes(row: dict[str, Any]) -> tuple[bool, int, Counter[str]]:
    pass_count = 0
    reasons: Counter[str] = Counter()
    for sample in row.get("samples") or []:
        attempts = sample.get("attempts") or []
        if not attempts:
            continue
        execution = attempts[-1].get("execution") or {}
        if execution.get("all_passed"):
            pass_count += 1
        for key, value in (execution.get("reason_summary") or {}).items():
            reasons[str(key)] += int(value or 0)
    return pass_count > 0, pass_count, reasons


def baseline_failed(problem_id: str, baselines: list[dict[str, dict[str, Any]]]) -> bool:
    if not baselines:
        return True
    seen = False
    for baseline in baselines:
        row = baseline.get(problem_id)
        if row is None:
            continue
        seen = True
        passed, _, _ = sample_outcomes(row)
        if passed:
            return False
    return True if seen else True


def label_says_missing(label: dict[str, Any]) -> bool:
    text = " ".join(str(label.get(key) or "").lower() for key in ("note", "problem_summary", "comment"))
    return "missing" in text or "not covered" in text or "not cover" in text


def classify(
    *,
    row: dict[str, Any],
    label: dict[str, Any],
    split: str,
    passed: bool,
    selected: str,
    expected: str,
    candidates: list[str],
    reasons: Counter[str],
) -> str:
    if split == "negative":
        if selected and verifier_accepted(row):
            return "false_positive_binding"
        if selected:
            return "selected_negative_but_not_verified"
        return "correct_no_match"
    if passed:
        return "recovered_or_solved"
    if not expected and label_says_missing(label):
        return "missing_pattern"
    if expected and not selected:
        return "pattern_rejected_or_selector_miss"
    if expected and selected != expected:
        if expected in candidates:
            return "pattern_selector_wrong"
        return "missing_pattern_family"
    if selected and not verifier_accepted(row):
        return "spec_binding_error"
    if selected and not ir_accepted(row):
        return "executable_ir_binding_error"
    if reasons.get("runtime_error", 0) > reasons.get("wrong_answer", 0):
        return "local_code_or_io_error"
    if selected:
        return "codegen_formula_error"
    return "unclassified_failure"


def update_targets(classification: str) -> dict[str, bool]:
    skill = classification in {"missing_pattern", "missing_pattern_family"}
    selector = classification in {
        "pattern_selector_wrong",
        "pattern_rejected_or_selector_miss",
        "false_positive_binding",
        "selected_negative_but_not_verified",
    }
    verifier = classification in {"selected_negative_but_not_verified", "false_positive_binding"}
    codegen = classification in {"local_code_or_io_error", "codegen_formula_error"}
    spec = classification in {"spec_binding_error", "executable_ir_binding_error", "codegen_formula_error"}
    return {
        "skill_update_allowed": skill,
        "selector_update_allowed": selector,
        "verifier_update_allowed": verifier,
        "codegen_update_allowed": codegen,
        "spec_binding_update_allowed": spec,
    }


def strategy_problem_rows(
    strategy: Strategy,
    labels: dict[str, dict[str, Any]],
    baselines: list[dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    runs = load_runs([strategy.support_run, strategy.heldout_run])
    rows: list[dict[str, Any]] = []
    for problem_id, label in sorted(labels.items()):
        row = runs.get(problem_id)
        if row is None:
            rows.append(
                {
                    "strategy": strategy.name,
                    "problem_id": problem_id,
                    "split": str(label.get("split") or "unknown"),
                    "expected_pattern_id": str(label.get("expected_pattern_id") or ""),
                    "selected_pattern_id": "",
                    "candidate_pattern_ids": [],
                    "pass_any": False,
                    "pass_count": 0,
                    "baseline_failed": baseline_failed(problem_id, baselines),
                    "exact_pattern_match": False,
                    "verifier_accepted": False,
                    "executable_ir_accepted": False,
                    "reason_summary": {},
                    "classification": "missing_run_row",
                    "problem_frame": {},
                    "label_note": label.get("note") or "",
                    **update_targets("missing_run_row"),
                }
            )
            continue
        split = str(label.get("split") or "support")
        expected = str(label.get("expected_pattern_id") or "").strip()
        selected = selected_pattern(row)
        candidates = candidate_patterns(row)
        passed, pass_count, reasons = sample_outcomes(row)
        classification = classify(
            row=row,
            label=label,
            split=split,
            passed=passed,
            selected=selected,
            expected=expected,
            candidates=candidates,
            reasons=reasons,
        )
        rows.append(
            {
                "strategy": strategy.name,
                "problem_id": problem_id,
                "split": split,
                "expected_pattern_id": expected,
                "selected_pattern_id": selected,
                "candidate_pattern_ids": candidates,
                "pass_any": passed,
                "pass_count": pass_count,
                "baseline_failed": baseline_failed(problem_id, baselines),
                "exact_pattern_match": bool(expected and selected == expected),
                "verifier_accepted": verifier_accepted(row),
                "executable_ir_accepted": ir_accepted(row),
                "reason_summary": dict(reasons),
                "classification": classification,
                "problem_frame": short_frame(row),
                "label_note": label.get("note") or "",
                **update_targets(classification),
            }
        )
    return rows


def summarize_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    splits = Counter(row["split"] for row in rows)
    support_heldout = [row for row in rows if row["split"] in {"support", "heldout"}]
    negative = [row for row in rows if row["split"] == "negative"]
    expected_rows = [row for row in support_heldout if row["expected_pattern_id"]]
    selected_rows = [row for row in rows if row["selected_pattern_id"]]
    false_positive_rows = [row for row in rows if row["classification"] == "false_positive_binding"]
    correct_no_match_rows = [row for row in rows if row["classification"] == "correct_no_match"]
    exact_rows = [row for row in expected_rows if row["exact_pattern_match"]]
    passed_rows = [row for row in support_heldout if row["pass_any"]]
    heldout_passes = [row for row in rows if row["split"] == "heldout" and row["pass_any"]]
    support_passes = [row for row in rows if row["split"] == "support" and row["pass_any"]]
    score = (
        5 * len(heldout_passes)
        + 2 * len(support_passes)
        + len(exact_rows)
        + 2 * len(correct_no_match_rows)
        - 4 * len(false_positive_rows)
        - sum(row["classification"] == "pattern_selector_wrong" for row in rows)
    )
    return {
        "strategy": rows[0]["strategy"] if rows else "",
        "problems": len(rows),
        "split_counts": dict(splits),
        "support_passes": len(support_passes),
        "heldout_passes": len(heldout_passes),
        "pass_total_support_heldout": len(passed_rows),
        "expected_pattern_rows": len(expected_rows),
        "exact_pattern_matches": len(exact_rows),
        "exact_pattern_match_rate": len(exact_rows) / len(expected_rows) if expected_rows else None,
        "selected_rows": len(selected_rows),
        "selection_rate": len(selected_rows) / len(rows) if rows else None,
        "negative_rows": len(negative),
        "false_positive_bindings": len(false_positive_rows),
        "correct_no_match": len(correct_no_match_rows),
        "classification_counts": dict(Counter(row["classification"] for row in rows)),
        "score": score,
    }


def choose_primary(summary_rows: list[dict[str, Any]]) -> str:
    if not summary_rows:
        return ""
    return max(summary_rows, key=lambda row: (row["score"], -row["false_positive_bindings"], row["exact_pattern_matches"]))[
        "strategy"
    ]


def build_registry(primary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    registry: list[dict[str, Any]] = []
    for row in primary_rows:
        registry.append(
            {
                "registry_id": f"{row['strategy']}::{row['problem_id']}",
                "problem_id": row["problem_id"],
                "split": row["split"],
                "strategy": row["strategy"],
                "expected_pattern_id": row["expected_pattern_id"],
                "selected_pattern_id": row["selected_pattern_id"],
                "candidate_pattern_ids": row["candidate_pattern_ids"],
                "pass_any": row["pass_any"],
                "baseline_failed": row["baseline_failed"],
                "failure_class": row["classification"],
                "allowed_updates": {
                    "skill": row["skill_update_allowed"],
                    "selector": row["selector_update_allowed"],
                    "verifier": row["verifier_update_allowed"],
                    "codegen": row["codegen_update_allowed"],
                    "spec_binding": row["spec_binding_update_allowed"],
                },
                "promotion_eligible": row["skill_update_allowed"]
                and row["split"] in {"support", "heldout"}
                and row["baseline_failed"],
                "label_note": row["label_note"],
                "problem_frame": row["problem_frame"],
                "reason_summary": row["reason_summary"],
            }
        )
    return registry


def build_candidate_rows(rows: list[dict[str, Any]], min_support_recoveries: int, min_heldout_passes: int) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "support_recoveries": [],
            "support_selected_failures": [],
            "heldout_passes": [],
            "heldout_selected_failures": [],
            "negative_false_positives": [],
            "selector_wrong_cases": [],
            "expected_missed_cases": [],
            "skill_gap_cases": [],
            "codegen_or_spec_cases": [],
        }
    )
    for row in rows:
        selected = row["selected_pattern_id"]
        expected = row["expected_pattern_id"]
        split = row["split"]
        classification = row["classification"]
        if selected:
            bucket = stats[selected]
            if split == "support" and row["pass_any"] and row["baseline_failed"]:
                bucket["support_recoveries"].append(row["problem_id"])
            elif split == "support" and not row["pass_any"]:
                bucket["support_selected_failures"].append(row["problem_id"])
            if split == "heldout" and row["pass_any"]:
                bucket["heldout_passes"].append(row["problem_id"])
            elif split == "heldout" and not row["pass_any"]:
                bucket["heldout_selected_failures"].append(row["problem_id"])
            if split == "negative" and classification == "false_positive_binding":
                bucket["negative_false_positives"].append(row["problem_id"])
            if classification == "pattern_selector_wrong":
                bucket["selector_wrong_cases"].append(row["problem_id"])
            if classification in {"local_code_or_io_error", "codegen_formula_error", "spec_binding_error", "executable_ir_binding_error"}:
                bucket["codegen_or_spec_cases"].append(row["problem_id"])
        if expected and selected != expected:
            stats[expected]["expected_missed_cases"].append(row["problem_id"])
        if row["skill_update_allowed"]:
            key = expected or f"new_pattern_needed::{row['problem_id']}"
            stats[key]["skill_gap_cases"].append(row["problem_id"])

    candidate_rows: list[dict[str, Any]] = []
    for pattern_id, value in sorted(stats.items()):
        support_ok = len(value["support_recoveries"]) >= min_support_recoveries
        heldout_ok = len(value["heldout_passes"]) >= min_heldout_passes
        false_positive_ok = not value["negative_false_positives"]
        selector_ok = not value["selector_wrong_cases"]
        if support_ok and heldout_ok and false_positive_ok and selector_ok:
            status = "promoted"
            next_action = "write_promoted_pattern_overlay"
        elif support_ok and false_positive_ok:
            status = "probation"
            next_action = "expand_heldout_and_fresh_agent_audit"
        elif value["skill_gap_cases"]:
            status = "candidate_needed"
            next_action = "generate_skillpattern_candidate_then_gate"
        else:
            status = "rejected"
            next_action = "selector_rejector_or_codegen_only"
        candidate_rows.append(
            {
                "pattern_id": pattern_id,
                "status": status,
                "next_action": next_action,
                "gate": {
                    "support_ok": support_ok,
                    "heldout_ok": heldout_ok,
                    "false_positive_ok": false_positive_ok,
                    "selector_ok": selector_ok,
                    "min_support_recoveries": min_support_recoveries,
                    "min_heldout_passes": min_heldout_passes,
                },
                **value,
            }
        )
    return candidate_rows


def guard_text(row: dict[str, Any]) -> str:
    frame = row.get("problem_frame") or {}
    inputs = " ".join(str(item) for item in frame.get("input_objects") or [])
    objective = str(frame.get("objective") or "").strip()
    if "string" in inputs.lower() or "character" in inputs.lower():
        return "Reject when the primary object is strings/characters but the pattern requires numeric arrays, intervals, or ranks."
    if objective:
        return f"Reject or down-rank when the objective is not compatible: {objective}"
    return f"Reject cases similar to {row['problem_id']} classified as {row['classification']}."


def build_selector_rejector_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["classification"] in {
            "false_positive_binding",
            "selected_negative_but_not_verified",
            "pattern_selector_wrong",
            "codegen_formula_error",
            "local_code_or_io_error",
            "spec_binding_error",
            "executable_ir_binding_error",
        } and row["selected_pattern_id"]:
            grouped[row["selected_pattern_id"]].append(row)
    out: list[dict[str, Any]] = []
    for pattern_id, cases in sorted(grouped.items()):
        guards: list[str] = []
        for case in cases:
            guard = guard_text(case)
            if guard not in guards:
                guards.append(guard)
        out.append(
            {
                "pattern_id": pattern_id,
                "source_cases": [case["problem_id"] for case in cases],
                "failure_classes": sorted({case["classification"] for case in cases}),
                "proposed_non_applicability_guards": guards[:6],
                "action": "train_or_add_selector_rejector_guard",
            }
        )
    return out


def write_report(
    path: Path,
    *,
    summary: dict[str, Any],
    strategy_summaries: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    registry_rows: list[dict[str, Any]],
) -> None:
    decisions = Counter(row["status"] for row in candidate_rows)
    classes = Counter(row["failure_class"] for row in registry_rows)
    allowed = Counter()
    for row in registry_rows:
        for key, value in row["allowed_updates"].items():
            if value:
                allowed[key] += 1
    lines = [
        "# Evidence-Gated Skill Evolution Registry Experiment",
        "",
        "## Verdict",
        "",
        (
            f"Primary strategy: `{summary['primary_strategy']}`. "
            f"Promoted candidates: {decisions.get('promoted', 0)}, probation: {decisions.get('probation', 0)}, "
            f"candidate_needed: {decisions.get('candidate_needed', 0)}, rejected: {decisions.get('rejected', 0)}."
        ),
        "",
        "This experiment keeps completed codegen runs fixed and only audits whether failures should update skill, selector, verifier, spec binding, or codegen. Durable skills were not mutated.",
        "",
        "## Strategy Comparison",
        "",
        "| Strategy | Support pass | Heldout pass | Exact pattern match | False positive | Correct no-match | Score |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(strategy_summaries, key=lambda item: (-item["score"], item["strategy"])):
        lines.append(
            f"| `{row['strategy']}` | {row['support_passes']} | {row['heldout_passes']} | "
            f"{row['exact_pattern_matches']}/{row['expected_pattern_rows']} | "
            f"{row['false_positive_bindings']} | {row['correct_no_match']} | {row['score']} |"
        )
    lines.extend(["", "## Primary Failure Classes", ""])
    for key, value in sorted(classes.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Allowed Update Targets", ""])
    for key, value in sorted(allowed.items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Candidate Decisions", ""])
    for row in candidate_rows:
        lines.append(
            f"- `{row['pattern_id']}`: {row['status']} -> {row['next_action']} "
            f"(support_recoveries={len(row['support_recoveries'])}, heldout_passes={len(row['heldout_passes'])}, "
            f"false_positives={len(row['negative_false_positives'])}, selector_wrong={len(row['selector_wrong_cases'])}, "
            f"skill_gaps={len(row['skill_gap_cases'])})"
        )
    lines.extend(["", "## Artifacts", ""])
    for key, value in summary["artifacts"].items():
        lines.append(f"- {key}: `{value}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_strategy(value: str) -> Strategy:
    parts = value.split("=", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("strategy must be name=support_run,heldout_run")
    name, paths = parts
    run_parts = paths.split(",", 1)
    if len(run_parts) != 2:
        raise argparse.ArgumentTypeError("strategy must be name=support_run,heldout_run")
    return Strategy(name=name, support_run=Path(run_parts[0]), heldout_run=Path(run_parts[1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--strategy", action="append", type=parse_strategy, default=[])
    parser.add_argument("--baseline-run", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--primary-strategy", default="")
    parser.add_argument("--min-support-recoveries", type=int, default=1)
    parser.add_argument("--min-heldout-passes", type=int, default=1)
    args = parser.parse_args()

    strategies = args.strategy or DEFAULT_STRATEGIES
    labels = load_labels(args.labels)
    baselines = [load_runs([path]) for path in args.baseline_run]

    all_rows: list[dict[str, Any]] = []
    strategy_summaries: list[dict[str, Any]] = []
    for strategy in strategies:
        rows = strategy_problem_rows(strategy, labels, baselines)
        all_rows.extend(rows)
        strategy_summaries.append(summarize_strategy(rows))

    primary_strategy = args.primary_strategy or choose_primary(strategy_summaries)
    primary_rows = [row for row in all_rows if row["strategy"] == primary_strategy]
    registry_rows = build_registry(primary_rows)
    candidate_rows = build_candidate_rows(
        primary_rows,
        min_support_recoveries=args.min_support_recoveries,
        min_heldout_passes=args.min_heldout_passes,
    )
    rejector_rows = build_selector_rejector_rows(primary_rows)

    output_dir = args.output_dir
    artifacts = {
        "strategy_rows": str(output_dir / "strategy_problem_rows.jsonl"),
        "strategy_summary": str(output_dir / "strategy_summary.json"),
        "skill_evolution_registry": str(output_dir / "skill_evolution_registry.jsonl"),
        "candidate_patterns": str(output_dir / "candidate_patterns.jsonl"),
        "selector_rejector_patch": str(output_dir / "selector_rejector_patch.jsonl"),
        "report": str(output_dir / "evidence_gated_skill_evolution_report.md"),
    }
    summary = {
        "labels": str(args.labels),
        "strategies": [
            {"name": item.name, "support_run": str(item.support_run), "heldout_run": str(item.heldout_run)}
            for item in strategies
        ],
        "primary_strategy": primary_strategy,
        "counts": {
            "labels": len(labels),
            "strategy_rows": len(all_rows),
            "registry_rows": len(registry_rows),
            "candidate_patterns": len(candidate_rows),
            "selector_rejector_patches": len(rejector_rows),
        },
        "strategy_summaries": strategy_summaries,
        "candidate_status_counts": dict(Counter(row["status"] for row in candidate_rows)),
        "primary_failure_class_counts": dict(Counter(row["failure_class"] for row in registry_rows)),
        "artifacts": artifacts,
    }

    write_jsonl(output_dir / "strategy_problem_rows.jsonl", all_rows)
    write_json(output_dir / "strategy_summary.json", summary)
    write_jsonl(output_dir / "skill_evolution_registry.jsonl", registry_rows)
    write_jsonl(output_dir / "candidate_patterns.jsonl", candidate_rows)
    write_jsonl(output_dir / "selector_rejector_patch.jsonl", rejector_rows)
    write_report(
        output_dir / "evidence_gated_skill_evolution_report.md",
        summary=summary,
        strategy_summaries=strategy_summaries,
        candidate_rows=candidate_rows,
        registry_rows=registry_rows,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
