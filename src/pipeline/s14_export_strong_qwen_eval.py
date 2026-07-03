"""Export strong s13 skills into a small forced-gold Qwen eval package."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


DEFAULT_CLUSTERS = (
    "Sorting|sorting_combinatorial_formula|094",
    "Sorting|sorting_binary_search|095",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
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


def _clean_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item or "").strip()]


def _to_single_skill_v2(contract: dict[str, Any]) -> dict[str, Any]:
    decision = contract.get("decision_contract") or {}
    derivation = contract.get("derivation_contract") or {}
    implementation = contract.get("implementation_contract") or {}
    verification = contract.get("verification_contract") or {}
    quality = contract.get("quality") or {}
    mechanism = str(contract.get("mechanism_id") or "")
    target_subtype = str(contract.get("target_subtype") or "")
    parent_family = str(contract.get("parent_family") or "")
    cluster_id = str(contract.get("cluster_id") or "")
    generation_card = contract.get("qwen_runtime_card") or {}
    algorithm_steps = (
        _clean_list(derivation.get("base_cases"))
        + _clean_list(derivation.get("transition_rules"))
        + _clean_list(derivation.get("iteration_order"))
        + _clean_list(derivation.get("answer_extraction"))
    )
    return {
        "schema_version": "single_skill_v2",
        "skill_id": str(contract.get("skill_id") or f"single.cf_{mechanism}.v2"),
        "identity": {
            "mechanism_id": mechanism,
            "algorithm_family": parent_family,
            "target_subtype": target_subtype,
            "source_cluster_id": cluster_id,
        },
        "decision_contract": {
            "observable_signals": _clean_list(decision.get("observable_signals")),
            "constraint_gate": _clean_list(decision.get("constraint_gate")),
            "required_preconditions": _clean_list(decision.get("required_preconditions")),
            "rejection_rules": _clean_list(decision.get("rejection_rules")),
        },
        "derivation_contract": {
            "core_invariant": str(derivation.get("core_invariant") or ""),
            "state_definition": str(derivation.get("state_definition") or ""),
            "base_cases": _clean_list(derivation.get("base_cases")),
            "transition_rules": _clean_list(derivation.get("transition_rules")),
            "iteration_order": _clean_list(derivation.get("iteration_order")),
            "answer_extraction": _clean_list(derivation.get("answer_extraction")),
            "proof_obligations": _clean_list(generation_card.get("self_check_micro_cases")),
        },
        "implementation_contract": {
            "template_kind": str(implementation.get("template_kind") or "derivation_protocol"),
            "specialization_slots": _clean_list(implementation.get("specialization_slots")),
            "time_complexity": str(implementation.get("time_complexity") or ""),
            "space_complexity": str(implementation.get("space_complexity") or ""),
            "python_impl_hints": _clean_list(implementation.get("python_impl_hints")),
        },
        "verification_contract": {
            "edge_cases": _clean_list(verification.get("edge_cases")),
            "wrong_template_traps": _clean_list(verification.get("wrong_template_traps")),
            "self_checks": _clean_list(verification.get("self_checks")),
            "minimal_counterexamples": _clean_list(verification.get("minimal_counterexamples")),
        },
        "quality": {
            "status": "stable",
            "source_status": str(quality.get("status") or ""),
            "source_static_validation": str(quality.get("static_validation") or ""),
        },
        "legacy_parent_skill_id": f"single.{target_subtype}.v1" if target_subtype else "",
        "confusion_set": contract.get("confusion_set") or [],
        "qwen_runtime_card": generation_card,
        "algorithm_steps": algorithm_steps,
        "source_cf_skill_contract": contract,
    }


def _qwen_recipe_from_contract(contract: dict[str, Any]) -> dict[str, Any]:
    decision = contract.get("decision_contract") or {}
    derivation = contract.get("derivation_contract") or {}
    implementation = contract.get("implementation_contract") or {}
    verification = contract.get("verification_contract") or {}
    card = contract.get("qwen_runtime_card") or {}
    gate = card.get("recognition_gate") if isinstance(card.get("recognition_gate"), dict) else {}
    return {
        "skill_id": str(contract.get("skill_id") or ""),
        "qwen_codegen_recipe_compact": {
            "version": "cf_s13_strong_v1",
            "activation_signals": _clean_list(gate.get("use_when") or decision.get("observable_signals")),
            "binding_slots": {
                "input_objects": _clean_list(card.get("problem_binding") or implementation.get("specialization_slots")),
                "state_objects": _clean_list(card.get("state_update_invariants") or [derivation.get("state_definition")]),
                "decision_object": str(derivation.get("core_invariant") or ""),
                "answer_object": " ".join(_clean_list(derivation.get("answer_extraction"))),
            },
            "implementation_recipe_template": _clean_list(card.get("implementation_recipe") or derivation.get("transition_rules")),
            "core_transition_template": str(card.get("core_transition") or " ".join(_clean_list(derivation.get("transition_rules"))[:2])),
            "state_update_invariants": _clean_list(card.get("state_update_invariants") or [derivation.get("core_invariant")]),
            "python_impl_hints": _clean_list(implementation.get("python_impl_hints")),
            "edge_case_checks": _clean_list(card.get("edge_case_checks") or verification.get("edge_cases")),
            "wrong_template_traps": _clean_list(card.get("wrong_template_traps") or verification.get("wrong_template_traps")),
            "self_check_micro_cases": _clean_list(card.get("self_check_micro_cases") or verification.get("self_checks")),
        },
    }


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


def _build_eval_rows(
    joined_rows: list[dict[str, Any]],
    contracts_by_cluster: dict[str, dict[str, Any]],
    tests_dir: Path,
    tests_per_problem: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for cluster in joined_rows:
        cluster_id = str(cluster.get("cluster_id") or "")
        contract = contracts_by_cluster[cluster_id]
        skill_id = str(contract.get("skill_id") or "")
        for example in cluster.get("positive_examples") or []:
            problem_id = str(example.get("problem_id") or "")
            problem = example.get("problem") or {}
            inputs, outputs = _load_tests(tests_dir, problem_id, tests_per_problem)
            if not inputs or not outputs:
                dropped.append({"problem_id": problem_id, "cluster_id": cluster_id, "reason": "no_generated_tests"})
                continue
            title = str(problem.get("title") or problem_id)
            rating = problem.get("rating")
            bucket = _rating_bucket(rating)
            eval_problem_id = _problem_key(problem_id)
            statement = str(problem.get("statement") or "")
            manifest.append(
                {
                    "problem_id": eval_problem_id,
                    "source_problem_id": problem_id,
                    "source_dataset": "CodeForces",
                    "split": "generated_tests",
                    "source": "open-r1/codeforces",
                    "difficulty": rating,
                    "difficulty_bucket": bucket,
                    "problem_statement": statement,
                    "reference_solutions": [str((example.get("accepted_solution") or {}).get("source") or "")],
                    "original_skill_types": [str(cluster.get("target_subtype") or "")],
                    "original_tags": _clean_list(problem.get("tags")),
                    "candidate_families": [str(cluster.get("parent_family") or "").lower()],
                    "scope": "single",
                    "primary_family": str(cluster.get("parent_family") or "").lower(),
                    "is_multi_skill_candidate": False,
                    "input_output": {"inputs": inputs, "outputs": outputs},
                    "metadata": {
                        "cluster_id": cluster_id,
                        "skill_id": skill_id,
                        "title": title,
                        "why_positive": str(example.get("why_positive") or ""),
                        "test_count": len(inputs),
                    },
                }
            )
            annotations.append(
                {
                    "problem_id": eval_problem_id,
                    "scope": "single",
                    "difficulty_bucket": bucket,
                    "problem_summary": title,
                    "candidate_skill_ids": [skill_id],
                    "gold_skill_ids": [skill_id],
                    "out_of_bank": False,
                    "annotation_reason": f"s13 strong candidate oracle label from {cluster_id}: {example.get('why_positive') or ''}",
                    "review_status": "reviewed",
                    "label_source": "cf_s13_strong_094095",
                    "source_problem_id": problem_id,
                    "cluster_id": cluster_id,
                }
            )
    return manifest, annotations, dropped


def _build_config(base_config: Path, output_dir: Path, manifest: Path, skill_v2: Path) -> dict[str, Any]:
    with base_config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg.setdefault("experiment", {})
    cfg["experiment"]["name"] = "cf_s13_strong_094095_forced_qwen"
    cfg["experiment"]["bank_version"] = "bank67_plus_cf_s13_strong_094095"
    cfg["experiment"]["use_single_skill_v2"] = True
    cfg.setdefault("paths", {})
    cfg["paths"]["single_skill_bank_v2"] = str(skill_v2)
    cfg["paths"]["single_eval_manifest"] = str(manifest)
    cfg["paths"]["output_dir"] = str(output_dir)
    cfg["paths"]["runs_dir"] = str(output_dir / "runs")
    cfg["paths"]["reports_dir"] = str(output_dir / "reports")
    cfg["paths"]["diagnostics_dir"] = str(output_dir / "diagnostics")
    cfg["paths"]["skill_recipe_overlay"] = ""
    cfg.setdefault("evaluation", {})
    cfg["evaluation"]["samples_per_problem"] = 1
    cfg["evaluation"]["max_tests_per_problem"] = 6
    return cfg


def run(args: argparse.Namespace) -> dict[str, Any]:
    clusters = set(args.cluster_id or DEFAULT_CLUSTERS)
    output_dir = args.output_dir
    if output_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = args.router_root / "experiments" / f"cf_s13_strong_094095_{stamp}"
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output dir: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    contracts = _read_jsonl(args.s13_output / "skill_contracts.validated.jsonl")
    selected_contracts = [
        row
        for row in contracts
        if row.get("cluster_id") in clusters and (row.get("quality") or {}).get("status") == "candidate"
    ]
    found = {row.get("cluster_id") for row in selected_contracts}
    missing = sorted(clusters - found)
    if missing:
        raise SystemExit(f"missing candidate contracts for clusters: {missing}")
    contracts_by_cluster = {str(row["cluster_id"]): row for row in selected_contracts}

    joined_rows = [
        row
        for row in _read_jsonl(args.joined)
        if row.get("cluster_id") in contracts_by_cluster
    ]
    if len(joined_rows) != len(contracts_by_cluster):
        raise SystemExit("joined rows do not cover selected contracts")

    skill_v2_rows = [_to_single_skill_v2(row) for row in selected_contracts]
    recipe_rows = [_qwen_recipe_from_contract(row) for row in selected_contracts]
    manifest_rows, annotation_rows, dropped_rows = _build_eval_rows(
        joined_rows,
        contracts_by_cluster,
        args.generated_tests_dir,
        args.tests_per_problem,
    )
    if not manifest_rows:
        raise SystemExit("no eval rows could be built from generated tests")

    skill_v2_path = output_dir / "cf_s13_strong_094095.single_skill_v2.jsonl"
    recipe_path = output_dir / "cf_s13_strong_094095.recipe_overlay.jsonl"
    manifest_path = output_dir / "cf_s13_strong_094095.manifest.jsonl"
    annotation_path = output_dir / "cf_s13_strong_094095.annotations.jsonl"
    dropped_path = output_dir / "cf_s13_strong_094095.dropped.jsonl"
    config_path = output_dir / "config.yaml"
    report_path = output_dir / "export_report.json"

    _write_jsonl(skill_v2_path, skill_v2_rows)
    _write_jsonl(recipe_path, recipe_rows)
    _write_jsonl(manifest_path, manifest_rows)
    _write_jsonl(annotation_path, annotation_rows)
    _write_jsonl(dropped_path, dropped_rows)
    config = _build_config(args.base_config, output_dir, manifest_path, skill_v2_path)
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, allow_unicode=True, sort_keys=False)

    report = {
        "output_dir": str(output_dir),
        "s13_output": str(args.s13_output),
        "clusters": sorted(clusters),
        "skill_v2_count": len(skill_v2_rows),
        "recipe_overlay_count": len(recipe_rows),
        "manifest_count": len(manifest_rows),
        "annotation_count": len(annotation_rows),
        "dropped_count": len(dropped_rows),
        "tests_per_problem": args.tests_per_problem,
        "paths": {
            "config": str(config_path),
            "single_skill_v2": str(skill_v2_path),
            "recipe_overlay": str(recipe_path),
            "manifest": str(manifest_path),
            "annotations": str(annotation_path),
            "dropped": str(dropped_path),
        },
        "run_command": (
            "CUDA_VISIBLE_DEVICES=3 python scripts/run_eval.py "
            f"--config {config_path} "
            "--manifest "
            f"{manifest_path} "
            "--annotations "
            f"{annotation_path} "
            "--scope single --modes direct_qwen,forced_gold_legacy_hint --samples 1 "
            "--model-device-map auto --run-tag cf_s13_strong_094095_direct_vs_forced_legacy_s1"
        ),
    }
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s13-output", type=Path, default=Path("data/output/skill_build_v1_cf_ready_20260630_111624"))
    parser.add_argument("--joined", type=Path, default=Path("data/output/refined_v1_pure/candidate_clusters_v1.joined.jsonl"))
    parser.add_argument("--generated-tests-dir", type=Path, default=Path("data/generated_tests/generated_tests"))
    parser.add_argument("--router-root", type=Path, default=Path("/home/hjr/algo-skill-factory/skill_router_mvp"))
    parser.add_argument("--base-config", type=Path, default=Path("/home/hjr/algo-skill-factory/skill_router_mvp/config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tests-per-problem", type=int, default=6)
    parser.add_argument("--cluster-id", action="append", default=[])
    result = run(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
