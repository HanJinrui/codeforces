"""Export curated high-quality cf_skill_contract skills into a router eval package.

Reads ``two_high_quality_skills.json`` (or any cf_skill_contract_v1 list), converts
each contract to ``single_skill_v2`` with an embedded compact codegen recipe, and
builds a forced-gold Qwen eval manifest.

Default validation uses in-cluster positive examples (same subtype as the skill),
not unrelated held-out neighbors.  This matches how the skills were selected and
avoids the distribution mismatch that broke the self-evolve probation experiment.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .s14_export_strong_qwen_eval import (
    DEFAULT_CLUSTERS,
    _load_tests,
    _problem_key,
    _qwen_recipe_from_contract,
    _rating_bucket,
    _read_jsonl,
    _to_single_skill_v2,
    _write_jsonl,
)

DEFAULT_SKILLS_JSON = Path("data/output/two_high_quality_skills.json")
DEFAULT_ROUTER_ROOT = Path("/home/hjr/algo-skill-factory/skill_router_mvp")

# In-subtype eval set documented in two_high_quality_skills.md
DEFAULT_IN_SUBTYPE_EVAL = [
    {"source_problem_id": "1538/C", "cluster_id": "Sorting|sorting_binary_search|095"},
    {"source_problem_id": "1166/C", "cluster_id": "Sorting|sorting_binary_search|095"},
    {"source_problem_id": "1324/D", "cluster_id": "Sorting|sorting_binary_search|095"},
    {"source_problem_id": "1444/B", "cluster_id": "Sorting|sorting_combinatorial_formula|094"},
    {"source_problem_id": "1462/E2", "cluster_id": "Sorting|sorting_combinatorial_formula|094"},
    {"source_problem_id": "1876/B", "cluster_id": "Sorting|sorting_combinatorial_formula|094"},
]


def _load_skill_contracts(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, list):
        raise SystemExit(f"expected a JSON array in {path}")
    contracts: list[dict[str, Any]] = []
    for row in payload:
        if str(row.get("schema_version") or "") != "cf_skill_contract_v1":
            raise SystemExit(f"unsupported schema in {path}: {row.get('schema_version')}")
        if not row.get("should_generate_skill", True):
            continue
        contracts.append(row)
    if not contracts:
        raise SystemExit(f"no exportable skill contracts in {path}")
    return contracts


def _embed_recipes(
    skill_v2_rows: list[dict[str, Any]],
    contracts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    recipe_by_skill = {
        str(row["skill_id"]): row["qwen_codegen_recipe_compact"]
        for row in (_qwen_recipe_from_contract(c) for c in contracts)
    }
    embedded: list[dict[str, Any]] = []
    for row in skill_v2_rows:
        copied = dict(row)
        skill_id = str(copied.get("skill_id") or "")
        if skill_id in recipe_by_skill:
            copied["qwen_codegen_recipe_compact"] = recipe_by_skill[skill_id]
        embedded.append(copied)
    return embedded


def _load_best_solution(accepted: pd.DataFrame, problem_id: str) -> str:
    rows = accepted[accepted["problem_id"] == problem_id].sort_values(
        "accept_repr_score", ascending=False
    )
    if rows.empty:
        return ""
    return str(rows.iloc[0].get("source") or "")


def _normalize_tags(raw_tags: Any) -> list[str]:
    if raw_tags is None:
        return []
    if isinstance(raw_tags, list):
        return [str(tag) for tag in raw_tags if str(tag or "").strip()]
    try:
        if pd.isna(raw_tags):
            return []
    except (TypeError, ValueError):
        pass
    try:
        return [str(tag) for tag in list(raw_tags) if str(tag or "").strip()]
    except TypeError:
        text = str(raw_tags).strip()
        return [text] if text else []


def _build_eval_rows_from_selection(
    selected: list[dict[str, Any]],
    contracts_by_cluster: dict[str, dict[str, Any]],
    problems: pd.DataFrame,
    accepted: pd.DataFrame,
    tests_dir: Path,
    tests_per_problem: int,
    *,
    split_name: str,
    label_source: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for item in selected:
        source_problem_id = str(item["source_problem_id"])
        cluster_id = str(item["cluster_id"])
        contract = contracts_by_cluster.get(cluster_id)
        if contract is None:
            dropped.append({**item, "reason": "unsupported_cluster"})
            continue
        if source_problem_id not in problems.index:
            dropped.append({**item, "reason": "missing_problem"})
            continue
        inputs, outputs = _load_tests(tests_dir, source_problem_id, tests_per_problem)
        if not inputs or not outputs:
            dropped.append({**item, "reason": "no_generated_tests"})
            continue
        problem = problems.loc[source_problem_id]
        skill_id = str(contract.get("skill_id") or "")
        eval_problem_id = _problem_key(source_problem_id)
        rating = problem.get("rating")
        tags = _normalize_tags(problem.get("tags"))
        reason = str(item.get("selection_reason") or f"in-subtype eval for {cluster_id}")
        manifest.append(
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
                "original_skill_types": [str(contract.get("target_subtype") or "")],
                "original_tags": [str(tag) for tag in tags],
                "candidate_families": [str(contract.get("parent_family") or "").lower()],
                "scope": "single",
                "primary_family": str(contract.get("parent_family") or "").lower(),
                "is_multi_skill_candidate": False,
                "input_output": {"inputs": inputs, "outputs": outputs},
                "metadata": {
                    "cluster_id": cluster_id,
                    "skill_id": skill_id,
                    "title": str(problem.get("title") or source_problem_id),
                    "selection_reason": reason,
                    "in_subtype_eval": True,
                    "test_count": len(inputs),
                },
            }
        )
        annotations.append(
            {
                "problem_id": eval_problem_id,
                "source_problem_id": source_problem_id,
                "scope": "single",
                "difficulty_bucket": _rating_bucket(rating),
                "problem_summary": str(problem.get("title") or source_problem_id),
                "candidate_skill_ids": [skill_id],
                "gold_skill_ids": [skill_id],
                "out_of_bank": False,
                "annotation_reason": reason,
                "review_status": "reviewed",
                "label_source": label_source,
                "cluster_id": cluster_id,
            }
        )
    return manifest, annotations, dropped


def _build_config(
    base_config: Path,
    output_dir: Path,
    manifest: Path,
    skill_v2: Path,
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
    cfg["paths"]["single_skill_bank_v2"] = str(skill_v2)
    cfg["paths"]["single_eval_manifest"] = str(manifest)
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
    clusters = set(args.cluster_id or DEFAULT_CLUSTERS)
    output_dir = args.output_dir
    if output_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = args.router_root / "experiments" / f"cf_high_quality_094095_{stamp}"
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output dir: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runs").mkdir(exist_ok=True)
    (output_dir / "reports").mkdir(exist_ok=True)
    (output_dir / "diagnostics").mkdir(exist_ok=True)

    contracts = _load_skill_contracts(args.skills_json)
    selected_contracts = [row for row in contracts if row.get("cluster_id") in clusters]
    found = {row.get("cluster_id") for row in selected_contracts}
    missing = sorted(clusters - found)
    if missing:
        raise SystemExit(f"missing contracts for clusters: {missing}")

    contracts_by_cluster = {str(row["cluster_id"]): row for row in selected_contracts}
    skill_v2_rows = _embed_recipes(
        [_to_single_skill_v2(row) for row in selected_contracts],
        selected_contracts,
    )

    if args.use_all_cluster_positives and args.joined.exists():
        joined_rows = [
            row for row in _read_jsonl(args.joined) if row.get("cluster_id") in contracts_by_cluster
        ]
        selected = []
        for cluster in joined_rows:
            cluster_id = str(cluster.get("cluster_id") or "")
            for example in cluster.get("positive_examples") or []:
                selected.append(
                    {
                        "source_problem_id": str(example.get("problem_id") or ""),
                        "cluster_id": cluster_id,
                        "selection_reason": f"cluster positive example for {cluster_id}",
                    }
                )
        split_name = "cluster_positive_examples"
        label_source = "cf_high_quality_cluster_positives"
    else:
        selected = list(DEFAULT_IN_SUBTYPE_EVAL)
        if args.eval_problems_jsonl is not None:
            selected = _read_jsonl(args.eval_problems_jsonl)
        split_name = "in_subtype_positive_eval"
        label_source = "cf_high_quality_in_subtype_eval"

    problems = pd.read_parquet(args.problems).set_index("problem_id")
    accepted = pd.read_parquet(args.accepted)
    manifest_rows, annotation_rows, dropped_rows = _build_eval_rows_from_selection(
        selected,
        contracts_by_cluster,
        problems,
        accepted,
        args.generated_tests_dir,
        args.tests_per_problem,
        split_name=split_name,
        label_source=label_source,
    )
    if not manifest_rows:
        raise SystemExit("no eval rows could be built; check generated tests and problem ids")

    prefix = "cf_high_quality_094095"
    skill_v2_path = output_dir / f"{prefix}.single_skill_v2.jsonl"
    manifest_path = output_dir / f"{prefix}.manifest.jsonl"
    annotation_path = output_dir / f"{prefix}.annotations.jsonl"
    dropped_path = output_dir / f"{prefix}.dropped.jsonl"
    config_path = output_dir / "config.yaml"
    report_path = output_dir / "export_report.json"

    _write_jsonl(skill_v2_path, skill_v2_rows)
    _write_jsonl(manifest_path, manifest_rows)
    _write_jsonl(annotation_path, annotation_rows)
    _write_jsonl(dropped_path, dropped_rows)

    config = _build_config(
        args.base_config,
        output_dir,
        manifest_path,
        skill_v2_path,
        name="cf_high_quality_094095_forced_qwen",
        tests_per_problem=args.tests_per_problem,
    )
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, allow_unicode=True, sort_keys=False)

    run_cmd = (
        "CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python scripts/run_eval.py "
        f"--config {config_path} --manifest {manifest_path} --annotations {annotation_path} "
        "--scope single --modes forced_gold_qwen_self_spec_baseline_v9 --samples 1 "
        "--codegen-prompt-variant binding_recipe_compact_plus_skill_recipe "
        "--model-device-map auto --run-tag cf_high_quality_094095_baseline_s1"
    )
    report = {
        "output_dir": str(output_dir),
        "skills_json": str(args.skills_json.resolve()),
        "validation_policy": split_name,
        "skill_v2_count": len(skill_v2_rows),
        "manifest_count": len(manifest_rows),
        "annotation_count": len(annotation_rows),
        "dropped_count": len(dropped_rows),
        "tests_per_problem": args.tests_per_problem,
        "skill_ids": [str(row.get("skill_id") or "") for row in skill_v2_rows],
        "eval_problem_ids": [row["source_problem_id"] for row in manifest_rows],
        "paths": {
            "config": str(config_path),
            "single_skill_v2": str(skill_v2_path),
            "manifest": str(manifest_path),
            "annotations": str(annotation_path),
            "dropped": str(dropped_path),
        },
        "run_command": run_cmd,
        "notes": [
            "Skills are exported without qwen_spec_exemplars; spec generation uses the skill contract + compact recipe only.",
            "Use in_subtype_positive_eval problems to measure whether the skill helps on same-mechanism Codeforces tasks.",
            "Router prompt changes (none_of_the_above, abstract transitions, objective-kind audit) apply automatically.",
        ],
    }
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-json", type=Path, default=DEFAULT_SKILLS_JSON)
    parser.add_argument("--joined", type=Path, default=Path("data/output/refined_v1_pure/candidate_clusters_v1.joined.jsonl"))
    parser.add_argument("--use-all-cluster-positives", action="store_true")
    parser.add_argument("--eval-problems-jsonl", type=Path, default=None)
    parser.add_argument("--generated-tests-dir", type=Path, default=Path("data/generated_tests/generated_tests"))
    parser.add_argument("--problems", type=Path, default=Path("data/interim/problems_clean.parquet"))
    parser.add_argument("--accepted", type=Path, default=Path("data/interim/accepted_repr.parquet"))
    parser.add_argument("--router-root", type=Path, default=DEFAULT_ROUTER_ROOT)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_ROUTER_ROOT / "config.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tests-per-problem", type=int, default=6)
    parser.add_argument("--cluster-id", action="append", default=[])
    result = run(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
