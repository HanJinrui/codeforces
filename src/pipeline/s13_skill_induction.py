"""s13: induce Qwen-facing skills from refined Codeforces ready clusters.

This stage is deliberately derived-only. It reads the purified/refined cluster
artifacts, builds compact evidence packs, asks DeepSeek in two passes, and
writes skill contracts plus runtime views under a new output directory.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_path
from src.llm.client import LLMClient
from src.utils.io import read_jsonl, write_jsonl


TARGET_FILES = [
    "skill_evidence_packets.jsonl",
    "mechanism_boundary_diagnoses.jsonl",
    "skill_contracts.raw.jsonl",
    "skill_contracts.validated.jsonl",
    "generation_cards.standard.jsonl",
    "generation_cards.compact.jsonl",
    "retrieval_cards.jsonl",
    "subtype_skills.jsonl",
    "quarantined_skills.jsonl",
    "skill_build_audit.json",
    "skill_build_report.md",
    "run_manifest.json",
]

BROAD_MECHANISM_IDS = {
    "dynamic_programming",
    "generic_dp",
    "dp",
    "greedy",
    "greedy_algorithms",
    "segment_tree",
    "brute_force",
    "complete_search",
    "data_structures",
    "sorting",
    "binary_search",
    "range_queries",
}


PASS1_SYSTEM = """You are generating a narrow competitive-programming mechanism boundary diagnosis for Qwen2.5-Coder-7B.
You must not relabel the dataset. You must only distill a reusable mechanism from the supplied evidence.
If the evidence is too broad, conflicting, or only supports a broad family, return should_generate_skill=false.
The shared positive mechanism is more important than the provided cluster name.
Hard negatives define rejection boundaries. Qwen failures define traps and self-check needs.
Do not copy story nouns, sample constants, full code, or problem-specific identifiers into mechanism text.
Output strict JSON only."""


PASS1_USER_TEMPLATE = """Task:
1. Identify whether positives share one narrow mechanism.
2. Use hard negatives to define the mechanism boundary.
3. Use Qwen failures to identify runtime traps.
4. Return should_generate_skill=false if only a broad family card is supported.

Evidence pack:
<cluster_header>
{cluster_header}
</cluster_header>

<positive_mechanism_evidence>
{positive_evidence}
</positive_mechanism_evidence>

<hard_negative_boundaries>
{hard_negative_boundaries}
</hard_negative_boundaries>

<qwen_failure_evidence>
{qwen_failure_evidence}
</qwen_failure_evidence>

Return exactly this JSON object:
{{
  "cluster_id": "{cluster_id}",
  "should_generate_skill": true,
  "mechanism_id": "",
  "boundary_summary": "",
  "shared_positive_invariant": "",
  "positive_outliers": [
    {{"problem_id": "", "reason": ""}}
  ],
  "hard_negative_boundary": [
    {{"problem_id": "", "correct_skill": "", "distinguishing_test": ""}}
  ],
  "risk_flags": []
}}"""


PASS2_SYSTEM = """You are generating a narrow competitive-programming mechanism contract for Qwen2.5-Coder-7B.
You are not writing a tutorial. You are writing an executable decision and derivation contract that helps Qwen bind a new problem to code.
The skill must be narrower than the parent family. If only broad DP, greedy, segment tree, brute force, or sorting advice is possible, set should_generate_skill=false in pass 1; in this pass, keep the boundary narrow.
Hard negatives must become rejection rules and confusion-set distinguishing tests.
Qwen failures must become wrong-template traps, edge-case checks, and self-checks.
Every runtime instruction must help bind input objects, state objects, transition/update, answer extraction, or complexity.
Do not copy problem statements, story nouns, sample constants, full accepted code, or failed code.
Output strict JSON only."""


PASS2_USER_TEMPLATE = """Task:
Produce a Qwen-executable skill contract from the evidence and boundary diagnosis.
Every field must be supported by repeated positive patterns, hard-negative boundaries, or Qwen failure evidence.

Evidence pack:
<cluster_header>
{cluster_header}
</cluster_header>

<positive_mechanism_evidence>
{positive_evidence}
</positive_mechanism_evidence>

<hard_negative_boundaries>
{hard_negative_boundaries}
</hard_negative_boundaries>

<qwen_failure_evidence>
{qwen_failure_evidence}
</qwen_failure_evidence>

Boundary diagnosis:
{diagnosis}

Return exactly this JSON object:
{{
  "schema_version": "cf_skill_contract_v1",
  "skill_id": "{skill_id}",
  "cluster_id": "{cluster_id}",
  "should_generate_skill": true,
  "mechanism_id": "{mechanism_id}",
  "parent_family": "{parent_family}",
  "target_subtype": "{target_subtype}",
  "decision_contract": {{
    "observable_signals": [],
    "constraint_gate": [],
    "required_preconditions": [],
    "rejection_rules": []
  }},
  "derivation_contract": {{
    "core_invariant": "",
    "state_definition": "",
    "base_cases": [],
    "transition_rules": [],
    "iteration_order": [],
    "answer_extraction": []
  }},
  "implementation_contract": {{
    "template_kind": "derivation_protocol",
    "specialization_slots": [],
    "time_complexity": "",
    "space_complexity": "",
    "python_impl_hints": []
  }},
  "verification_contract": {{
    "edge_cases": [],
    "wrong_template_traps": [],
    "self_checks": [],
    "minimal_counterexamples": []
  }},
  "confusion_set": [
    {{
      "negative_problem_id": "",
      "other_skill": "",
      "why_confusing": "",
      "distinguishing_test": "",
      "minimal_counterexample": ""
    }}
  ],
  "qwen_runtime_card": {{
    "card_type": "cf_qwen_skill_runtime_card_v1",
    "recognition_gate": {{
      "use_when": [],
      "reject_when": [],
      "constraint_gate": []
    }},
    "problem_binding": [],
    "implementation_recipe": [],
    "core_transition": "",
    "complexity_guardrails": [],
    "io_and_indexing_notes": [],
    "edge_case_checks": [],
    "wrong_template_traps": [],
    "self_check_micro_cases": []
  }}
}}"""


def _jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _combined_hash(hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for key in sorted(hashes):
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(hashes[key].encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _norm_id(text: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    out = re.sub(r"_+", "_", out)
    return out or "unknown"


def _cluster_no(cluster_id: str) -> str:
    tail = str(cluster_id or "").rsplit("|", 1)[-1]
    return re.sub(r"[^0-9a-zA-Z]+", "", tail) or "000"


def _skill_id(cluster: dict[str, Any], mechanism_id: str | None = None) -> str:
    family = _norm_id(cluster.get("parent_family", "cf"))
    target = _norm_id(mechanism_id or cluster.get("target_subtype") or cluster.get("target_subtype_canonical"))
    return f"single.cf_{family}_{target}_c{_cluster_no(cluster.get('cluster_id', ''))}.v2"


def _list_text(value: Any, limit: int | None = None) -> list[str]:
    if value is None:
        out: list[str] = []
    elif isinstance(value, list):
        out = [str(x).strip() for x in value if str(x).strip()]
    else:
        out = [str(value).strip()] if str(value).strip() else []
    return out if limit is None else out[:limit]


def _one_line(text: Any, limit: int = 240) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s if len(s) <= limit else s[: limit - 3].rstrip() + "..."


def _extract_section(statement: str, start: str, stops: tuple[str, ...], limit: int) -> str:
    low = statement.lower()
    idx = low.find(start.lower())
    if idx < 0:
        return ""
    begin = idx + len(start)
    end = len(statement)
    for stop in stops:
        j = low.find(stop.lower(), begin)
        if j >= 0:
            end = min(end, j)
    return _one_line(statement[begin:end], limit)


def _problem_summary(problem: dict[str, Any]) -> dict[str, Any]:
    statement = str(problem.get("statement") or "")
    description = _extract_section(statement, "Description:", ("Input:", "Output:", "Note:"), 520)
    if not description:
        description = _one_line(statement, 520)
    input_part = _extract_section(statement, "Input:", ("Output:", "Note:"), 360)
    output_part = _extract_section(statement, "Output:", ("Note:",), 260)
    constraints = _one_line(" ".join(re.findall(r"\b\d+\s*(?:<=|≤|<|>=|≥)\s*[^,.);]+", statement)[:6]), 360)
    return {
        "title": _one_line(problem.get("title") or "", 120),
        "goal": description,
        "input_objects": input_part,
        "constraints": constraints,
        "output": output_part,
        "rating": problem.get("rating"),
        "tags": _list_text(problem.get("tags"), 8),
    }


def _failed_code_summary(code: str) -> str:
    lines = [line.strip() for line in str(code or "").splitlines() if line.strip()]
    selected = lines[:10]
    summary = " | ".join(selected)
    return _one_line(summary, 700)


def _positive_evidence(example: dict[str, Any]) -> dict[str, Any]:
    sig = example.get("solution_signature") or {}
    return {
        "problem_id": str(example.get("problem_id") or ""),
        "problem_summary": _problem_summary(example.get("problem") or {}),
        "why_positive": _one_line(example.get("why_positive") or "", 360),
        "core_state_or_invariant": _one_line(
            sig.get("core_state_or_invariant") or example.get("why_positive") or "",
            360,
        ),
        "time_complexity": _one_line(sig.get("time_complexity") or "", 80),
        "space_complexity": _one_line(sig.get("space_complexity") or "", 80),
        "data_structures": _list_text(sig.get("data_structures"), 6),
        "code_evidence": _list_text(sig.get("code_evidence") or example.get("core_skill_evidence"), 3),
    }


def _hard_negative_evidence(example: dict[str, Any], target_subtype: str) -> dict[str, Any]:
    sig = example.get("solution_signature") or {}
    correct = str(example.get("correct_skill") or sig.get("subtype") or "unknown")
    return {
        "problem_id": str(example.get("problem_id") or ""),
        "correct_skill": correct,
        "why_negative": _one_line(example.get("why_negative") or "", 320),
        "confusable_signals": _list_text(example.get("confusable_signals"), 5),
        "surface_similarity": _one_line(
            f"similarity={example.get('similarity_to_cluster')}; type={example.get('negative_type')}; "
            f"can look like {target_subtype}",
            240,
        ),
        "true_distinction": _one_line(
            sig.get("core_state_or_invariant")
            or f"actual accepted mechanism is {correct}, not {target_subtype}",
            420,
        ),
    }


def _qwen_failure_evidence(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "problem_id": str(example.get("problem_id") or ""),
        "failure_type": str(example.get("failure_type") or "unknown"),
        "root_cause": _one_line(example.get("root_cause") or "", 320),
        "observed_error": _one_line(example.get("observed_error") or "", 180),
        "failed_code_summary": _failed_code_summary(str(example.get("failed_code") or "")),
    }


def _build_evidence_pack(cluster: dict[str, Any]) -> dict[str, Any]:
    q = cluster.get("cluster_quality") or {}
    header = {
        "cluster_id": cluster.get("cluster_id"),
        "parent_family": cluster.get("parent_family"),
        "target_subtype": cluster.get("target_subtype"),
        "target_subtype_canonical": cluster.get("target_subtype_canonical"),
        "positive_purity": q.get("positive_purity"),
        "solution_signature_agreement": q.get("solution_signature_agreement"),
        "verification_level": cluster.get("verification_level"),
        "validation_status": cluster.get("validation_status"),
        "quality_flags": cluster.get("quality_flags") or [],
    }
    target = str(cluster.get("target_subtype") or cluster.get("target_subtype_canonical") or "")
    return {
        "cluster_id": cluster.get("cluster_id"),
        "proposed_skill_id": _skill_id(cluster),
        "cluster_header": header,
        "positive_mechanism_evidence": [
            _positive_evidence(p) for p in cluster.get("positive_examples", [])[:5]
        ],
        "hard_negative_boundaries": [
            _hard_negative_evidence(n, target) for n in cluster.get("hard_negatives", [])[:5]
        ],
        "qwen_failure_evidence": [
            _qwen_failure_evidence(f)
            for f in cluster.get("small_model_failures", [])
            if f.get("source") == "qwen_real"
        ][:3],
        "source_artifact_refs": cluster.get("source_artifact_refs") or {},
        "input_sha256": cluster.get("input_sha256"),
    }


def _pack_for_prompt(pack: dict[str, Any], key: str) -> str:
    return json.dumps(pack[key], ensure_ascii=False, indent=2)


def _pass1_messages(pack: dict[str, Any]) -> list[dict[str, str]]:
    user = PASS1_USER_TEMPLATE.format(
        cluster_id=pack["cluster_id"],
        cluster_header=_pack_for_prompt(pack, "cluster_header"),
        positive_evidence=_pack_for_prompt(pack, "positive_mechanism_evidence"),
        hard_negative_boundaries=_pack_for_prompt(pack, "hard_negative_boundaries"),
        qwen_failure_evidence=_pack_for_prompt(pack, "qwen_failure_evidence"),
    )
    return [{"role": "system", "content": PASS1_SYSTEM}, {"role": "user", "content": user}]


def _pass2_messages(pack: dict[str, Any], diagnosis: dict[str, Any]) -> list[dict[str, str]]:
    header = pack["cluster_header"]
    mechanism = _norm_id(diagnosis.get("mechanism_id") or header.get("target_subtype") or "")
    user = PASS2_USER_TEMPLATE.format(
        cluster_id=pack["cluster_id"],
        skill_id=_skill_id({"cluster_id": pack["cluster_id"], **header}, mechanism),
        mechanism_id=mechanism,
        parent_family=header.get("parent_family") or "",
        target_subtype=header.get("target_subtype") or "",
        cluster_header=_pack_for_prompt(pack, "cluster_header"),
        positive_evidence=_pack_for_prompt(pack, "positive_mechanism_evidence"),
        hard_negative_boundaries=_pack_for_prompt(pack, "hard_negative_boundaries"),
        qwen_failure_evidence=_pack_for_prompt(pack, "qwen_failure_evidence"),
        diagnosis=json.dumps(diagnosis, ensure_ascii=False, indent=2),
    )
    return [{"role": "system", "content": PASS2_SYSTEM}, {"role": "user", "content": user}]


def _mock_diagnosis(pack: dict[str, Any]) -> dict[str, Any]:
    header = pack["cluster_header"]
    mechanism = _norm_id(header.get("target_subtype") or header.get("target_subtype_canonical") or "")
    positives = pack.get("positive_mechanism_evidence") or []
    negatives = pack.get("hard_negative_boundaries") or []
    shared = positives[0].get("core_state_or_invariant") if positives else mechanism
    return {
        "cluster_id": pack["cluster_id"],
        "should_generate_skill": True,
        "mechanism_id": mechanism,
        "boundary_summary": f"Use only for the narrow {mechanism} mechanism supported by the positive invariants.",
        "shared_positive_invariant": shared,
        "positive_outliers": [],
        "hard_negative_boundary": [
            {
                "problem_id": n.get("problem_id", ""),
                "correct_skill": n.get("correct_skill", ""),
                "distinguishing_test": n.get("true_distinction", ""),
            }
            for n in negatives[:3]
        ],
        "risk_flags": ["mock_diagnosis"],
    }


def _mock_contract(pack: dict[str, Any], diagnosis: dict[str, Any]) -> dict[str, Any]:
    header = pack["cluster_header"]
    mechanism = _norm_id(diagnosis.get("mechanism_id") or header.get("target_subtype") or "")
    skill_id = _skill_id({"cluster_id": pack["cluster_id"], **header}, mechanism)
    positives = pack.get("positive_mechanism_evidence") or []
    negatives = pack.get("hard_negative_boundaries") or []
    failures = pack.get("qwen_failure_evidence") or []
    invariant = str(diagnosis.get("shared_positive_invariant") or (positives[0].get("core_state_or_invariant") if positives else mechanism))
    observable = [
        _one_line(p.get("why_positive") or p.get("core_state_or_invariant") or "", 150)
        for p in positives[:4]
    ]
    observable = [x for x in observable if x][:4] or [mechanism.replace("_", " ")]
    rejection = [
        f"Reject when the accepted mechanism is {n.get('correct_skill')} rather than {mechanism}."
        for n in negatives[:3]
    ]
    traps = [
        _one_line(f"{f.get('failure_type')}: {f.get('root_cause')}", 180)
        for f in failures[:3]
    ] or ["Do not use this card until the mechanism-specific invariant is bound."]
    return {
        "schema_version": "cf_skill_contract_v1",
        "skill_id": skill_id,
        "cluster_id": pack["cluster_id"],
        "should_generate_skill": True,
        "mechanism_id": mechanism,
        "parent_family": header.get("parent_family"),
        "target_subtype": header.get("target_subtype"),
        "decision_contract": {
            "observable_signals": observable[:5],
            "constraint_gate": ["Input limits must fit the stated transition and complexity."],
            "required_preconditions": ["The shared positive invariant can be stated before coding."],
            "rejection_rules": rejection[:5] or ["Reject if the mechanism-specific invariant is absent."],
        },
        "derivation_contract": {
            "core_invariant": invariant,
            "state_definition": "Bind the statement objects to the mechanism-specific state before coding.",
            "base_cases": ["Handle the smallest valid input and empty/unreachable states."],
            "transition_rules": ["Apply the mechanism-specific update while preserving the invariant."],
            "iteration_order": ["Process inputs in an order that makes every transition dependency available."],
            "answer_extraction": ["Return the state or aggregate explicitly requested by the output."],
        },
        "implementation_contract": {
            "template_kind": "derivation_protocol",
            "specialization_slots": ["input_objects", "state_objects", "transition", "answer_object"],
            "time_complexity": positives[0].get("time_complexity") if positives else "evidence-dependent",
            "space_complexity": positives[0].get("space_complexity") if positives else "evidence-dependent",
            "python_impl_hints": ["Prefer clear state names over copying evidence code."],
        },
        "verification_contract": {
            "edge_cases": ["Smallest input", "largest constraints", "no valid answer if applicable"],
            "wrong_template_traps": traps,
            "self_checks": ["Did the code bind every input object to a state or decision?", "Does the transition preserve the invariant?"],
            "minimal_counterexamples": [n.get("true_distinction", "") for n in negatives[:2] if n.get("true_distinction")],
        },
        "confusion_set": [
            {
                "negative_problem_id": n.get("problem_id", ""),
                "other_skill": n.get("correct_skill", ""),
                "why_confusing": n.get("surface_similarity", ""),
                "distinguishing_test": n.get("true_distinction", ""),
                "minimal_counterexample": f"A case requiring {n.get('correct_skill')} but not {mechanism}.",
            }
            for n in negatives[:3]
        ],
        "qwen_runtime_card": {
            "card_type": "cf_qwen_skill_runtime_card_v1",
            "recognition_gate": {
                "use_when": observable[:4],
                "reject_when": rejection[:4] or ["Reject if invariant cannot be bound."],
                "constraint_gate": ["Complexity must fit the largest constraints."],
            },
            "problem_binding": ["Map statement inputs to state objects.", "Name the answer object before coding."],
            "implementation_recipe": ["Initialize base state.", "Apply transition/update.", "Extract answer."],
            "core_transition": "Apply the mechanism-specific update while preserving the invariant.",
            "complexity_guardrails": [positives[0].get("time_complexity") if positives else "evidence-dependent"],
            "io_and_indexing_notes": ["Use one indexing convention consistently."],
            "edge_case_checks": ["smallest input", "boundary constraints"],
            "wrong_template_traps": traps,
            "self_check_micro_cases": ["Run one tiny hand-checkable case mentally before finalizing."],
        },
    }


def _normalize_diagnosis(raw: dict[str, Any], pack: dict[str, Any]) -> dict[str, Any]:
    fallback = _mock_diagnosis(pack)
    out = copy.deepcopy(fallback)
    if isinstance(raw, dict):
        out.update({k: raw.get(k, out[k]) for k in out})
    out["cluster_id"] = pack["cluster_id"]
    out["should_generate_skill"] = bool(out.get("should_generate_skill"))
    out["mechanism_id"] = _norm_id(out.get("mechanism_id") or fallback["mechanism_id"])
    out["positive_outliers"] = list(out.get("positive_outliers") or [])
    out["hard_negative_boundary"] = list(out.get("hard_negative_boundary") or [])
    out["risk_flags"] = _list_text(out.get("risk_flags"))
    return out


def _normalize_contract(raw: dict[str, Any], pack: dict[str, Any], diagnosis: dict[str, Any]) -> dict[str, Any]:
    fallback = _mock_contract(pack, diagnosis)
    out = copy.deepcopy(fallback)
    if isinstance(raw, dict):
        for key in out:
            if key in raw:
                out[key] = raw[key]
    header = pack["cluster_header"]
    mechanism = _norm_id(out.get("mechanism_id") or diagnosis.get("mechanism_id") or header.get("target_subtype") or "")
    out["schema_version"] = "cf_skill_contract_v1"
    out["cluster_id"] = pack["cluster_id"]
    out["mechanism_id"] = mechanism
    out["skill_id"] = _skill_id({"cluster_id": pack["cluster_id"], **header}, mechanism)
    out["parent_family"] = header.get("parent_family")
    out["target_subtype"] = header.get("target_subtype")
    out["should_generate_skill"] = bool(diagnosis.get("should_generate_skill") and out.get("should_generate_skill", True))
    out["provenance"] = {
        "source_cluster_id": pack["cluster_id"],
        "input_sha256": pack.get("input_sha256"),
        "source_artifact_refs": pack.get("source_artifact_refs") or {},
        "boundary_diagnosis": diagnosis,
    }
    return out


def _estimate_tokens(payload: Any) -> int:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return max(1, (len(text) + 3) // 4)


def _as_strings(value: Any) -> list[str]:
    return _list_text(value)


def _section(contract: dict[str, Any], name: str) -> dict[str, Any]:
    value = contract.get(name)
    return value if isinstance(value, dict) else {}


def _runtime_card(contract: dict[str, Any]) -> dict[str, Any]:
    card = contract.get("qwen_runtime_card")
    if not isinstance(card, dict):
        card = {}
    decision = _section(contract, "decision_contract")
    derivation = _section(contract, "derivation_contract")
    implementation = _section(contract, "implementation_contract")
    verification = _section(contract, "verification_contract")
    gate = card.get("recognition_gate") if isinstance(card.get("recognition_gate"), dict) else {}
    return {
        "card_type": "cf_qwen_skill_runtime_card_v1",
        "writer_profile": "cf_ready_two_pass_deepseek",
        "recognition_gate": {
            "use_when": _as_strings(gate.get("use_when") or decision.get("observable_signals"))[:8],
            "reject_when": _as_strings(gate.get("reject_when") or decision.get("rejection_rules"))[:8],
            "constraint_gate": _as_strings(gate.get("constraint_gate") or decision.get("constraint_gate"))[:5],
        },
        "problem_binding": _as_strings(card.get("problem_binding") or implementation.get("specialization_slots"))[:8],
        "implementation_recipe": _as_strings(card.get("implementation_recipe") or derivation.get("transition_rules"))[:8],
        "core_transition": _one_line(card.get("core_transition") or " ".join(_as_strings(derivation.get("transition_rules"))[:2]), 420),
        "state_update_invariants": _as_strings(card.get("state_update_invariants") or [derivation.get("core_invariant"), derivation.get("state_definition")])[:5],
        "complexity_guardrails": _as_strings(card.get("complexity_guardrails") or [implementation.get("time_complexity"), implementation.get("space_complexity")])[:5],
        "io_and_indexing_notes": _as_strings(card.get("io_and_indexing_notes") or ["Read from stdin and write only the requested answer.", "Keep indexing consistent."])[:5],
        "edge_case_checks": _as_strings(card.get("edge_case_checks") or verification.get("edge_cases"))[:6],
        "wrong_template_traps": _as_strings(card.get("wrong_template_traps") or verification.get("wrong_template_traps"))[:6],
        "self_check_micro_cases": _as_strings(card.get("self_check_micro_cases") or verification.get("self_checks"))[:6],
    }


def _clip_text(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _one_line(value, limit)
    if isinstance(value, list):
        return [_clip_text(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: _clip_text(v, limit) for k, v in value.items()}
    return value


def _compact_card(card: dict[str, Any], target_tokens: int = 900) -> dict[str, Any]:
    out = _clip_text(copy.deepcopy(card), 220)
    if _estimate_tokens(out) <= target_tokens:
        return out
    minimums = {
        "problem_binding": 2,
        "implementation_recipe": 3,
        "state_update_invariants": 2,
        "complexity_guardrails": 2,
        "io_and_indexing_notes": 1,
        "edge_case_checks": 3,
        "wrong_template_traps": 3,
        "self_check_micro_cases": 3,
    }
    order = [
        "edge_case_checks",
        "self_check_micro_cases",
        "wrong_template_traps",
        "problem_binding",
        "state_update_invariants",
        "implementation_recipe",
    ]
    while _estimate_tokens(out) > target_tokens:
        changed = False
        for key in order:
            value = out.get(key)
            if isinstance(value, list) and len(value) > minimums[key]:
                value.pop()
                changed = True
                break
        if not changed:
            gate = out.get("recognition_gate") or {}
            for key, minimum in (("use_when", 3), ("reject_when", 2), ("constraint_gate", 1)):
                value = gate.get(key)
                if isinstance(value, list) and len(value) > minimum:
                    value.pop()
                    changed = True
                    break
        if not changed:
            current = _estimate_tokens(out)
            for limit in (170, 130, 100, 80):
                out = _clip_text(out, limit)
                if _estimate_tokens(out) < current:
                    changed = True
                    break
        if not changed:
            break
    return out


def _contains_broad_only(contract: dict[str, Any]) -> bool:
    mechanism = _norm_id(contract.get("mechanism_id") or "")
    if mechanism not in BROAD_MECHANISM_IDS:
        return False
    decision = _section(contract, "decision_contract")
    signals = " ".join(_as_strings(decision.get("observable_signals"))).lower()
    specific_terms = re.findall(r"\b(state|transition|predicate|lazy|persistent|reroot|mask|modulo|prefix|suffix|interval|harmonic|partition|geometric|union|find|fenwick|basis)\b", signals)
    return len(specific_terms) < 2


def _validate_contract(contract: dict[str, Any], pack: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if contract.get("schema_version") != "cf_skill_contract_v1":
        errors.append("schema_version must be cf_skill_contract_v1")
    if not contract.get("should_generate_skill"):
        errors.append("boundary diagnosis rejected skill generation")

    decision = _section(contract, "decision_contract")
    derivation = _section(contract, "derivation_contract")
    implementation = _section(contract, "implementation_contract")
    verification = _section(contract, "verification_contract")
    card = _runtime_card(contract)

    if len(_as_strings(decision.get("observable_signals"))) < 3:
        errors.append("decision_contract.observable_signals < 3")
    if len(_as_strings(decision.get("rejection_rules"))) < 2:
        errors.append("decision_contract.rejection_rules < 2")
    if not _as_strings(decision.get("constraint_gate")):
        errors.append("decision_contract.constraint_gate is empty")
    if not str(derivation.get("core_invariant") or "").strip():
        errors.append("derivation_contract.core_invariant is empty")
    if not str(derivation.get("state_definition") or "").strip():
        errors.append("derivation_contract.state_definition is empty")
    if not _as_strings(derivation.get("transition_rules")):
        errors.append("derivation_contract.transition_rules is empty")
    if not _as_strings(derivation.get("answer_extraction")):
        errors.append("derivation_contract.answer_extraction is empty")
    if not str(implementation.get("time_complexity") or "").strip():
        errors.append("implementation_contract.time_complexity is empty")
    if not _as_strings(verification.get("wrong_template_traps")):
        errors.append("verification_contract.wrong_template_traps is empty")
    if _contains_broad_only(contract):
        errors.append("mechanism appears broad-only")

    hard_negative_ids = {
        str(n.get("problem_id") or "")
        for n in pack.get("hard_negative_boundaries", [])
        if str(n.get("problem_id") or "")
    }
    confusion = contract.get("confusion_set")
    if not isinstance(confusion, list) or not confusion:
        errors.append("confusion_set is empty")
    else:
        linked = False
        for item in confusion:
            if not isinstance(item, dict):
                continue
            if str(item.get("negative_problem_id") or "") in hard_negative_ids:
                linked = True
            for key in ("other_skill", "why_confusing", "distinguishing_test"):
                if not str(item.get(key) or "").strip():
                    warnings.append(f"confusion_set item missing {key}")
        if not linked:
            errors.append("confusion_set has no hard-negative problem link")

    if len(card["wrong_template_traps"]) < 1:
        errors.append("runtime card has no wrong_template_traps")
    if len(card["problem_binding"]) < 1:
        errors.append("runtime card has no problem_binding")

    status = "candidate" if not errors else "quarantined"
    return status, errors, warnings


def _retrieval_card(contract: dict[str, Any], status: str) -> dict[str, Any]:
    decision = _section(contract, "decision_contract")
    return {
        "schema_version": "cf_skill_retrieval_card_v1",
        "skill_id": contract.get("skill_id"),
        "cluster_id": contract.get("cluster_id"),
        "mechanism_id": contract.get("mechanism_id"),
        "parent_family": contract.get("parent_family"),
        "target_subtype": contract.get("target_subtype"),
        "observable_signals": _as_strings(decision.get("observable_signals")),
        "constraint_gate": _as_strings(decision.get("constraint_gate")),
        "required_preconditions": _as_strings(decision.get("required_preconditions")),
        "rejection_rules": _as_strings(decision.get("rejection_rules")),
        "confusion_set": contract.get("confusion_set") or [],
        "quality_status": status,
    }


def _subtype_skill(contract: dict[str, Any], card: dict[str, Any], status: str, token_count: int) -> dict[str, Any]:
    decision = _section(contract, "decision_contract")
    verification = _section(contract, "verification_contract")
    return {
        "schema_version": "cf_qwen_skill_v1",
        "skill_id": contract.get("skill_id"),
        "skill_level": "cluster",
        "skill_name": str(contract.get("mechanism_id") or "").replace("_", " ").title(),
        "description": _section(contract, "derivation_contract").get("core_invariant") or "",
        "family": contract.get("parent_family"),
        "families": [contract.get("parent_family")] if contract.get("parent_family") else [],
        "subtype": contract.get("mechanism_id"),
        "cluster_id": contract.get("cluster_id"),
        "target_subtype": contract.get("target_subtype"),
        "trigger_signals": _as_strings(decision.get("observable_signals")),
        "non_triggers": _as_strings(decision.get("rejection_rules")),
        "failure_modes": _as_strings(verification.get("wrong_template_traps")),
        "retrieval_text": " ".join(
            _as_strings(decision.get("observable_signals"))
            + _as_strings(decision.get("required_preconditions"))
            + _as_strings(decision.get("rejection_rules"))
        ),
        "generation_card": card,
        "generation_source": "deepseek_two_pass",
        "quality_status": status,
        "critic_status": "passed" if status == "candidate" else "quarantined",
        "estimated_tokens": token_count,
        "source_problem_ids": (contract.get("provenance") or {}).get("source_positive_problem_ids") or [],
    }


def _paths(output_dir: Path) -> dict[str, Path]:
    return {name: output_dir / name for name in TARGET_FILES}


def _assert_no_overwrite(paths: dict[str, Path]) -> None:
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise SystemExit("refusing to overwrite existing output files:\n" + "\n".join(existing[:20]))


def _load_ready_joined(ready_path: Path, joined_path: Path, limit: int | None) -> list[dict[str, Any]]:
    ready = read_jsonl(ready_path)
    joined = read_jsonl(joined_path)
    ready_ids = {
        row["cluster_id"]
        for row in ready
        if row.get("ready_for_skill_induction") and row.get("validation_status") == "verified"
    }
    by_id = {row["cluster_id"]: row for row in joined}
    missing = sorted(ready_ids - set(by_id))
    if missing:
        raise SystemExit(f"joined input missing ready clusters: {missing[:10]}")
    rows = [by_id[cid] for cid in sorted(ready_ids)]
    for row in rows:
        if not row.get("ready_for_skill_induction"):
            raise SystemExit(f"joined row not marked ready: {row.get('cluster_id')}")
    return rows[:limit] if limit else rows


def _input_manifest(ready_path: Path, joined_path: Path) -> dict[str, Any]:
    hashes = {
        "ready": _sha256(ready_path),
        "joined": _sha256(joined_path),
    }
    return {
        "inputs": {"ready": str(ready_path), "joined": str(joined_path)},
        "input_hashes": hashes,
        "input_sha256": _combined_hash(hashes),
    }


def _report(audit: dict[str, Any]) -> str:
    status = audit.get("status_counts") or {}
    token = audit.get("token_summary") or {}
    return "\n".join(
        [
            "# CF Ready Skill Build v1",
            "",
            "## Summary",
            "",
            f"- Evidence packs: {audit.get('evidence_packs', 0)}",
            f"- Diagnoses: {audit.get('diagnoses', 0)}",
            f"- Raw contracts: {audit.get('raw_contracts', 0)}",
            f"- Candidate skills: {status.get('candidate', 0)}",
            f"- Quarantined skills: {status.get('quarantined', 0)}",
            "",
            "## Token Budget",
            "",
            f"- Standard max tokens: {token.get('standard_max', 0)}",
            f"- Compact max tokens: {token.get('compact_max', 0)}",
            f"- Compact over 900: {token.get('compact_over_900', 0)}",
            "",
            "## Gate Errors",
            "",
            json.dumps(audit.get("error_counts") or {}, ensure_ascii=False, sort_keys=True),
        ]
    ) + "\n"


def run(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    output_dir = resolve_path(args.output_dir)
    paths = _paths(output_dir)
    ready_path = resolve_path(args.ready_path)
    joined_path = resolve_path(args.joined_path)

    if args.check_only:
        return check_outputs(output_dir)

    rows = _load_ready_joined(ready_path, joined_path, args.limit)
    packs = [_build_evidence_pack(row) for row in rows]
    if args.dry_run:
        return {"dry_run": True, "evidence_packs": len(packs), "clusters": [p["cluster_id"] for p in packs]}

    _assert_no_overwrite(paths)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = LLMClient(cfg, "s13_skill_induction")
    if args.require_real_llm and client.mode != "real":
        raise SystemExit("DEEPSEEK_API_KEY/DEEPSEEK_API_KEYS is required with --require-real-llm")

    write_jsonl(packs, paths["skill_evidence_packets.jsonl"])

    pass1_requests = [
        {
            "cache_key": f"s13-pass1:{pack.get('input_sha256')}:{pack['cluster_id']}",
            "messages": _pass1_messages(pack),
            "mock_fn": lambda _messages, p=pack: _mock_diagnosis(p),
        }
        for pack in packs
    ]
    raw_diagnoses = client.chat_json_many(pass1_requests)
    diagnoses = [_normalize_diagnosis(raw, pack) for raw, pack in zip(raw_diagnoses, packs)]
    write_jsonl(diagnoses, paths["mechanism_boundary_diagnoses.jsonl"])

    pass2_inputs = [(pack, diag) for pack, diag in zip(packs, diagnoses) if diag.get("should_generate_skill")]
    pass2_requests = [
        {
            "cache_key": f"s13-pass2:{pack.get('input_sha256')}:{pack['cluster_id']}:{diag.get('mechanism_id')}",
            "messages": _pass2_messages(pack, diag),
            "mock_fn": lambda _messages, p=pack, d=diag: _mock_contract(p, d),
        }
        for pack, diag in pass2_inputs
    ]
    raw_contract_payloads = client.chat_json_many(pass2_requests) if pass2_requests else []
    raw_contracts: list[dict[str, Any]] = []
    raw_iter = iter(raw_contract_payloads)
    input_lookup = {pack["cluster_id"]: pack for pack in packs}
    diagnosis_lookup = {diag["cluster_id"]: diag for diag in diagnoses}
    for pack, diag in zip(packs, diagnoses):
        if not diag.get("should_generate_skill"):
            raw_contracts.append(_normalize_contract(_mock_contract(pack, diag), pack, diag))
            continue
        raw_contracts.append(_normalize_contract(next(raw_iter), pack, diag))
    write_jsonl(raw_contracts, paths["skill_contracts.raw.jsonl"])

    validated = []
    standard_cards = []
    compact_cards = []
    retrieval_cards = []
    subtype_skills = []
    quarantined = []
    error_counter: Counter[str] = Counter()
    status_counter: Counter[str] = Counter()
    standard_tokens: list[int] = []
    compact_tokens: list[int] = []

    for contract in raw_contracts:
        pack = input_lookup[contract["cluster_id"]]
        status, errors, warnings = _validate_contract(contract, pack)
        status_counter[status] += 1
        error_counter.update(errors)
        contract.setdefault("quality", {})
        contract["quality"].update(
            {
                "status": status,
                "static_validation": "pass" if status == "candidate" else "fail",
                "errors": errors,
                "warnings": warnings,
                "generation_source": "deepseek" if client.mode == "real" else "mock",
            }
        )
        contract.setdefault("provenance", {})
        contract["provenance"]["source_positive_problem_ids"] = [
            p.get("problem_id") for p in pack.get("positive_mechanism_evidence", [])
        ]
        contract["provenance"]["boundary_diagnosis"] = diagnosis_lookup.get(contract["cluster_id"])
        card = _runtime_card(contract)
        compact = _compact_card(card, args.compact_token_target)
        stoks = _estimate_tokens(card)
        ctoks = _estimate_tokens(compact)
        standard_tokens.append(stoks)
        compact_tokens.append(ctoks)
        validated.append(contract)
        standard_cards.append(
            {
                "skill_id": contract["skill_id"],
                "cluster_id": contract["cluster_id"],
                "quality_status": status,
                "estimated_tokens": stoks,
                "generation_card": card,
            }
        )
        compact_cards.append(
            {
                "skill_id": contract["skill_id"],
                "cluster_id": contract["cluster_id"],
                "quality_status": status,
                "estimated_tokens": ctoks,
                "generation_card": compact,
            }
        )
        retrieval_cards.append(_retrieval_card(contract, status))
        subtype_skills.append(_subtype_skill(contract, compact, status, ctoks))
        if status != "candidate":
            quarantined.append(
                {
                    "skill_id": contract["skill_id"],
                    "cluster_id": contract["cluster_id"],
                    "errors": errors,
                    "warnings": warnings,
                }
            )

    write_jsonl(validated, paths["skill_contracts.validated.jsonl"])
    write_jsonl(standard_cards, paths["generation_cards.standard.jsonl"])
    write_jsonl(compact_cards, paths["generation_cards.compact.jsonl"])
    write_jsonl(retrieval_cards, paths["retrieval_cards.jsonl"])
    write_jsonl(subtype_skills, paths["subtype_skills.jsonl"])
    write_jsonl(quarantined, paths["quarantined_skills.jsonl"])

    token_summary = {
        "standard_max": max(standard_tokens or [0]),
        "standard_mean": round(sum(standard_tokens) / len(standard_tokens), 2) if standard_tokens else 0,
        "compact_max": max(compact_tokens or [0]),
        "compact_mean": round(sum(compact_tokens) / len(compact_tokens), 2) if compact_tokens else 0,
        "compact_over_900": sum(1 for x in compact_tokens if x > 900),
    }
    manifest = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "command": "python -m src.pipeline.s13_skill_induction",
        "policy": "cf_ready_two_pass_deepseek_no_overwrite",
        "output_dir": str(output_dir),
        "llm_mode": client.mode,
        "counts": {
            "evidence_packs": len(packs),
            "diagnoses": len(diagnoses),
            "raw_contracts": len(raw_contracts),
            "validated_contracts": len(validated),
            "candidate": status_counter.get("candidate", 0),
            "quarantined": status_counter.get("quarantined", 0),
        },
        **_input_manifest(ready_path, joined_path),
    }
    audit = {
        "created_at": manifest["created_at"],
        "evidence_packs": len(packs),
        "diagnoses": len(diagnoses),
        "raw_contracts": len(raw_contracts),
        "status_counts": dict(status_counter),
        "error_counts": dict(error_counter),
        "token_summary": token_summary,
        "llm_mode": client.mode,
        "input_sha256": manifest["input_sha256"],
    }
    _write_json(paths["run_manifest.json"], manifest)
    _write_json(paths["skill_build_audit.json"], audit)
    paths["skill_build_report.md"].write_text(_report(audit), encoding="utf-8")
    return audit


def check_outputs(output_dir: Path) -> dict[str, Any]:
    paths = _paths(output_dir)
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise SystemExit("missing output files: " + ", ".join(missing))
    packs = read_jsonl(paths["skill_evidence_packets.jsonl"])
    diagnoses = read_jsonl(paths["mechanism_boundary_diagnoses.jsonl"])
    contracts = read_jsonl(paths["skill_contracts.validated.jsonl"])
    compact = read_jsonl(paths["generation_cards.compact.jsonl"])
    if not (len(packs) == len(diagnoses) == len(contracts) == len(compact)):
        raise SystemExit("row count mismatch among packs/diagnoses/contracts/compact cards")
    errors: list[str] = []
    by_pack = {p["cluster_id"]: p for p in packs}
    by_diagnosis = {d["cluster_id"]: d for d in diagnoses}
    for contract in contracts:
        pack = by_pack.get(contract.get("cluster_id"))
        if not pack:
            errors.append(f"{contract.get('skill_id')}: missing evidence pack")
            continue
        diagnosis = by_diagnosis.get(contract.get("cluster_id")) or {}
        status, gate_errors, _warnings = _validate_contract(contract, pack)
        recorded = (contract.get("quality") or {}).get("status")
        if status != recorded:
            errors.append(f"{contract.get('skill_id')}: recorded status {recorded} != recomputed {status}")
        if not diagnosis.get("should_generate_skill", True) and recorded == "candidate":
            errors.append(f"{contract.get('skill_id')}: candidate despite pass1 should_generate_skill=false")
        if recorded == "candidate" and gate_errors:
            errors.append(f"{contract.get('skill_id')}: candidate has gate errors")
    if errors:
        raise SystemExit("skill build check failed:\n" + "\n".join(errors[:50]))
    return {
        "evidence_packs": len(packs),
        "contracts": len(contracts),
        "candidates": sum(1 for c in contracts if (c.get("quality") or {}).get("status") == "candidate"),
        "quarantined": sum(1 for c in contracts if (c.get("quality") or {}).get("status") == "quarantined"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="s13: two-pass DeepSeek skill induction from refined ready clusters."
    )
    parser.add_argument(
        "--output-dir",
        default="data/output/skill_build_v1_cf_ready",
        help="Derived output directory. Existing target files are never overwritten.",
    )
    parser.add_argument(
        "--ready-path",
        default="data/output/refined_v1_pure/candidate_clusters_v1.ready.jsonl",
    )
    parser.add_argument(
        "--joined-path",
        default="data/output/refined_v1_pure/candidate_clusters_v1.joined.jsonl",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cluster limit for smoke runs.")
    parser.add_argument("--dry-run", action="store_true", help="Build evidence packs in memory only.")
    parser.add_argument("--check-only", action="store_true", help="Validate an existing output directory.")
    parser.add_argument(
        "--require-real-llm",
        action="store_true",
        help="Fail if DeepSeek credentials are absent instead of using deterministic mock.",
    )
    parser.add_argument(
        "--compact-token-target",
        type=int,
        default=900,
        help="Target token estimate for compact generation cards. Recorded, not treated as a design law.",
    )
    args = parser.parse_args()
    result = run(args)
    print("[s13] " + json.dumps(_jsonable(result), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
