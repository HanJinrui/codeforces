"""s12: refine existing candidate clusters without new LLM labeling.

This stage is intentionally read-only with respect to existing artifacts. It
reuses the current signatures, embeddings, Qwen failures, and validation
status to produce a derived high-precision dataset under a new output
directory.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.schema import canonicalize_family, canonicalize_subtype
from src.utils.io import as_list, interim, output, read_jsonl, read_parquet, write_jsonl


TARGET_FILES = [
    "candidate_clusters_v1.high_precision.jsonl",
    "candidate_clusters_v1.ready.jsonl",
    "candidate_clusters_v1.joined.jsonl",
    "manual_audit_list.high_precision.jsonl",
    "refinement_audit.json",
    "refinement_report.md",
    "run_manifest.json",
]

BOUNDARY_RE = re.compile(
    r"edge case|boundary|corner|10\^9|1e9|2\^|overflow|empty|n\s*=\s*1",
    re.I,
)


def _jloads(value: Any, default: Any | None = None) -> Any:
    if default is None:
        default = []
    if value is None:
        return copy.deepcopy(default)
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except Exception:
        return copy.deepcopy(default)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except Exception:
        return default


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _combined_hash(hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(hashes):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(hashes[name].encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(obj), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _jsonable(obj: Any) -> Any:
    """Convert pandas/numpy values to plain JSON-serializable Python values."""
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


def _read_optional_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return read_jsonl(path)


def _cluster_score(cluster: dict[str, Any]) -> float:
    q = cluster.get("cluster_quality") or {}
    status_bonus = 0.05 if cluster.get("validation_status") == "verified" else 0.0
    gen_bonus = 0.02 if cluster.get("generated_tests_checked") else 0.0
    n_real = sum(
        1 for f in cluster.get("small_model_failures", [])
        if f.get("source") == "qwen_real"
    )
    return (
        _safe_float(q.get("positive_purity"))
        + _safe_float(q.get("solution_signature_agreement"))
        + status_bonus
        + gen_bonus
        + min(n_real, 3) * 0.005
    )


def _problem_id(example: dict[str, Any]) -> str:
    return str(example.get("problem_id", ""))


def _solution_id(example: dict[str, Any]) -> str:
    return str(example.get("solution_id", ""))


def _tags(row: pd.Series | dict[str, Any]) -> list[str]:
    return [str(x) for x in as_list(row.get("tags"))]


def _statement(row: pd.Series | dict[str, Any]) -> str:
    return str(row.get("statement") or "")


def _is_boundary(problem_row: pd.Series | dict[str, Any] | None) -> bool:
    if problem_row is None:
        return False
    return bool(BOUNDARY_RE.search(_statement(problem_row)))


def _rating(problem_row: pd.Series | dict[str, Any] | None) -> float | None:
    if problem_row is None:
        return None
    value = problem_row.get("rating")
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def _make_positive(
    sid: str,
    sigs: pd.DataFrame,
    problems: pd.DataFrame,
    is_medoid: bool = False,
) -> dict[str, Any]:
    srow = sigs.loc[sid]
    pid = str(srow["problem_id"])
    prow = problems.loc[pid] if pid in problems.index else None
    evidence = _jloads(srow.get("code_evidence"), [])
    return {
        "problem_id": pid,
        "solution_id": sid,
        "role": "positive",
        "subtype": str(srow.get("subtype") or "unknown"),
        "language": str(srow.get("language") or ""),
        "is_medoid": bool(is_medoid),
        "is_boundary": _is_boundary(prow),
        "why_positive": str(
            srow.get("core_state_or_invariant")
            or f"accepted solution mechanism matches {srow.get('subtype')}"
        ),
        "core_skill_evidence": evidence,
    }


def _make_negative(
    candidate: dict[str, Any],
    negative_type: str,
    target_subtype: str,
    sim: float,
    sigs: pd.DataFrame,
) -> dict[str, Any]:
    sid = candidate["solution_id"]
    srow = sigs.loc[sid]
    correct_skill = str(srow.get("subtype") or candidate.get("subtype") or "unknown")
    confusable = _jloads(srow.get("closest_confusable_subtypes"), [])
    return {
        "problem_id": candidate["problem_id"],
        "solution_id": sid,
        "role": "hard_negative",
        "negative_type": negative_type,
        "correct_skill": correct_skill,
        "why_negative": (
            f"与本簇 {target_subtype} 表面/相邻相似，但真实机制是 {correct_skill}。"
        ),
        "confusable_signals": confusable or [target_subtype],
        "similarity_to_cluster": round(float(sim), 4),
    }


def _make_failure_from_qwen(pid: str, row: pd.Series, subtype: str) -> dict[str, Any]:
    ftype = str(row.get("failure_type") or "wrong_algorithm")
    root_cause = {
        "wrong_algorithm": f"选错算法或状态设计错误，未识别本簇 {subtype} 机制。",
        "wrong_complexity": f"复杂度不达标（超时），需要更优的 {subtype} 实现。",
        "boundary_condition": "边界/特例处理错误（空输入、极值、溢出等）。",
    }.get(ftype, "未归类失败。")
    return {
        "problem_id": pid,
        "role": "small_model_failure",
        "source": "qwen_real",
        "model": str(row.get("model") or ""),
        "failure_type": ftype,
        "model_attempt_summary": (
            f"{row.get('passed', 0)}/{row.get('total', 0)} 测试通过，判定失败。"
        ),
        "observed_error": str(row.get("observed_error") or ""),
        "root_cause": root_cause,
        "correct_skill": subtype,
        "failed_code": str(row.get("code") or "")[:4000],
    }


def _make_failure_from_existing(failure: dict[str, Any], subtype: str) -> dict[str, Any]:
    out = copy.deepcopy(failure)
    out["role"] = "small_model_failure"
    out["source"] = out.get("source") or "qwen_real"
    out["correct_skill"] = subtype
    if "failed_code" in out:
        out["failed_code"] = str(out.get("failed_code") or "")[:4000]
    return out


def _normalize_sids(cluster: dict[str, Any]) -> list[str]:
    return [_solution_id(p) for p in cluster.get("positive_examples", []) if p.get("solution_id")]


def _mean_vector(sids: list[str], row_of: dict[str, int], emb: np.ndarray) -> np.ndarray:
    rows = [row_of[s] for s in sids if s in row_of]
    if not rows:
        vec = np.zeros(emb.shape[1], dtype=np.float32)
        vec[0] = 1.0
        return vec
    vec = emb[rows].mean(axis=0)
    norm = np.linalg.norm(vec)
    return vec / max(norm, 1e-12)


def _recompute_medoid(cluster: dict[str, Any], row_of: dict[str, int], emb: np.ndarray) -> None:
    positives = cluster.get("positive_examples", [])
    sids = [_solution_id(p) for p in positives if _solution_id(p) in row_of]
    if not sids:
        return
    rows = [row_of[s] for s in sids]
    M = emb[rows]
    sims = M @ M.T
    mean_to_others = (sims.sum(axis=1) - 1.0) / max(len(rows) - 1, 1)
    medoid_sid = sids[int(np.argmax(mean_to_others))]
    for p in positives:
        p["is_medoid"] = _solution_id(p) == medoid_sid


def _positive_constraints(cluster: dict[str, Any], problems: pd.DataFrame) -> dict[str, bool]:
    positives = cluster.get("positive_examples", [])
    ratings = []
    for p in positives:
        pid = _problem_id(p)
        ratings.append(_rating(problems.loc[pid]) if pid in problems.index else None)
    ratings = [r for r in ratings if r is not None]
    return {
        "has_medoid": any(bool(p.get("is_medoid")) for p in positives),
        "surface_diverse_ge2": len(positives) >= 2,
        "has_boundary": any(bool(p.get("is_boundary")) for p in positives),
        "difficulty_varied": len(set(ratings)) > 1 if ratings else False,
    }


def _build_pool(
    emb_index: pd.DataFrame,
    emb: np.ndarray,
    emb_problem: np.ndarray,
    sigs: pd.DataFrame,
    accepted: pd.DataFrame,
    problems: pd.DataFrame,
) -> list[dict[str, Any]]:
    accepted_sids = set(accepted.index)
    pool: list[dict[str, Any]] = []
    for i, row in emb_index.reset_index(drop=True).iterrows():
        sid = str(row["solution_id"])
        pid = str(row["problem_id"])
        if sid not in sigs.index or sid not in accepted_sids or pid not in problems.index:
            continue
        subtype = str(row.get("subtype") or sigs.loc[sid].get("subtype") or "unknown")
        pool.append(
            {
                "solution_id": sid,
                "problem_id": pid,
                "family": canonicalize_family(str(row.get("problem_family") or "")),
                "subtype": subtype,
                "subtype_canonical": canonicalize_subtype(subtype),
                "confidence": _safe_float(sigs.loc[sid].get("confidence")),
                "editorial_agreement": _safe_float(sigs.loc[sid].get("editorial_agreement")),
                "solution_vec": emb[i],
                "problem_vec": emb_problem[i],
            }
        )
    return pool


def _source_candidate_cluster_ids(
    clusters: list[dict[str, Any]],
    cluster_candidates: pd.DataFrame,
) -> dict[str, str]:
    by_sid = cluster_candidates.set_index("solution_id")["cluster_id"].to_dict()
    out: dict[str, str] = {}
    for c in clusters:
        ids = [str(by_sid.get(_solution_id(p), "")) for p in c.get("positive_examples", [])]
        ids = [x for x in ids if x]
        out[c["cluster_id"]] = Counter(ids).most_common(1)[0][0] if ids else ""
    return out


def _choose_replacement_positive(
    cluster: dict[str, Any],
    source_candidate_id: str,
    used_positive_pids: set[str],
    current_sids: set[str],
    cluster_candidates: pd.DataFrame,
    sigs: pd.DataFrame,
    problems: pd.DataFrame,
    row_of: dict[str, int],
    emb: np.ndarray,
    qwen_failure_pids: set[str],
) -> str | None:
    family = canonicalize_family(cluster.get("parent_family", ""))
    target = canonicalize_subtype(cluster.get("target_subtype_canonical", ""))
    pos_sids = _normalize_sids(cluster)
    centroid = _mean_vector(pos_sids, row_of, emb)

    base = cluster_candidates.copy()
    base["problem_id"] = base["problem_id"].astype(str)
    base["solution_id"] = base["solution_id"].astype(str)
    base["family_norm"] = base["problem_family"].astype(str).map(canonicalize_family)
    base["subtype_norm"] = base["subtype"].astype(str).map(canonicalize_subtype)
    mask = (
        (base["family_norm"] == family)
        & (base["subtype_norm"] == target)
        & (~base["problem_id"].isin(used_positive_pids))
        & (~base["solution_id"].isin(current_sids))
    )
    candidates = base[mask]
    if source_candidate_id:
        same_cluster = candidates[candidates["cluster_id"].astype(str) == source_candidate_id]
        if not same_cluster.empty:
            candidates = pd.concat([same_cluster, candidates], ignore_index=True)
    scored: list[tuple[float, str]] = []
    seen_sids: set[str] = set()
    for _, r in candidates.iterrows():
        sid = str(r["solution_id"])
        pid = str(r["problem_id"])
        if sid in seen_sids or sid not in row_of or sid not in sigs.index or pid not in problems.index:
            continue
        seen_sids.add(sid)
        srow = sigs.loc[sid]
        sim = float(emb[row_of[sid]] @ centroid)
        qwen_bonus = 0.08 if pid in qwen_failure_pids else 0.0
        same_cluster_bonus = 0.06 if str(r.get("cluster_id")) == source_candidate_id else 0.0
        score = (
            0.50 * sim
            + 0.25 * _safe_float(srow.get("confidence"))
            + 0.15 * _safe_float(srow.get("editorial_agreement"))
            + qwen_bonus
            + same_cluster_bonus
        )
        scored.append((score, sid))
    if not scored:
        return None
    scored.sort(reverse=True, key=lambda x: (x[0], x[1]))
    return scored[0][1]


def _dedupe_positives(
    clusters: list[dict[str, Any]],
    source_candidate_ids: dict[str, str],
    cluster_candidates: pd.DataFrame,
    sigs: pd.DataFrame,
    problems: pd.DataFrame,
    row_of: dict[str, int],
    emb: np.ndarray,
    qwen_failure_pids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pid_occ: dict[str, list[tuple[str, int]]] = defaultdict(list)
    by_id = {c["cluster_id"]: c for c in clusters}
    for c in clusters:
        for i, p in enumerate(c.get("positive_examples", [])):
            pid_occ[_problem_id(p)].append((c["cluster_id"], i))

    replacements: list[dict[str, Any]] = []
    to_replace: list[tuple[str, int, str]] = []
    for pid, occ in sorted(pid_occ.items()):
        if len(occ) <= 1:
            continue
        keep = max(occ, key=lambda item: (_cluster_score(by_id[item[0]]), item[0]))
        for cid, idx in occ:
            if (cid, idx) != keep:
                to_replace.append((cid, idx, pid))

    used_positive_pids = {
        _problem_id(p)
        for c in clusters
        for p in c.get("positive_examples", [])
    }
    # Each duplicate pid remains in the kept cluster, so keep it in the used set.
    for cid, idx, old_pid in to_replace:
        c = by_id[cid]
        current_sids = {_solution_id(p) for p in c.get("positive_examples", [])}
        new_sid = _choose_replacement_positive(
            c,
            source_candidate_ids.get(cid, ""),
            used_positive_pids,
            current_sids,
            cluster_candidates,
            sigs,
            problems,
            row_of,
            emb,
            qwen_failure_pids,
        )
        if new_sid is None:
            replacements.append(
                {"cluster_id": cid, "old_problem_id": old_pid, "status": "failed"}
            )
            continue
        new_pos = _make_positive(new_sid, sigs, problems)
        old = c["positive_examples"][idx]
        c["positive_examples"][idx] = new_pos
        used_positive_pids.add(new_pos["problem_id"])
        replacements.append(
            {
                "cluster_id": cid,
                "old_problem_id": old_pid,
                "old_solution_id": old.get("solution_id"),
                "new_problem_id": new_pos["problem_id"],
                "new_solution_id": new_sid,
                "status": "replaced",
            }
        )

    for c in clusters:
        _recompute_medoid(c, row_of, emb)
        c["positive_constraints"] = _positive_constraints(c, problems)
    return clusters, replacements


def _ranked_pool(
    pool: list[dict[str, Any]],
    key_vec: np.ndarray,
    vec_key: str,
    exclude_pids: set[str],
    target_canonical: str,
    family: str | None = None,
    cross_family: bool | None = None,
    confusable: set[str] | None = None,
) -> list[tuple[float, dict[str, Any]]]:
    scored: list[tuple[float, dict[str, Any]]] = []
    seen: set[str] = set()
    for item in pool:
        pid = item["problem_id"]
        if pid in exclude_pids or pid in seen:
            continue
        if item["subtype_canonical"] == target_canonical:
            continue
        if family is not None and item["family"] != family:
            continue
        if cross_family is True and item["family"] == family:
            continue
        if cross_family is False and item["family"] != family:
            continue
        if confusable is not None and item["subtype_canonical"] not in confusable and item["subtype"] not in confusable:
            continue
        sim = float(item[vec_key] @ key_vec)
        score = sim + 0.03 * item["confidence"] + 0.02 * item["editorial_agreement"]
        scored.append((score, item))
        seen.add(pid)
    scored.sort(reverse=True, key=lambda x: (x[0], x[1]["problem_id"], x[1]["solution_id"]))
    return scored


def _take_candidates(
    ranked: list[tuple[float, dict[str, Any]]],
    selected: list[tuple[str, float, dict[str, Any]]],
    used: set[str],
    n: int,
    ntype: str,
) -> None:
    for score, item in ranked:
        if len([x for x in selected if x[0] == ntype]) >= n:
            break
        if item["problem_id"] in used:
            continue
        used.add(item["problem_id"])
        selected.append((ntype, score, item))


def _rebuild_hard_negatives(
    cluster: dict[str, Any],
    pool: list[dict[str, Any]],
    all_positive_pids: set[str],
    sigs: pd.DataFrame,
    row_of: dict[str, int],
    emb: np.ndarray,
    emb_problem: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    family = canonicalize_family(cluster.get("parent_family", ""))
    target = canonicalize_subtype(cluster.get("target_subtype_canonical", ""))
    pos_sids = _normalize_sids(cluster)
    centroid = _mean_vector(pos_sids, row_of, emb)
    centroid_p = _mean_vector(pos_sids, row_of, emb_problem)
    confusable: set[str] = set()
    for sid in pos_sids:
        if sid in sigs.index:
            for raw in _jloads(sigs.loc[sid].get("closest_confusable_subtypes"), []):
                confusable.add(str(raw))
                confusable.add(canonicalize_subtype(str(raw)))

    used = set(all_positive_pids)
    selected: list[tuple[str, float, dict[str, Any]]] = []

    same = _ranked_pool(pool, centroid, "solution_vec", used, target, family=family)
    _take_candidates(same, selected, used, 2, "same_family_different_subtype")

    cross = _ranked_pool(pool, centroid_p, "problem_vec", used, target, family=family, cross_family=True)
    _take_candidates(cross, selected, used, 2, "cross_family_surface_similar")

    if confusable:
        trap = _ranked_pool(pool, centroid, "solution_vec", used, target, confusable=confusable)
        _take_candidates(trap, selected, used, 1, "trap_negative")

    if len(selected) < 5:
        backfill = _ranked_pool(pool, centroid, "solution_vec", used, target)
        for score, item in backfill:
            if len(selected) >= 5:
                break
            if item["problem_id"] in used:
                continue
            used.add(item["problem_id"])
            selected.append(("backfill_nearest", score, item))

    negatives = [
        _make_negative(item, ntype, cluster.get("target_subtype", target), score, sigs)
        for ntype, score, item in selected[:5]
    ]
    counts = Counter(n["negative_type"] for n in negatives)
    return negatives, {"recipe_counts": dict(counts), "count": len(negatives)}


def _load_qwen_failures(path: Path) -> dict[str, pd.Series]:
    if not path.exists():
        return {}
    df = read_parquet(path)
    if df.empty:
        return {}
    return {str(r["problem_id"]): r for _, r in df.iterrows()}


def _load_existing_real_failures(clusters: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for c in clusters:
        for failure in c.get("small_model_failures", []):
            if failure.get("source") == "qwen_real":
                out.setdefault(str(failure.get("problem_id")), failure)
    return out


def _rebuild_failures(
    cluster: dict[str, Any],
    qwen_by_pid: dict[str, pd.Series],
    existing_real_by_pid: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    subtype = str(cluster.get("target_subtype") or cluster.get("target_subtype_canonical") or "")
    real: list[dict[str, Any]] = []
    used_pids: set[str] = set()
    for p in cluster.get("positive_examples", []):
        pid = _problem_id(p)
        if pid in qwen_by_pid:
            real.append(_make_failure_from_qwen(pid, qwen_by_pid[pid], subtype))
            used_pids.add(pid)
        elif pid in existing_real_by_pid:
            real.append(_make_failure_from_existing(existing_real_by_pid[pid], subtype))
            used_pids.add(pid)
        if len(real) >= 3:
            break
    if len(real) >= 3:
        return real[:3], len(real[:3])

    # Positive de-duplication can remove a problem that already had a real Qwen
    # failure. The failure is still useful as a cluster-level failure example, so
    # use the original cluster failures as a real fallback before placeholders.
    for old in cluster.get("small_model_failures", []):
        pid = str(old.get("problem_id") or "")
        if not pid or pid in used_pids or old.get("source") != "qwen_real":
            continue
        if pid in qwen_by_pid:
            real.append(_make_failure_from_qwen(pid, qwen_by_pid[pid], subtype))
        else:
            real.append(_make_failure_from_existing(old, subtype))
        used_pids.add(pid)
        if len(real) >= 3:
            break

    placeholders = [
        copy.deepcopy(f)
        for f in cluster.get("small_model_failures", [])
        if f.get("source") != "qwen_real"
    ]
    combined = real[:3]
    for f in placeholders:
        if len(combined) >= 3:
            break
        f["correct_skill"] = subtype
        combined.append(f)
    return combined[:3], len(real)


def _verification_level(cluster: dict[str, Any]) -> str:
    status = cluster.get("validation_status")
    if status == "verified" and cluster.get("generated_tests_checked"):
        return "verified_generated_tests"
    if status == "verified":
        return "verified_official_or_cached"
    if status == "partial":
        return "partial"
    return str(status or "unknown")


def _quality_flags(cluster: dict[str, Any], n_real: int) -> list[str]:
    flags: list[str] = []
    if cluster.get("validation_status") != "verified":
        flags.append(f"validation_{cluster.get('validation_status') or 'unknown'}")
    if not cluster.get("generated_tests_checked"):
        flags.append("generated_tests_not_all_checked")
    if n_real < 2:
        flags.append("insufficient_real_failures")
    if not (cluster.get("positive_constraints") or {}).get("has_boundary"):
        flags.append("no_boundary_positive")
    if (cluster.get("cluster_quality") or {}).get("manual_audit") != "passed":
        flags.append("manual_audit_pending")
    return flags


def _source_refs(input_hash: str) -> dict[str, Any]:
    return {
        "clean_clusters": "data/output/candidate_clusters_v1.clean.jsonl",
        "frozen_clusters": "data/output/candidate_clusters_v1.frozen.jsonl",
        "solution_signatures": "data/interim/solution_signatures.parquet",
        "cluster_candidates": "data/interim/cluster_candidates.parquet",
        "problems": "data/interim/problems_clean.parquet",
        "accepted": "data/interim/accepted_repr.parquet",
        "qwen_failures": "data/interim/qwen_failures.parquet",
        "input_sha256": input_hash,
    }


def _finalize_cluster(
    cluster: dict[str, Any],
    input_hash: str,
    n_real: int,
    action: dict[str, Any],
) -> dict[str, Any]:
    out = copy.deepcopy(cluster)
    flags = _quality_flags(out, n_real)
    structural_ok = (
        len(out.get("positive_examples", [])) == 5
        and len(out.get("hard_negatives", [])) == 5
        and len(out.get("small_model_failures", [])) == 3
        and n_real >= 2
    )
    ready = structural_ok and out.get("validation_status") == "verified"
    out["failures_status"] = "real" if n_real >= 2 else "placeholder"
    out["refinement_action"] = action
    out["quality_flags"] = flags
    out["ready_for_skill_induction"] = bool(ready)
    out["verification_level"] = _verification_level(out)
    out["source_artifact_refs"] = _source_refs(input_hash)
    out["input_sha256"] = input_hash
    return out


def _accepted_source(accepted: pd.DataFrame, sid: str) -> dict[str, Any]:
    if sid not in accepted.index:
        return {}
    row = accepted.loc[sid]
    return {
        "source": str(row.get("source") or ""),
        "programmingLanguage": str(row.get("programmingLanguage") or row.get("language") or ""),
        "verdict": str(row.get("verdict") or ""),
        "passed_test_count": row.get("passed_test_count"),
        "time_ms": row.get("time_ms"),
        "memory_bytes": row.get("memory_bytes"),
        "accept_repr_score": row.get("accept_repr_score"),
    }


def _signature_summary(sigs: pd.DataFrame, sid: str) -> dict[str, Any]:
    if sid not in sigs.index:
        return {}
    row = sigs.loc[sid]
    return {
        "parent_family": row.get("parent_family"),
        "subtype": row.get("subtype"),
        "subtype_raw": row.get("subtype_raw"),
        "core_state_or_invariant": row.get("core_state_or_invariant"),
        "data_structures": _jloads(row.get("data_structures"), []),
        "time_complexity": row.get("time_complexity"),
        "space_complexity": row.get("space_complexity"),
        "code_evidence": _jloads(row.get("code_evidence"), []),
        "closest_confusable_subtypes": _jloads(row.get("closest_confusable_subtypes"), []),
        "confidence": row.get("confidence"),
        "editorial_agreement": row.get("editorial_agreement"),
        "constraint_fit": row.get("constraint_fit"),
    }


def _problem_summary(problems: pd.DataFrame, pid: str) -> dict[str, Any]:
    if pid not in problems.index:
        return {}
    row = problems.loc[pid]
    return {
        "title": row.get("title"),
        "statement": row.get("statement"),
        "editorial": row.get("editorial"),
        "rating": row.get("rating"),
        "tags": _tags(row),
        "family": row.get("family"),
        "time_limit": row.get("time_limit"),
        "memory_limit": row.get("memory_limit"),
        "n_official_tests": row.get("n_official_tests"),
        "n_generated_tests": row.get("n_generated_tests"),
    }


def _join_example(
    example: dict[str, Any],
    problems: pd.DataFrame,
    accepted: pd.DataFrame,
    sigs: pd.DataFrame,
) -> dict[str, Any]:
    out = copy.deepcopy(example)
    pid = _problem_id(example)
    sid = _solution_id(example)
    out["problem"] = _problem_summary(problems, pid)
    out["accepted_solution"] = _accepted_source(accepted, sid)
    out["solution_signature"] = _signature_summary(sigs, sid)
    return out


def _build_joined(
    clusters: list[dict[str, Any]],
    problems: pd.DataFrame,
    accepted: pd.DataFrame,
    sigs: pd.DataFrame,
) -> list[dict[str, Any]]:
    joined = []
    for c in clusters:
        row = copy.deepcopy(c)
        row["positive_examples"] = [
            _join_example(p, problems, accepted, sigs)
            for p in c.get("positive_examples", [])
        ]
        row["hard_negatives"] = [
            _join_example(n, problems, accepted, sigs)
            for n in c.get("hard_negatives", [])
        ]
        joined.append(row)
    return joined


def _contamination_stats(clusters: list[dict[str, Any]]) -> dict[str, Any]:
    same_label = 0
    hneg_total = 0
    pos_by_pid: Counter[str] = Counter()
    hneg_by_pid: Counter[str] = Counter()
    failure_by_pid: Counter[str] = Counter()
    for c in clusters:
        target = canonicalize_subtype(str(c.get("target_subtype_canonical") or c.get("target_subtype") or ""))
        for p in c.get("positive_examples", []):
            pos_by_pid[_problem_id(p)] += 1
        for n in c.get("hard_negatives", []):
            hneg_total += 1
            hneg_by_pid[_problem_id(n)] += 1
            if canonicalize_subtype(str(n.get("correct_skill") or "")) == target:
                same_label += 1
        for f in c.get("small_model_failures", []):
            failure_by_pid[_problem_id(f)] += 1
    pos_set, hneg_set = set(pos_by_pid), set(hneg_by_pid)
    return {
        "hard_negative_same_canonical": same_label,
        "hard_negative_total": hneg_total,
        "duplicated_positive_problem_ids": sum(1 for v in pos_by_pid.values() if v > 1),
        "duplicated_positive_extra_refs": sum(v - 1 for v in pos_by_pid.values() if v > 1),
        "positive_hard_negative_overlap": len(pos_set & hneg_set),
        "unique_positive_problem_ids": len(pos_by_pid),
        "unique_hard_negative_problem_ids": len(hneg_by_pid),
        "unique_failure_problem_ids": len(failure_by_pid),
    }


def _manual_audit_list(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for c in clusters:
        flags = c.get("quality_flags") or []
        if c.get("ready_for_skill_induction"):
            continue
        reason = "validation_or_generated_tests"
        if "insufficient_real_failures" in flags:
            reason = "insufficient_real_failures"
        elif "no_boundary_positive" in flags:
            reason = "no_boundary_positive"
        rows.append(
            {
                "cluster_id": c["cluster_id"],
                "reason": reason,
                "quality_flags": flags,
                "manual_audit": "pending",
            }
        )
    return rows


def _report(audit: dict[str, Any]) -> str:
    before = audit["before"]
    after = audit["after"]
    lines = [
        "# Refined v1 Pure Audit",
        "",
        "## Summary",
        "",
        f"- Input clean clusters: {before['clusters']}",
        f"- High precision clusters: {after['high_precision_clusters']}",
        f"- Ready clusters: {after['ready_clusters']}",
        f"- Dropped clusters: {len(audit['dropped_clusters'])}",
        "",
        "## Contamination",
        "",
        f"- Hard negatives with same canonical skill: {before['contamination']['hard_negative_same_canonical']} -> {after['contamination']['hard_negative_same_canonical']}",
        f"- Positive/hard-negative overlap: {before['contamination']['positive_hard_negative_overlap']} -> {after['contamination']['positive_hard_negative_overlap']}",
        f"- Duplicated positive problem ids: {before['contamination']['duplicated_positive_problem_ids']} -> {after['contamination']['duplicated_positive_problem_ids']}",
        "",
        "## Distribution",
        "",
        f"- Family distribution: {json.dumps(after['family_counts'], ensure_ascii=False, sort_keys=True)}",
        f"- Validation distribution: {json.dumps(after['validation_counts'], ensure_ascii=False, sort_keys=True)}",
        "",
        "## Actions",
        "",
        f"- Positive replacements: {len(audit['positive_replacements'])}",
        f"- Hard-negative rebuilds: {audit['hard_negative_rebuilds']}",
        f"- Failure rebuilds: {audit['failure_rebuilds']}",
    ]
    if audit["dropped_clusters"]:
        lines += ["", "## Dropped Clusters", ""]
        for item in audit["dropped_clusters"]:
            lines.append(f"- {item['cluster_id']}: {', '.join(item['reasons'])}")
    return "\n".join(lines) + "\n"


def _fail_if_output_exists(out_dir: Path) -> None:
    if out_dir.exists():
        raise SystemExit(f"output dir already exists, refusing to overwrite: {out_dir}")


def _target_paths(out_dir: Path) -> dict[str, Path]:
    return {name: out_dir / name for name in TARGET_FILES}


def _load_inputs(cfg) -> dict[str, Any]:
    clean_path = output(cfg, "candidate_clusters_v1.clean.jsonl")
    frozen_path = output(cfg, "candidate_clusters_v1.frozen.jsonl")
    paths = {
        "clean": clean_path,
        "frozen": frozen_path,
        "solution_signatures": interim(cfg, "solution_signatures.parquet"),
        "cluster_candidates": interim(cfg, "cluster_candidates.parquet"),
        "problems": interim(cfg, "problems_clean.parquet"),
        "accepted": interim(cfg, "accepted_repr.parquet"),
        "qwen_failures": interim(cfg, "qwen_failures.parquet"),
        "embeddings": interim(cfg, "embeddings.npy"),
        "emb_problem": interim(cfg, "emb_problem.npy"),
        "emb_index": interim(cfg, "emb_index.parquet"),
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit("missing required input artifacts:\n" + "\n".join(missing))
    hashes = {name: _sha256(path) for name, path in paths.items()}
    input_hash = _combined_hash(hashes)
    return {
        "paths": paths,
        "hashes": hashes,
        "input_hash": input_hash,
        "clean": read_jsonl(clean_path),
        "frozen": _read_optional_jsonl(frozen_path),
        "sigs": read_parquet(paths["solution_signatures"]).set_index("solution_id"),
        "cluster_candidates": read_parquet(paths["cluster_candidates"]),
        "problems": read_parquet(paths["problems"]).set_index("problem_id"),
        "accepted": read_parquet(paths["accepted"]).set_index("solution_id"),
        "qwen_failures": _load_qwen_failures(paths["qwen_failures"]),
        "emb": np.load(paths["embeddings"]),
        "emb_problem": np.load(paths["emb_problem"]),
        "emb_index": read_parquet(paths["emb_index"]).reset_index(drop=True),
    }


def refine(output_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    cfg = load_config()
    out_dir = resolve_path(str(output_dir))
    if not dry_run:
        _fail_if_output_exists(out_dir)

    data = _load_inputs(cfg)
    clusters = copy.deepcopy(data["clean"])
    before_stats = {
        "clusters": len(clusters),
        "family_counts": dict(Counter(c.get("parent_family") for c in clusters)),
        "validation_counts": dict(Counter(c.get("validation_status") for c in clusters)),
        "contamination": _contamination_stats(clusters),
    }

    sigs = data["sigs"]
    problems = data["problems"]
    accepted = data["accepted"]
    cluster_candidates = data["cluster_candidates"]
    emb = data["emb"]
    emb_problem = data["emb_problem"]
    emb_index = data["emb_index"]
    row_of = {str(sid): i for i, sid in enumerate(emb_index["solution_id"].astype(str))}

    source_candidate_ids = _source_candidate_cluster_ids(clusters, cluster_candidates)
    qwen_by_pid = data["qwen_failures"]
    qwen_failure_pids = set(qwen_by_pid)
    frozen_real_by_pid = _load_existing_real_failures(data["frozen"])
    clean_real_by_pid = _load_existing_real_failures(data["clean"])
    existing_real_by_pid = {**clean_real_by_pid, **frozen_real_by_pid}

    clusters, positive_replacements = _dedupe_positives(
        clusters,
        source_candidate_ids,
        cluster_candidates,
        sigs,
        problems,
        row_of,
        emb,
        qwen_failure_pids,
    )

    pool = _build_pool(emb_index, emb, emb_problem, sigs, accepted, problems)
    all_positive_pids = {
        _problem_id(p)
        for c in clusters
        for p in c.get("positive_examples", [])
    }

    high_precision: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    hn_rebuilds = 0
    failure_rebuilds = 0
    for c in clusters:
        action = {
            "source_cluster_id": c["cluster_id"],
            "source_candidate_cluster_id": source_candidate_ids.get(c["cluster_id"], ""),
            "positive_replacements": [
                r for r in positive_replacements if r.get("cluster_id") == c["cluster_id"]
            ],
            "hard_negatives_rebuilt": True,
            "failures_rebuilt": True,
            "status_source": "candidate_clusters_v1.clean.jsonl",
        }

        c["hard_negatives"], hn_meta = _rebuild_hard_negatives(
            c, pool, all_positive_pids, sigs, row_of, emb, emb_problem
        )
        action["hard_negative_recipe"] = hn_meta
        hn_rebuilds += 1

        c["small_model_failures"], n_real = _rebuild_failures(c, qwen_by_pid, existing_real_by_pid)
        action["real_failure_count"] = n_real
        failure_rebuilds += 1

        finalized = _finalize_cluster(c, data["input_hash"], n_real, action)
        reasons = []
        if len(finalized.get("positive_examples", [])) != 5:
            reasons.append("positive_count")
        if len(finalized.get("hard_negatives", [])) != 5:
            reasons.append("hard_negative_count")
        if len(finalized.get("small_model_failures", [])) != 3:
            reasons.append("failure_count")
        if n_real < 2:
            reasons.append("insufficient_real_failures")
        if finalized.get("validation_status") not in ("verified", "partial"):
            reasons.append(f"validation_{finalized.get('validation_status')}")
        if reasons:
            dropped.append({"cluster_id": finalized["cluster_id"], "reasons": reasons})
            continue
        high_precision.append(finalized)

    ready = [c for c in high_precision if c.get("ready_for_skill_induction")]
    joined = _build_joined(high_precision, problems, accepted, sigs)
    manual = _manual_audit_list(high_precision)

    after_contamination = _contamination_stats(high_precision)
    audit = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "policy": "reuse_existing_labels_purity_first_no_overwrite",
        "before": before_stats,
        "after": {
            "high_precision_clusters": len(high_precision),
            "ready_clusters": len(ready),
            "family_counts": dict(Counter(c.get("parent_family") for c in high_precision)),
            "validation_counts": dict(Counter(c.get("validation_status") for c in high_precision)),
            "verification_levels": dict(Counter(c.get("verification_level") for c in high_precision)),
            "contamination": after_contamination,
        },
        "positive_replacements": positive_replacements,
        "hard_negative_rebuilds": hn_rebuilds,
        "failure_rebuilds": failure_rebuilds,
        "dropped_clusters": dropped,
        "input_hash": data["input_hash"],
        "input_hashes": data["hashes"],
    }
    manifest = {
        "created_at": audit["created_at"],
        "command": "python -m src.pipeline.s12_refine_existing --output-dir data/output/refined_v1_pure",
        "output_dir": str(out_dir),
        "policy": audit["policy"],
        "inputs": {name: str(path) for name, path in data["paths"].items()},
        "input_hashes": data["hashes"],
        "input_sha256": data["input_hash"],
        "counts": {
            "high_precision": len(high_precision),
            "ready": len(ready),
            "joined": len(joined),
            "manual_audit": len(manual),
        },
    }

    if dry_run:
        return {"audit": audit, "manifest": manifest}

    out_dir.mkdir(parents=True)
    paths = _target_paths(out_dir)
    write_jsonl((_jsonable(c) for c in high_precision), paths["candidate_clusters_v1.high_precision.jsonl"])
    write_jsonl((_jsonable(c) for c in ready), paths["candidate_clusters_v1.ready.jsonl"])
    write_jsonl((_jsonable(c) for c in joined), paths["candidate_clusters_v1.joined.jsonl"])
    write_jsonl((_jsonable(c) for c in manual), paths["manual_audit_list.high_precision.jsonl"])
    _write_json(paths["refinement_audit.json"], audit)
    paths["refinement_report.md"].write_text(_report(audit), encoding="utf-8")
    _write_json(paths["run_manifest.json"], manifest)
    return {"audit": audit, "manifest": manifest}


def _check_outputs(out_dir: Path) -> dict[str, Any]:
    out_dir = resolve_path(str(out_dir))
    paths = _target_paths(out_dir)
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise SystemExit("missing output files: " + ", ".join(missing))

    high = read_jsonl(paths["candidate_clusters_v1.high_precision.jsonl"])
    ready = read_jsonl(paths["candidate_clusters_v1.ready.jsonl"])
    joined = read_jsonl(paths["candidate_clusters_v1.joined.jsonl"])
    manifest = json.loads(paths["run_manifest.json"].read_text(encoding="utf-8"))

    errors: list[str] = []
    pos_pids: Counter[str] = Counter()
    hneg_pids: Counter[str] = Counter()
    for c in high:
        if c.get("input_sha256") != manifest.get("input_sha256"):
            errors.append(f"{c['cluster_id']}: input hash mismatch")
        if len(c.get("positive_examples", [])) != 5:
            errors.append(f"{c['cluster_id']}: positive count != 5")
        if len(c.get("hard_negatives", [])) != 5:
            errors.append(f"{c['cluster_id']}: hard negative count != 5")
        if len(c.get("small_model_failures", [])) != 3:
            errors.append(f"{c['cluster_id']}: failure count != 3")
        n_real = sum(1 for f in c.get("small_model_failures", []) if f.get("source") == "qwen_real")
        if n_real < 2:
            errors.append(f"{c['cluster_id']}: fewer than 2 real failures")
        target = canonicalize_subtype(str(c.get("target_subtype_canonical") or ""))
        for p in c.get("positive_examples", []):
            pos_pids[_problem_id(p)] += 1
        for n in c.get("hard_negatives", []):
            hneg_pids[_problem_id(n)] += 1
            if canonicalize_subtype(str(n.get("correct_skill") or "")) == target:
                errors.append(f"{c['cluster_id']}: same-canonical hard negative {n.get('problem_id')}")

    dup_pos = [pid for pid, n in pos_pids.items() if n > 1]
    if dup_pos:
        errors.append(f"duplicated positive problem ids: {dup_pos[:10]}")
    overlap = sorted(set(pos_pids) & set(hneg_pids))
    if overlap:
        errors.append(f"positive/hard-negative role overlap: {overlap[:10]}")

    ready_ids = {c["cluster_id"] for c in ready}
    for c in ready:
        if c.get("validation_status") != "verified":
            errors.append(f"{c['cluster_id']}: ready cluster not verified")
        n_real = sum(1 for f in c.get("small_model_failures", []) if f.get("source") == "qwen_real")
        if n_real < 2:
            errors.append(f"{c['cluster_id']}: ready cluster fewer than 2 real failures")
    for c in high:
        if c.get("ready_for_skill_induction") and c["cluster_id"] not in ready_ids:
            errors.append(f"{c['cluster_id']}: ready flag missing from ready.jsonl")

    if len(joined) != len(high):
        errors.append("joined row count differs from high_precision")
    for c in joined:
        for section in ("positive_examples", "hard_negatives"):
            for ex in c.get(section, []):
                if not (ex.get("problem") or {}).get("statement"):
                    errors.append(f"{c['cluster_id']}: joined {section} missing statement")
                if not (ex.get("accepted_solution") or {}).get("source"):
                    errors.append(f"{c['cluster_id']}: joined {section} missing accepted source")
                if not (ex.get("solution_signature") or {}).get("subtype"):
                    errors.append(f"{c['cluster_id']}: joined {section} missing signature")

    if errors:
        raise SystemExit("refined output check failed:\n" + "\n".join(errors[:50]))
    return {
        "high_precision": len(high),
        "ready": len(ready),
        "joined": len(joined),
        "positive_problem_ids": len(pos_pids),
        "hard_negative_problem_ids": len(hneg_pids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/output/refined_v1_pure")
    parser.add_argument("--dry-run", action="store_true", help="compute audit in memory only")
    parser.add_argument("--check-only", action="store_true", help="validate an existing refined output dir")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.check_only:
        summary = _check_outputs(out_dir)
        print(f"[s12] check passed: {json.dumps(summary, ensure_ascii=False, sort_keys=True)}")
        return

    result = refine(out_dir, dry_run=args.dry_run)
    audit = result["audit"]
    if args.dry_run:
        print(
            "[s12] dry-run complete: "
            f"high_precision={audit['after']['high_precision_clusters']} "
            f"ready={audit['after']['ready_clusters']} "
            f"dropped={len(audit['dropped_clusters'])}"
        )
        return
    print(
        "[s12] wrote refined artifacts: "
        f"high_precision={audit['after']['high_precision_clusters']} "
        f"ready={audit['after']['ready_clusters']} "
        f"dropped={len(audit['dropped_clusters'])}"
    )


if __name__ == "__main__":
    main()
