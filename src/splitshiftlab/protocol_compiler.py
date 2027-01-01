"""Explainable feasibility preflight for group-disjoint split protocols.

Step 2.21: exact class-support feasibility for bounded group assignments.
Does not modify data, train models, or open final test data.
For group mode, proves feasibility of row minima given *exactly* the number
of validation groups specified by the decimal group-fraction rule.

It is a preflight checker, NOT a comprehensive logical constraint compiler.
"""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations, islice
from math import comb
from numbers import Integral
import json
from typing import Any

import numpy as np
import pandas as pd

from .core import _validation_group_count, ProtocolSpec, SplitResult, _validate_frame, dataset_fingerprint, audit_split, _make_result
from . import __version__


def _violation(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _base(df: pd.DataFrame, spec: ProtocolSpec) -> dict[str, Any]:
    return {
        "software_component": "splitshiftlab.protocol_compiler",
        "stage": "group and per-class feasibility preflight",
        "software_version": __version__,
        "schema_version": "2.0",
        "status": "undetermined",
        "supported_mode": "group",
        "mode": spec.mode,
        "input_rows": len(df),
        "dataset_sha256": None,
        "specification": asdict(spec),
        "blockers": [],
        "unresolved_requirements": [],
        "certificate": None,
        "caution": "A feasibility certificate is not an experiment, model evaluation, or a leakage-free guarantee outside checked constraints.",
    }


def _class_support_counts(
    df: pd.DataFrame, spec: ProtocolSpec, inverse_groups: np.ndarray, group_count: int
) -> tuple[list[str], np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Construct group-by-class counts without losing label identity."""
    class_codes, classes = pd.factorize(df[spec.target], sort=False)
    if (class_codes < 0).any():
        raise ValueError("Class-support evaluation cannot contain missing target labels")
    counts = np.zeros((group_count, len(classes)), dtype=np.int64)
    np.add.at(counts, (inverse_groups, class_codes), 1)
    keys = [str(value) for value in classes]
    if len(set(keys)) != len(keys):
        keys = [f"class:{i}" for i in range(len(classes))]
    identities = [{"key": key, "display": str(value), "type": type(value).__name__, "repr": repr(value)}
                  for key, value in zip(keys, classes)]
    return keys, counts, counts.sum(axis=0), identities


def _group_codes(df, spec):
    """Use pandas equality and reject ambiguous serialized IDs."""
    codes, values = pd.factorize(df[spec.group_col], sort=False)
    labels = [str(v) for v in values]
    if len(set(labels)) != len(labels):
        raise ValueError("Distinct group IDs have identical string representations; normalize group IDs")
    order = sorted(range(len(labels)), key=labels.__getitem__)
    remap = np.empty(len(order), dtype=np.intp)
    remap[order] = np.arange(len(order))
    return np.asarray([labels[i] for i in order], dtype=str), remap[codes]



def _witness_support(
    group_indices: tuple[int, ...], counts: np.ndarray, total: np.ndarray, minimum: int
) -> tuple[bool, np.ndarray, np.ndarray]:
    valid = counts[list(group_indices)].sum(axis=0)
    train = total - valid
    return bool(np.all(valid >= minimum) and np.all(train >= minimum)), train, valid



def _find_class_support_allocation(
    n_groups: int,
    k: int,
    sizes: list[int],
    total_rows: int,
    min_train_rows: int,
    min_validation_rows: int,
    per_group: np.ndarray,
    totals: np.ndarray,
    minimum: int,
    *,
    batch_size: int = 1024,
    max_allocations: int | None = None,
    metrics: dict | None = None,
) -> tuple[tuple[int, ...] | None, np.ndarray | None, np.ndarray | None, int, int]:
    """Find first exact-k feasible allocation, streaming NumPy-checked batches.

    Group combinations remain in the same lexicographic order as the original
    Python enumeration. Only a bounded batch is materialized at a time.
    Returned examined count stops at the first valid allocation, inclusive.
    No witness proves infeasibility only if the full combination space was checked.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    sizes_arr = np.asarray(sizes, dtype=np.int64)
    # Bound temporary advanced-indexing arrays even on many-class datasets.
    max_batch = max(1, 262_144 // max(1, k * per_group.shape[1]))
    batch_size = min(batch_size, max_batch)
    iterator = combinations(range(n_groups), k)
    if max_allocations is not None:
        iterator = islice(iterator, max_allocations)
    checked = 0
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            return None, None, None, 0, checked
        if metrics is not None:
            metrics["physical_batch_candidates"] += len(batch)
        indices = np.asarray(batch, dtype=np.intp)
        row_counts = sizes_arr[indices].sum(axis=1)
        row_ok = ((row_counts >= min_validation_rows)
                  & (total_rows - row_counts >= min_train_rows))
        # Skip the more expensive class sums if no allocation in the batch
        # satisfies the basic row constraints.
        if row_ok.any():
            eligible_idx = np.flatnonzero(row_ok)
            valid_counts = per_group[indices[eligible_idx]].sum(axis=1)
            support_ok = np.all(
                (valid_counts >= minimum) & (totals - valid_counts >= minimum),
                axis=1,
            )
            hits = np.flatnonzero(support_ok)
            if hits.size:
                eligible_position = int(hits[0])
                position = int(eligible_idx[eligible_position])
                validation = valid_counts[eligible_position]
                selected = tuple(int(i) for i in indices[position])
                return (
                    selected, totals - validation, validation,
                    int(row_counts[position]), checked + position + 1,
                )
        checked += len(batch)


def _preflight_impl(
    df: pd.DataFrame,
    spec: ProtocolSpec,
    *,
    max_groups: int = 60,
    max_rows: int = 200_000,
    max_class_allocations: int = 250_000,
) -> dict[str, Any]:
    """Internal exact-k group preflight implementation.

    Returns status='feasible' with constructive witness when verified,
    'infeasible' only when impossibility is established, or 'undetermined'
    when resource limits or unverified class-support constraints prevent proof.

    `test_size` is a GROUP fraction interpreted via str(float(test_size)),
    not a guarantee of an exact fraction of rows.

    Row feasibility is solved using cardinality-constrained subset-sum DP.
    When requested, class totals and group incidence are screened before DP.
    A row-feasible witness is then checked against class minima,
    then bounded exact combination search can prove existence/impossibility.
    When the exhaustive search budget is insufficient and no witness has been
    identified, status is undetermined rather than falsely infeasible.
    """
    result = _base(df, spec)
    result["search"] = {"max_groups": max_groups, "max_rows": max_rows,
                        "max_class_allocations": max_class_allocations,
                        "dp_witness_checks": 0, "enumeration_candidates_examined": 0,
                        "physical_batch_candidates": 0, "enumeration_complete": False}
    if spec.mode != "group":
        result["status"] = "unsupported"
        result["unresolved_requirements"] = ["Only mode='group' is supported."]
        return result
    try:
        _validate_frame(df, spec, check_row_minimum=False)
        labels, inv = _group_codes(df, spec)
        result["dataset_sha256"] = dataset_fingerprint(df)
    except (ValueError, TypeError) as exc:
        result["status"] = "invalid_input"
        result["blockers"] = [_violation("INVALID_INPUT_OR_SPECIFICATION", str(exc))]
        return result
    if len(df) < spec.min_train_rows + spec.min_test_rows:
        result["status"] = "infeasible"
        result["blockers"] = [_violation("INSUFFICIENT_TOTAL_ROWS", "Total rows are below the sum of both partition minima.")]
        return result

    sizes = np.bincount(inv).astype(int).tolist()
    n_groups = len(sizes)
    k = _validation_group_count(n_groups, spec.test_size)
    result.update({"total_groups": n_groups, "required_validation_groups": k,
                   "required_training_groups": n_groups - k,
                   "group_fraction_not_row_fraction": True,
                   "validated_constraints": ["group cardinality", "group disjointness", "minimum row counts"]})

    if n_groups < 2 or k <= 0 or k >= n_groups:
        result["status"] = "infeasible"
        result["blockers"] = [_violation("INSUFFICIENT_GROUPS", "At least one whole group must remain in both training and validation.")]
        return result
    if n_groups > max_groups or len(df) > max_rows:
        result["status"] = "undetermined"
        result["unresolved_requirements"] = [
            f"Exact preflight capped at {max_groups} groups and {max_rows} rows; dataset exceeds this bound."
        ]
        return result

    result["possible_group_allocations"] = comb(n_groups, k)

    if spec.min_class_support:
        minimum = spec.min_class_support
        class_labels, per_group, totals, identities = _class_support_counts(df, spec, inv, n_groups)
        result["requested_minimum_class_support"] = minimum
        result["class_labels"] = class_labels
        result["class_identities"] = identities
        result["global_class_counts"] = dict(zip(class_labels, map(int, totals)))
        group_counts = np.count_nonzero(per_group, axis=0)
        result["class_group_counts"] = dict(zip(class_labels, map(int, group_counts)))
        result["class_support_search_method"] = "necessary conditions"

        # A total of 2*m examples per class is necessary, regardless of split.
        underrepresented = [class_labels[i] for i, total in enumerate(totals)
                            if int(total) < 2 * minimum]
        if underrepresented:
            result["status"] = "infeasible"
            result["certificate"] = None
            result["blockers"] = [_violation(
                "INSUFFICIENT_GLOBAL_CLASS_SUPPORT",
                f"Classes {underrepresented} contain fewer than 2 * {minimum} "
                "examples overall, so both partitions cannot meet the minimum."
            )]
            result["classes_with_insufficient_global_support"] = underrepresented
            return result

        # Each side must contain a positive count. An indivisible group
        # cannot supply both sides, even when the global total is sufficient.
        confined = [key for key, count in zip(class_labels, group_counts) if count < 2]
        if confined:
            result["status"] = "infeasible"
            result["classes_with_insufficient_groups"] = confined
            result["blockers"] = [_violation(
                "INSUFFICIENT_CLASS_GROUPS",
                f"Classes {confined} occur in fewer than two groups. "
                "Both disjoint partitions require positive support."
            )]
            return result

    # DP state: number of selected groups -> validation row count -> example group indices.
    states: list[dict[int, tuple[int, ...]]] = [{0: ()}] + [{} for _ in range(k)]
    for group_index, group_size in enumerate(sizes):
        for selected_count in range(min(k, group_index + 1), 0, -1):
            for sum_rows, witness in list(states[selected_count - 1].items()):
                new_sum = sum_rows + group_size
                if new_sum not in states[selected_count]:
                    states[selected_count][new_sum] = witness + (group_index,)

    valid_sums = [s for s in states[k]
                  if s >= spec.min_test_rows and len(df) - s >= spec.min_train_rows]
    if not valid_sums:
        result["status"] = "infeasible"
        result["blockers"] = [_violation(
            "NO_VALID_GROUP_ALLOCATION",
            "No allocation of exactly the required number of whole validation groups satisfies both minimum row requirements."
        )]
        result["attainable_validation_row_range"] = (
            [min(states[k]), max(states[k])] if states[k] else None
        )
        return result

    # Best documented witness: group-respecting split closest to nominal ROW proportion.
    target_rows = len(df) * spec.test_size
    best_sum = min(valid_sums, key=lambda s: (abs(s - target_rows), s))
    selected = states[k][best_sum]
    mask = np.isin(inv, selected)
    train_n = int((~mask).sum())
    valid_n = int(mask.sum())
    certificate: dict[str, Any] = {
        "validation_group_ids": labels[list(selected)].tolist(),
        "training_groups": n_groups - k,
        "validation_groups": k,
        "training_rows": train_n,
        "validation_rows": valid_n,
        "subject_overlap": 0,
        "source": "exact cardinality-constrained subset-sum dynamic programming",
        "guarantees": ["group disjointness", "minimum training rows", "minimum validation rows"],
    }
    result["certificate"] = certificate
    result["feasible_validation_row_count_options"] = len(valid_sums)

    if spec.min_class_support:
        result["class_support_search_method"] = "bounded exact combination enumeration"
        found, train_support, validation_support = _witness_support(
            selected, per_group, totals, minimum
        )
        search = result["search"]
        search["dp_witness_checks"] = 1
        allocations_examined = 1
        if not found:
            n_allocations = result["possible_group_allocations"]
            (candidate, tr_counts, val_counts, candidate_size,
             allocations_examined) = _find_class_support_allocation(
                 n_groups, k, sizes, len(df), spec.min_train_rows,
                 spec.min_test_rows, per_group, totals, minimum,
                 max_allocations=max_class_allocations, metrics=search,
             )
            search["enumeration_candidates_examined"] = allocations_examined
            search["enumeration_complete"] = search["physical_batch_candidates"] == n_allocations
            if candidate is not None:
                selected = candidate
                train_support, validation_support = tr_counts, val_counts
                best_sum = candidate_size
                certificate["source"] = "exact-k combination search with batched class-support checks after row-feasibility dynamic programming"
                found = True
        # Legacy field counts logical enumeration prefix, or one DP check.
        result["class_support_allocations_examined"] = allocations_examined
        result["class_support_search_exhausted"] = bool(search["enumeration_complete"] and not found)
        if not found:
            result["certificate"] = None
            if not search["enumeration_complete"]:
                result["status"] = "undetermined"
                result["unresolved_requirements"] = [f"Enumeration budget {max_class_allocations} exhausted after checking {allocations_examined} of {n_allocations} combinations without a witness."]
            else:
                result["status"] = "infeasible"
                result["blockers"] = [_violation("NO_VALID_CLASS_SUPPORT_ALLOCATION", "All exact-k whole-group allocations were checked; none satisfies all constraints.")]
            return result
        mask = np.isin(inv, selected)
        certificate.update({
            "validation_group_ids": labels[list(selected)].tolist(),
            "training_rows": len(df) - int(mask.sum()),
            "validation_rows": int(mask.sum()),
            "minimum_class_support": minimum,
            "per_class_train_counts": dict(zip(class_labels, map(int, train_support))),
            "per_class_validation_counts": dict(zip(class_labels, map(int, validation_support))),
        })
        certificate["guarantees"].append("minimum class support on this witness")
        result["validated_constraints"].append("minimum per-class support in both partitions")
    result["status"] = "feasible"
    return result


def preflight_group_protocol(df: pd.DataFrame, spec: ProtocolSpec, *,
                             max_groups: int = 60, max_rows: int = 200_000,
                             max_class_allocations: int = 250_000) -> dict[str, Any]:
    """Exact-k group feasibility; enumeration cap excludes one DP witness check.

    Invalid data and unsupported modes are not feasibility verdicts.
    Invalid API arguments raise exceptions.
    """
    if not isinstance(df, pd.DataFrame) or not isinstance(spec, ProtocolSpec):
        raise TypeError("Expected a DataFrame and ProtocolSpec")
    for name, value in (("max_groups", max_groups), ("max_rows", max_rows),
                        ("max_class_allocations", max_class_allocations)):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= 2**63-1:
            raise ValueError(f"{name} must be a positive integer within int64 range")
    result = _preflight_impl(df, spec, max_groups=int(max_groups), max_rows=int(max_rows),
                             max_class_allocations=int(max_class_allocations))
    status = result["status"]
    search = result["search"]
    if status == "feasible":
        reason, evidence = "verified_witness", "constructive_witness"
        _reconstruct(df, spec, result)
        result["certificate"]["witness_verified"] = True
    elif status == "infeasible":
        reason = result["blockers"][0]["code"]
        evidence = {"NO_VALID_GROUP_ALLOCATION": "exact_row_dp_exclusion",
                    "NO_VALID_CLASS_SUPPORT_ALLOCATION": "complete_enumeration"}.get(reason, "necessary_condition")
    elif status == "undetermined":
        reason = "enumeration_budget_exhausted" if search["enumeration_candidates_examined"] else "input_resource_cap"
        evidence = "no_proof"
    else:
        reason, evidence = status, "not_a_feasibility_verdict"
    search["termination_reason"] = reason
    result["evidence_type"] = evidence
    return result


def _reconstruct(df: pd.DataFrame, spec: ProtocolSpec, report: dict) -> SplitResult:
    """Rebuild witness; recheck protocol and recorded counts."""
    _validate_frame(df, spec)
    if spec.mode != "group" or report.get("status") != "feasible":
        raise ValueError("A feasible group report is required")
    if report.get("schema_version") != "2.0":
        raise ValueError("Unsupported certificate schema")
    if report.get("dataset_sha256") != dataset_fingerprint(df):
        raise ValueError("Dataset fingerprint mismatch")
    if json.dumps(report.get("specification"), sort_keys=True, default=str) != json.dumps(asdict(spec), sort_keys=True, default=str):
        raise ValueError("Protocol specification mismatch")
    cert = report.get("certificate")
    if not isinstance(cert, dict):
        raise ValueError("Missing certificate")
    labels, inv = _group_codes(df, spec)
    chosen = cert.get("validation_group_ids")
    if (not isinstance(chosen, list) or not all(isinstance(x, str) for x in chosen)
            or len(set(chosen)) != len(chosen) or not set(chosen).issubset(set(labels))):
        raise ValueError("Invalid certificate group IDs")
    selected = np.flatnonzero(np.isin(labels, chosen))
    mask = np.isin(inv, selected)
    result = _make_result(np.flatnonzero(~mask), np.flatnonzero(mask), len(df), "certificate")
    result.audit = audit_split(df, spec, result)
    if not result.audit["valid"]:
        raise ValueError("Certificate violates protocol: " + "; ".join(result.audit["violations"]))
    expected = {"training_groups": len(labels) - len(chosen), "validation_groups": len(chosen),
                "training_rows": len(result.train_idx), "validation_rows": len(result.test_idx), "subject_overlap": 0}
    if spec.min_class_support:
        keys, counts, totals, identities = _class_support_counts(df, spec, inv, len(labels))
        ok, train, valid = _witness_support(tuple(selected), counts, totals, spec.min_class_support)
        if not ok or report.get("class_identities") != identities:
            raise ValueError("Certificate class identities or support mismatch")
        expected.update({"minimum_class_support": spec.min_class_support,
                         "per_class_train_counts": dict(zip(keys, map(int, train))),
                         "per_class_validation_counts": dict(zip(keys, map(int, valid)))})
    if any(cert.get(key) != value for key, value in expected.items()):
        raise ValueError("Certificate counts mismatch")
    result.metadata.update({"dataset_sha256": dataset_fingerprint(df), "protocol": asdict(spec),
                            "certificate_schema_version": "2.0", "software_version": __version__})
    return result


def split_from_certificate(df: pd.DataFrame, spec: ProtocolSpec, report: dict) -> SplitResult:
    """Reconstruct and audit a v2 feasible witness; never fit a model."""
    return _reconstruct(df, spec, report)
