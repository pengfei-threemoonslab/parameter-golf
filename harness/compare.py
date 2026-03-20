from __future__ import annotations

from typing import Any

from .models import HarnessPolicy, ParsedTrainLog, RunResult


def is_allowed_path(path: str, allowed_paths: list[str]) -> bool:
    if not allowed_paths:
        return True
    normalized = path.strip("/")
    for allowed in allowed_paths:
        candidate = allowed.strip("/")
        if candidate in {"", ".", "*"}:
            return True
        if normalized == candidate or normalized.startswith(candidate + "/"):
            return True
    return False


def validate_allowed_paths(files_touched: list[str], allowed_paths: list[str]) -> list[str]:
    return [path for path in files_touched if not is_allowed_path(path, allowed_paths)]


def touches_forbidden_paths(files_touched: list[str], policy: HarnessPolicy) -> list[str]:
    hits: list[str] = []
    for path in files_touched:
        normalized = path.strip("/")
        for prefix in policy.forbidden_path_prefixes:
            candidate = prefix.strip("/")
            if normalized == candidate or normalized.startswith(candidate + "/"):
                hits.append(path)
                break
    return hits


def touches_harness_guard(files_touched: list[str], policy: HarnessPolicy) -> bool:
    for path in files_touched:
        normalized = path.strip("/")
        for prefix in policy.harness_guard_prefixes:
            candidate = prefix.strip("/")
            if normalized == candidate or normalized.startswith(candidate + "/"):
                return True
    return False


def classify_effective_track(track_requested: str, files_touched: list[str], policy: HarnessPolicy) -> str:
    if track_requested != "record_10min_16mb":
        return track_requested
    allowlist = set(policy.leaderboard_record_allowlist)
    if all(path in allowlist for path in files_touched):
        return track_requested
    return "non_record_16mb"


def evaluate_constraints(parsed: ParsedTrainLog, track_effective: str, policy: HarnessPolicy, exit_code: int | None) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if exit_code not in (None, 0):
        failures.append(f"runner exited with status {exit_code}")
    track_policy = policy.tracks.get(track_effective, {})
    if track_policy.get("require_final_roundtrip", True) and parsed.val_bpb_final is None:
        failures.append("missing final roundtrip metric")
    if track_policy.get("require_bytes", True):
        if parsed.bytes_total is None:
            failures.append("missing total submission bytes")
        elif parsed.bytes_total > policy.bytes_cap:
            failures.append(f"bytes_total {parsed.bytes_total} exceeds cap {policy.bytes_cap}")
    max_wallclock_ms = int(track_policy.get("max_wallclock_ms") or 0)
    if max_wallclock_ms > 0:
        if parsed.train_time_ms is None:
            failures.append("missing train wallclock")
        elif parsed.train_time_ms > max_wallclock_ms + policy.wallclock_tolerance_ms:
            failures.append(
                f"train_time_ms {parsed.train_time_ms} exceeds cap {max_wallclock_ms} (+{policy.wallclock_tolerance_ms}ms tolerance)"
            )
    return not failures, failures


def _comparator_sort_key(row: dict[str, Any]) -> tuple[float, int, int]:
    return (
        float(row.get("val_bpb_final") or float("inf")),
        int(row.get("bytes_total") or 2**31 - 1),
        int(row.get("train_time_ms") or 2**31 - 1),
    )


def choose_comparator(
    rows: list[dict[str, Any]],
    *,
    comparison_group: str,
    track_effective: str,
    dataset: str | None,
    tokenizer: str | None,
    exclude_id: str | None = None,
) -> dict[str, Any] | None:
    candidates = []
    for row in rows:
        if exclude_id is not None and row.get("experiment_id") == exclude_id:
            continue
        if row.get("comparison_group") != comparison_group:
            continue
        if row.get("track_effective") != track_effective:
            continue
        if row.get("dataset") != dataset:
            continue
        if row.get("tokenizer") != tokenizer:
            continue
        if not row.get("constraints_passed"):
            continue
        if row.get("val_bpb_final") is None:
            continue
        candidates.append(row)
    if not candidates:
        return None
    return sorted(candidates, key=_comparator_sort_key)[0]


def should_promote(
    result: RunResult,
    comparator: dict[str, Any] | None,
    *,
    min_promote_delta_bpb: float,
) -> tuple[bool, str | None]:
    if not result.constraints_passed or result.val_bpb_final is None:
        return False, None
    if comparator is None or comparator.get("val_bpb_final") is None:
        return True, None
    delta = float(comparator["val_bpb_final"]) - float(result.val_bpb_final)
    return delta >= min_promote_delta_bpb, str(comparator.get("experiment_id") or "")
