from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class HarnessConfig:
    planner_cmd: str
    editor_cmd: str
    harness_check_cmd: str
    runner_cmd: dict[str, str]
    worktree_root: Path
    promotion_branch_prefix: str
    min_promote_delta_bpb: float
    config_path: Path


@dataclass(slots=True)
class HarnessPolicy:
    objective_metric: str
    bytes_cap: int
    min_promote_delta_bpb: float
    wallclock_tolerance_ms: int
    promotion_branch_prefix: str
    forbidden_path_prefixes: tuple[str, ...]
    leaderboard_record_allowlist: tuple[str, ...]
    harness_guard_prefixes: tuple[str, ...]
    tracks: dict[str, dict[str, Any]]
    policy_path: Path


@dataclass(slots=True)
class Proposal:
    id: str
    base_ref: str
    title: str
    hypothesis: str
    track_requested: str
    allowed_paths: list[str]
    edit_brief: str
    train_command_key: str
    budget_overrides: dict[str, Any]
    comparison_group: str
    rollback_notes: str
    preflight_command_key: str | None = None
    planner_context: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        extra = data.pop("extra")
        data.update(extra)
        return data


@dataclass(slots=True)
class ParsedTrainLog:
    dataset: str | None
    tokenizer_path: str | None
    val_loss_final: float | None
    val_bpb_final: float | None
    val_loss_prequant: float | None
    val_bpb_prequant: float | None
    bytes_total: int | None
    train_time_ms: int | None
    eval_time_ms: int | None
    stop_reason: str | None
    peak_memory_allocated_mib: int | None
    peak_memory_reserved_mib: int | None
    final_step: int | None
    final_step_total: int | None
    raw_log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RunResult:
    experiment_id: str
    base_ref: str
    branch: str | None
    worktree_path: str | None
    track_requested: str
    track_effective: str
    comparison_group: str
    dataset: str | None
    tokenizer: str | None
    files_touched: list[str]
    proposal_path: str
    result_path: str
    train_log_path: str
    patch_path: str | None
    summary_path: str | None
    val_bpb_final: float | None
    val_bpb_prequant: float | None
    bytes_total: int | None
    train_time_ms: int | None
    eval_time_ms: int | None
    stop_reason: str | None
    decision: str
    baseline_compared_against: str | None
    comparator_val_bpb: float | None
    constraints_passed: bool
    exit_code: int | None
    failure_reasons: list[str]
    source: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

