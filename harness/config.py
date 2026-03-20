from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

from .models import HarnessConfig, HarnessPolicy, Proposal
from .utils import read_json


def load_config(path: Path) -> HarnessConfig:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    runner_cmd = {str(k): str(v) for k, v in (data.get("runner_cmd") or {}).items()}
    return HarnessConfig(
        planner_cmd=str(data.get("planner_cmd") or ""),
        editor_cmd=str(data.get("editor_cmd") or ""),
        harness_check_cmd=str(data.get("harness_check_cmd") or "python3 -m unittest discover -s tests -p 'test_*.py'"),
        runner_cmd=runner_cmd,
        worktree_root=Path(str(data.get("worktree_root") or "/tmp/parameter-golf-worktrees")).expanduser(),
        promotion_branch_prefix=str(data.get("promotion_branch_prefix") or "codex/research/"),
        min_promote_delta_bpb=float(data.get("min_promote_delta_bpb") or 0.001),
        config_path=path.resolve(),
    )


def load_policy(path: Path, config: HarnessConfig | None = None) -> HarnessPolicy:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"```toml\n(.*?)\n```", text, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find TOML policy block in {path}")
    data = tomllib.loads(match.group(1))
    policy = data.get("policy") or {}
    tracks = data.get("track") or {}
    return HarnessPolicy(
        objective_metric=str(policy.get("objective_metric") or "final_int8_zlib_roundtrip_exact.val_bpb"),
        bytes_cap=int(policy.get("bytes_cap") or 16_000_000),
        min_promote_delta_bpb=float(
            policy.get("min_promote_delta_bpb")
            if policy.get("min_promote_delta_bpb") is not None
            else (config.min_promote_delta_bpb if config is not None else 0.001)
        ),
        wallclock_tolerance_ms=int(policy.get("wallclock_tolerance_ms") or 1000),
        promotion_branch_prefix=str(
            policy.get("promotion_branch_prefix")
            or (config.promotion_branch_prefix if config is not None else "codex/research/")
        ),
        forbidden_path_prefixes=tuple(str(x) for x in policy.get("forbidden_path_prefixes", [])),
        leaderboard_record_allowlist=tuple(str(x) for x in policy.get("leaderboard_record_allowlist", [])),
        harness_guard_prefixes=tuple(str(x) for x in policy.get("harness_guard_prefixes", [])),
        tracks={str(k): dict(v) for k, v in tracks.items()},
        policy_path=path.resolve(),
    )


def load_proposal(path: Path) -> Proposal:
    data = read_json(path)
    required = [
        "id",
        "base_ref",
        "title",
        "hypothesis",
        "track_requested",
        "allowed_paths",
        "edit_brief",
        "train_command_key",
        "budget_overrides",
        "comparison_group",
        "rollback_notes",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Proposal {path} is missing required fields: {', '.join(missing)}")
    extra = {k: v for k, v in data.items() if k not in set(required + ["preflight_command_key", "planner_context"])}
    return Proposal(
        id=str(data["id"]),
        base_ref=str(data["base_ref"]),
        title=str(data["title"]),
        hypothesis=str(data["hypothesis"]),
        track_requested=str(data["track_requested"]),
        allowed_paths=[str(x) for x in data["allowed_paths"]],
        edit_brief=str(data["edit_brief"]),
        train_command_key=str(data["train_command_key"]),
        budget_overrides=dict(data["budget_overrides"]),
        comparison_group=str(data["comparison_group"]),
        rollback_notes=str(data["rollback_notes"]),
        preflight_command_key=None if data.get("preflight_command_key") in (None, "") else str(data["preflight_command_key"]),
        planner_context=dict(data.get("planner_context") or {}),
        extra=extra,
    )


def current_head(repo_root: Path) -> str:
    from .utils import run_shell

    completed = run_shell("git rev-parse HEAD", cwd=repo_root)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "Failed to resolve HEAD")
    return completed.stdout.strip()


def recent_ledger_context(ledger_rows: list[dict[str, Any]], *, limit: int = 5) -> list[dict[str, Any]]:
    return ledger_rows[-limit:]

