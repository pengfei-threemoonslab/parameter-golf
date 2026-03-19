from __future__ import annotations

import argparse
from pathlib import Path

from .config import current_head, load_config, recent_ledger_context
from .ledger import load_ledger
from .models import Proposal
from .utils import ensure_dir, utc_now_iso, write_json


def scaffold_proposal(
    repo_root: Path,
    *,
    config_path: Path,
    ledger_path: Path,
    output_path: Path,
    proposal_id: str,
    title: str,
    hypothesis: str,
    track_requested: str,
    allowed_paths: list[str],
    edit_brief: str,
    train_command_key: str,
    comparison_group: str,
    rollback_notes: str,
    budget_overrides: dict[str, str],
) -> Proposal:
    load_config(config_path)
    ledger_rows = load_ledger(ledger_path)
    proposal = Proposal(
        id=proposal_id,
        base_ref=current_head(repo_root),
        title=title,
        hypothesis=hypothesis,
        track_requested=track_requested,
        allowed_paths=allowed_paths or ["."],
        edit_brief=edit_brief,
        train_command_key=train_command_key,
        budget_overrides=budget_overrides,
        comparison_group=comparison_group,
        rollback_notes=rollback_notes,
        planner_context={
            "created_at": utc_now_iso(),
            "agent_spec_path": str((repo_root / "AGENT_SPEC.md").resolve()),
            "ledger_path": str(ledger_path.resolve()),
            "recent_experiments": recent_ledger_context(ledger_rows),
        },
    )
    ensure_dir(output_path.parent)
    write_json(output_path, proposal.to_dict())
    return proposal


def _parse_budget_overrides(items: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Budget override must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        overrides[key] = value
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a proposal artifact for the research harness")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--config", default="research/config.toml", help="Harness config path")
    parser.add_argument("--ledger", default="research/experiments.jsonl", help="Ledger path")
    parser.add_argument("--output", required=True, help="Output proposal JSON path")
    parser.add_argument("--id", required=True, help="Experiment id")
    parser.add_argument("--title", required=True, help="Short experiment title")
    parser.add_argument("--hypothesis", required=True, help="Experiment hypothesis")
    parser.add_argument("--track-requested", default="record_10min_16mb", help="Requested track")
    parser.add_argument("--allowed-path", action="append", default=[], help="Allowed repo-relative path prefix")
    parser.add_argument("--edit-brief", required=True, help="Editor brief")
    parser.add_argument("--train-command-key", default="record_10min_16mb", help="Runner command key")
    parser.add_argument("--comparison-group", default="record_10min_16mb", help="Comparison group name")
    parser.add_argument("--rollback-notes", default="No explicit rollback notes.", help="Rollback notes")
    parser.add_argument("--budget-override", action="append", default=[], help="Budget override as KEY=VALUE")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    config_path = (repo_root / args.config).resolve()
    ledger_path = (repo_root / args.ledger).resolve()
    output_path = (repo_root / args.output).resolve()
    scaffold_proposal(
        repo_root,
        config_path=config_path,
        ledger_path=ledger_path,
        output_path=output_path,
        proposal_id=args.id,
        title=args.title,
        hypothesis=args.hypothesis,
        track_requested=args.track_requested,
        allowed_paths=args.allowed_path,
        edit_brief=args.edit_brief,
        train_command_key=args.train_command_key,
        comparison_group=args.comparison_group,
        rollback_notes=args.rollback_notes,
        budget_overrides=_parse_budget_overrides(args.budget_override),
    )
    print(output_path, flush=True)


if __name__ == "__main__":
    main()
