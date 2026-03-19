from __future__ import annotations

import argparse
from pathlib import Path

from .compare import evaluate_constraints
from .config import load_config, load_policy
from .ledger import append_ledger_row, ledger_ids
from .models import RunResult
from .parser import parse_train_log_file
from .utils import ensure_dir, read_json, utc_now_iso, write_json


def build_summary(result: RunResult) -> str:
    lines = [
        f"# {result.experiment_id}",
        "",
        f"- Source: `{result.source}`",
        f"- Track: `{result.track_effective}`",
        f"- Decision: `{result.decision}`",
        f"- Final val_bpb: `{result.val_bpb_final}`",
        f"- Total bytes: `{result.bytes_total}`",
        f"- Train time ms: `{result.train_time_ms}`",
        f"- Stop reason: `{result.stop_reason}`",
    ]
    return "\n".join(lines) + "\n"


def normalize_track_name(track_dir_name: str) -> str:
    if track_dir_name == "10min_16mb":
        return "record_10min_16mb"
    return track_dir_name


def backfill_records(repo_root: Path, *, config_path: Path, policy_path: Path, ledger_path: Path, force: bool = False) -> list[RunResult]:
    config = load_config(config_path)
    policy = load_policy(policy_path, config)
    existing_ids = set() if force else ledger_ids(ledger_path)
    results: list[RunResult] = []
    for log_path in sorted(repo_root.glob("records/track_*/*/train.log")):
        run_dir_name = log_path.parent.name
        if run_dir_name in existing_ids:
            continue
        track = normalize_track_name(log_path.parent.parent.name.removeprefix("track_"))
        track_effective = track
        parsed = parse_train_log_file(log_path)
        submission_path = log_path.parent / "submission.json"
        submission = read_json(submission_path) if submission_path.exists() else {}
        run_dir = ensure_dir(repo_root / "research" / "runs" / run_dir_name)
        result_path = run_dir / "result.json"
        summary_path = run_dir / "summary.md"
        proposal_stub = run_dir / "proposal.json"
        if not proposal_stub.exists():
            write_json(
                proposal_stub,
                {
                    "id": run_dir_name,
                    "base_ref": "backfilled-record",
                    "title": submission.get("name") or run_dir_name,
                    "hypothesis": "Backfilled historical reference run.",
                    "track_requested": track_effective,
                    "allowed_paths": ["records/"],
                    "edit_brief": "Historical record import.",
                    "train_command_key": track_effective,
                    "budget_overrides": {},
                    "comparison_group": track_effective,
                    "rollback_notes": "Historical backfill.",
                    "planner_context": {
                        "backfilled_at": utc_now_iso(),
                        "source_log": str(log_path),
                    },
                },
            )
        constraints_passed, failures = evaluate_constraints(parsed, track_effective, policy, 0)
        result = RunResult(
            experiment_id=run_dir_name,
            base_ref="backfilled-record",
            branch=None,
            worktree_path=None,
            track_requested=track_effective,
            track_effective=track_effective,
            comparison_group=track_effective,
            dataset=parsed.dataset,
            tokenizer=Path(parsed.tokenizer_path).name if parsed.tokenizer_path else None,
            files_touched=[],
            proposal_path=str(proposal_stub),
            result_path=str(result_path),
            train_log_path=str(log_path),
            patch_path=None,
            summary_path=str(summary_path),
            val_bpb_final=parsed.val_bpb_final,
            val_bpb_prequant=parsed.val_bpb_prequant,
            bytes_total=parsed.bytes_total,
            train_time_ms=parsed.train_time_ms,
            eval_time_ms=parsed.eval_time_ms,
            stop_reason=parsed.stop_reason,
            decision="promote" if constraints_passed else "rollback",
            baseline_compared_against=None,
            comparator_val_bpb=None,
            constraints_passed=constraints_passed,
            exit_code=0,
            failure_reasons=failures,
            source="backfill",
            notes=[
                f"submission_name={submission.get('name') or ''}",
                f"submission_val_bpb={submission.get('val_bpb')}",
                f"submission_bytes_total={submission.get('bytes_total')}",
            ],
        )
        write_json(result_path, result.to_dict())
        summary_path.write_text(build_summary(result), encoding="utf-8")
        append_ledger_row(ledger_path, result)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill historical records into the research ledger")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--config", default="research/config.toml", help="Harness config path")
    parser.add_argument("--policy", default="AGENT_SPEC.md", help="Agent policy path")
    parser.add_argument("--ledger", default="research/experiments.jsonl", help="Ledger path")
    parser.add_argument("--force", action="store_true", help="Re-add even if the experiment id already exists")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    config_path = (repo_root / args.config).resolve()
    policy_path = (repo_root / args.policy).resolve()
    ledger_path = (repo_root / args.ledger).resolve()
    ensure_dir(ledger_path.parent)
    backfilled = backfill_records(
        repo_root,
        config_path=config_path,
        policy_path=policy_path,
        ledger_path=ledger_path,
        force=args.force,
    )
    print(f"backfilled:{len(backfilled)}", flush=True)


if __name__ == "__main__":
    main()
