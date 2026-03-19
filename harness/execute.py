from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from .compare import (
    choose_comparator,
    classify_effective_track,
    evaluate_constraints,
    should_promote,
    touches_forbidden_paths,
    touches_harness_guard,
    validate_allowed_paths,
)
from .config import load_config, load_policy, load_proposal
from .ledger import append_ledger_row, load_ledger
from .models import Proposal, RunResult
from .parser import parse_train_log_file
from .utils import budget_overrides_to_env, ensure_dir, run_shell, utc_now_iso, write_json, write_jsonl
from .worktree import capture_patch, commit_all, copy_into_worktree, create_worktree, list_changed_files, remove_worktree


def _template_values(
    *,
    repo_root: Path,
    worktree_path: Path,
    run_dir: Path,
    proposal_path: Path,
    policy_path: Path,
    config_path: Path,
    proposal: Proposal,
    branch: str,
) -> dict[str, str]:
    return {
        "repo_root": str(repo_root),
        "worktree": str(worktree_path),
        "run_dir": str(run_dir),
        "proposal_path": str(proposal_path),
        "agent_spec_path": str(policy_path),
        "config_path": str(config_path),
        "experiment_id": proposal.id,
        "branch": branch,
        "base_ref": proposal.base_ref,
        "budget_env": budget_overrides_to_env(proposal.budget_overrides),
        "title": proposal.title,
        "comparison_group": proposal.comparison_group,
        "created_at": utc_now_iso(),
    }


def _materialize_command(template: str, values: dict[str, str]) -> str:
    return template.format_map(values)


def _write_summary(path: Path, result: RunResult) -> None:
    lines = [
        f"# {result.experiment_id}",
        "",
        f"- Decision: `{result.decision}`",
        f"- Requested track: `{result.track_requested}`",
        f"- Effective track: `{result.track_effective}`",
        f"- Final val_bpb: `{result.val_bpb_final}`",
        f"- Pre-quant val_bpb: `{result.val_bpb_prequant}`",
        f"- Total bytes: `{result.bytes_total}`",
        f"- Train time ms: `{result.train_time_ms}`",
        f"- Eval time ms: `{result.eval_time_ms}`",
        f"- Stop reason: `{result.stop_reason}`",
        f"- Baseline compared against: `{result.baseline_compared_against}`",
        f"- Files touched: `{', '.join(result.files_touched)}`",
    ]
    if result.failure_reasons:
        lines.append(f"- Failure reasons: `{'; '.join(result.failure_reasons)}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _persist_local_run_artifacts(result: RunResult, *, result_path: Path, summary_path: Path) -> None:
    write_json(result_path, result.to_dict())
    _write_summary(summary_path, result)


def _write_worktree_ledger_snapshot(
    *,
    repo_root: Path,
    worktree_path: Path,
    ledger_path: Path,
    ledger_rows: list[dict[str, Any]],
    result: RunResult,
) -> None:
    worktree_ledger_path = worktree_path / ledger_path.resolve().relative_to(repo_root.resolve())
    ensure_dir(worktree_ledger_path.parent)
    write_jsonl(worktree_ledger_path, [*ledger_rows, result.to_dict()])


def _build_result(
    *,
    proposal: Proposal,
    parsed: Any,
    run_dir: Path,
    proposal_path: Path,
    track_effective: str,
    files_touched: list[str],
    branch: str,
    worktree_path: Path,
    comparator: dict[str, Any] | None,
    constraints_passed: bool,
    failure_reasons: list[str],
    decision: str,
    exit_code: int | None,
    patch_path: Path | None,
    summary_path: Path,
    result_path: Path,
    train_log_path: Path,
) -> RunResult:
    return RunResult(
        experiment_id=proposal.id,
        base_ref=proposal.base_ref,
        branch=branch,
        worktree_path=str(worktree_path),
        track_requested=proposal.track_requested,
        track_effective=track_effective,
        comparison_group=proposal.comparison_group,
        dataset=parsed.dataset if parsed is not None else None,
        tokenizer=Path(parsed.tokenizer_path).name if parsed and parsed.tokenizer_path else None,
        files_touched=files_touched,
        proposal_path=str(proposal_path),
        result_path=str(result_path),
        train_log_path=str(train_log_path),
        patch_path=None if patch_path is None else str(patch_path),
        summary_path=str(summary_path),
        val_bpb_final=None if parsed is None else parsed.val_bpb_final,
        val_bpb_prequant=None if parsed is None else parsed.val_bpb_prequant,
        bytes_total=None if parsed is None else parsed.bytes_total,
        train_time_ms=None if parsed is None else parsed.train_time_ms,
        eval_time_ms=None if parsed is None else parsed.eval_time_ms,
        stop_reason=None if parsed is None else parsed.stop_reason,
        decision=decision,
        baseline_compared_against=None if comparator is None else str(comparator.get("experiment_id")),
        comparator_val_bpb=None if comparator is None else comparator.get("val_bpb_final"),
        constraints_passed=constraints_passed,
        exit_code=exit_code,
        failure_reasons=failure_reasons,
        source="execute",
        notes=[
            f"title={proposal.title}",
            f"hypothesis={proposal.hypothesis}",
        ],
    )


def execute_proposal(
    repo_root: Path,
    *,
    config_path: Path,
    policy_path: Path,
    ledger_path: Path,
    proposal_path: Path,
    skip_editor: bool = False,
) -> RunResult:
    config = load_config(config_path)
    proposal = load_proposal(proposal_path)
    policy = load_policy(policy_path, config)
    if not skip_editor and not config.editor_cmd:
        raise RuntimeError("research/config.toml must define editor_cmd or execute with --skip-editor")
    if proposal.preflight_command_key and proposal.preflight_command_key not in config.runner_cmd:
        raise RuntimeError(f"Unknown preflight command key: {proposal.preflight_command_key}")
    if proposal.train_command_key not in config.runner_cmd:
        raise RuntimeError(f"Unknown runner command key: {proposal.train_command_key}")

    run_dir = ensure_dir(repo_root / "research" / "runs" / proposal.id)
    proposal_copy_path = run_dir / "proposal.json"
    if proposal_path.resolve() != proposal_copy_path.resolve():
        shutil.copy2(proposal_path, proposal_copy_path)
    result_path = run_dir / "result.json"
    summary_path = run_dir / "summary.md"
    train_log_path = run_dir / "train.log"
    patch_path = run_dir / "diff.patch"
    worktree_path, branch = create_worktree(
        repo_root,
        base_ref=proposal.base_ref,
        worktree_root=config.worktree_root,
        experiment_id=proposal.id,
        branch_prefix=policy.promotion_branch_prefix,
    )
    preserve_worktree = False
    try:
        values = _template_values(
            repo_root=repo_root,
            worktree_path=worktree_path,
            run_dir=run_dir,
            proposal_path=proposal_copy_path,
            policy_path=policy_path,
            config_path=config_path,
            proposal=proposal,
            branch=branch,
        )

        if not skip_editor:
            editor_proc = run_shell(_materialize_command(config.editor_cmd, values), cwd=worktree_path)
            (run_dir / "editor.stdout.log").write_text(editor_proc.stdout, encoding="utf-8")
            (run_dir / "editor.stderr.log").write_text(editor_proc.stderr, encoding="utf-8")
            if editor_proc.returncode != 0:
                parsed = None
                result = _build_result(
                    proposal=proposal,
                    parsed=parsed,
                    run_dir=run_dir,
                    proposal_path=proposal_copy_path,
                    track_effective=proposal.track_requested,
                    files_touched=[],
                    branch=branch,
                    worktree_path=worktree_path,
                    comparator=None,
                    constraints_passed=False,
                    failure_reasons=[f"editor_cmd failed with status {editor_proc.returncode}"],
                    decision="rollback",
                    exit_code=editor_proc.returncode,
                    patch_path=None,
                    summary_path=summary_path,
                    result_path=result_path,
                    train_log_path=train_log_path,
                )
                _persist_local_run_artifacts(result, result_path=result_path, summary_path=summary_path)
                remove_worktree(repo_root, worktree_path=worktree_path, branch=branch, keep_branch=False)
                append_ledger_row(ledger_path, result)
                return result

        files_touched = list_changed_files(worktree_path, repo_root)
        disallowed = validate_allowed_paths(files_touched, proposal.allowed_paths)
        forbidden = touches_forbidden_paths(files_touched, policy)
        if disallowed or forbidden:
            failures = []
            if disallowed:
                failures.append(f"changed files escaped allowed_paths: {', '.join(disallowed)}")
            if forbidden:
                failures.append(f"changed forbidden paths: {', '.join(forbidden)}")
            result = _build_result(
                proposal=proposal,
                parsed=None,
                run_dir=run_dir,
                proposal_path=proposal_copy_path,
                track_effective=proposal.track_requested,
                files_touched=files_touched,
                branch=branch,
                worktree_path=worktree_path,
                comparator=None,
                constraints_passed=False,
                failure_reasons=failures,
                decision="rollback",
                exit_code=None,
                patch_path=None,
                summary_path=summary_path,
                result_path=result_path,
                train_log_path=train_log_path,
            )
            _persist_local_run_artifacts(result, result_path=result_path, summary_path=summary_path)
            remove_worktree(repo_root, worktree_path=worktree_path, branch=branch, keep_branch=False)
            append_ledger_row(ledger_path, result)
            return result

        track_effective = classify_effective_track(proposal.track_requested, files_touched, policy)
        if touches_harness_guard(files_touched, policy):
            guard_proc = run_shell(_materialize_command(config.harness_check_cmd, values), cwd=worktree_path)
            (run_dir / "harness_check.stdout.log").write_text(guard_proc.stdout, encoding="utf-8")
            (run_dir / "harness_check.stderr.log").write_text(guard_proc.stderr, encoding="utf-8")
            if guard_proc.returncode != 0:
                result = _build_result(
                    proposal=proposal,
                    parsed=None,
                    run_dir=run_dir,
                    proposal_path=proposal_copy_path,
                    track_effective=track_effective,
                    files_touched=files_touched,
                    branch=branch,
                    worktree_path=worktree_path,
                    comparator=None,
                    constraints_passed=False,
                    failure_reasons=[f"harness_check_cmd failed with status {guard_proc.returncode}"],
                    decision="rollback",
                    exit_code=guard_proc.returncode,
                    patch_path=None,
                    summary_path=summary_path,
                    result_path=result_path,
                    train_log_path=train_log_path,
                )
                _persist_local_run_artifacts(result, result_path=result_path, summary_path=summary_path)
                remove_worktree(repo_root, worktree_path=worktree_path, branch=branch, keep_branch=False)
                append_ledger_row(ledger_path, result)
                return result
            policy = load_policy(worktree_path / "AGENT_SPEC.md", config)

        patch_path.write_text(capture_patch(worktree_path, repo_root), encoding="utf-8")
        if proposal.preflight_command_key:
            preflight = config.runner_cmd[proposal.preflight_command_key]
            preflight_proc = run_shell(_materialize_command(preflight, values), cwd=worktree_path)
            (run_dir / "preflight.stdout.log").write_text(preflight_proc.stdout, encoding="utf-8")
            (run_dir / "preflight.stderr.log").write_text(preflight_proc.stderr, encoding="utf-8")
            if preflight_proc.returncode != 0:
                result = _build_result(
                    proposal=proposal,
                    parsed=None,
                    run_dir=run_dir,
                    proposal_path=proposal_copy_path,
                    track_effective=track_effective,
                    files_touched=files_touched,
                    branch=branch,
                    worktree_path=worktree_path,
                    comparator=None,
                    constraints_passed=False,
                    failure_reasons=[f"preflight {proposal.preflight_command_key} failed with status {preflight_proc.returncode}"],
                    decision="rollback",
                    exit_code=preflight_proc.returncode,
                    patch_path=patch_path,
                    summary_path=summary_path,
                    result_path=result_path,
                    train_log_path=train_log_path,
                )
                _persist_local_run_artifacts(result, result_path=result_path, summary_path=summary_path)
                remove_worktree(repo_root, worktree_path=worktree_path, branch=branch, keep_branch=False)
                append_ledger_row(ledger_path, result)
                return result

        runner_template = config.runner_cmd[proposal.train_command_key]
        runner_proc = run_shell(_materialize_command(runner_template, values), cwd=worktree_path)
        train_log_path.write_text(runner_proc.stdout + runner_proc.stderr, encoding="utf-8")
        parsed = parse_train_log_file(train_log_path)
        constraints_passed, failures = evaluate_constraints(parsed, track_effective, policy, runner_proc.returncode)
        ledger_rows = load_ledger(ledger_path)
        comparator = choose_comparator(
            ledger_rows,
            comparison_group=proposal.comparison_group,
            track_effective=track_effective,
            dataset=parsed.dataset,
            tokenizer=Path(parsed.tokenizer_path).name if parsed.tokenizer_path else None,
            exclude_id=proposal.id,
        )
        promote, compared_id = should_promote(
            _build_result(
                proposal=proposal,
                parsed=parsed,
                run_dir=run_dir,
                proposal_path=proposal_copy_path,
                track_effective=track_effective,
                files_touched=files_touched,
                branch=branch,
                worktree_path=worktree_path,
                comparator=comparator,
                constraints_passed=constraints_passed,
                failure_reasons=failures,
                decision="promote",
                exit_code=runner_proc.returncode,
                patch_path=patch_path,
                summary_path=summary_path,
                result_path=result_path,
                train_log_path=train_log_path,
            ),
            comparator,
            min_promote_delta_bpb=policy.min_promote_delta_bpb,
        )
        decision = "promote" if promote else "rollback"
        result = _build_result(
            proposal=proposal,
            parsed=parsed,
            run_dir=run_dir,
            proposal_path=proposal_copy_path,
            track_effective=track_effective,
            files_touched=files_touched,
            branch=branch,
            worktree_path=worktree_path,
            comparator=comparator if compared_id is not None else comparator,
            constraints_passed=constraints_passed,
            failure_reasons=failures,
            decision=decision,
            exit_code=runner_proc.returncode,
            patch_path=patch_path,
            summary_path=summary_path,
            result_path=result_path,
            train_log_path=train_log_path,
        )
        _persist_local_run_artifacts(result, result_path=result_path, summary_path=summary_path)
        if decision == "promote":
            copy_into_worktree(run_dir, worktree_path, repo_root)
            _write_worktree_ledger_snapshot(
                repo_root=repo_root,
                worktree_path=worktree_path,
                ledger_path=ledger_path,
                ledger_rows=ledger_rows,
                result=result,
            )
            commit_all(worktree_path, repo_root, message=f"Promote experiment {proposal.id}")
            preserve_worktree = True
            append_ledger_row(ledger_path, result)
        else:
            remove_worktree(repo_root, worktree_path=worktree_path, branch=branch, keep_branch=False)
            append_ledger_row(ledger_path, result)
        return result
    except Exception:
        if not preserve_worktree and worktree_path.exists():
            try:
                remove_worktree(repo_root, worktree_path=worktree_path, branch=branch, keep_branch=False)
            except Exception:
                pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a proposal in an isolated worktree")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--config", default="research/config.toml", help="Harness config path")
    parser.add_argument("--policy", default="AGENT_SPEC.md", help="Agent policy path")
    parser.add_argument("--ledger", default="research/experiments.jsonl", help="Ledger path")
    parser.add_argument("--proposal", required=True, help="Proposal JSON path")
    parser.add_argument("--skip-editor", action="store_true", help="Skip editor command execution")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    result = execute_proposal(
        repo_root,
        config_path=(repo_root / args.config).resolve(),
        policy_path=(repo_root / args.policy).resolve(),
        ledger_path=(repo_root / args.ledger).resolve(),
        proposal_path=(repo_root / args.proposal).resolve(),
        skip_editor=args.skip_editor,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
