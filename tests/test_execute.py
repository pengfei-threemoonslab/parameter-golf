from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from harness.execute import execute_proposal
from harness.worktree import remove_worktree
from harness.utils import ensure_dir, write_json


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True, capture_output=True)


class ExecuteTests(unittest.TestCase):
    def test_execute_forces_non_record_and_rolls_back(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "repo"
            repo.mkdir()
            _init_repo(repo)
            (repo / "harness").mkdir()
            (repo / "tests").mkdir()
            (repo / "research/proposals").mkdir(parents=True)
            (repo / "data").mkdir()
            (repo / "train_gpt.py").write_text("print('trainer')\n", encoding="utf-8")
            (repo / "data/example.txt").write_text("seed\n", encoding="utf-8")
            (repo / "README.md").write_text("stub\n", encoding="utf-8")
            (repo / "AGENT_SPEC.md").write_text((root / "AGENT_SPEC.md").read_text(encoding="utf-8"), encoding="utf-8")
            (repo / "research/config.toml").write_text(
                textwrap.dedent(
                    f"""
                    planner_cmd = ""
                    editor_cmd = "{sys.executable} -c \\"from pathlib import Path; Path('{tmpdir}/edited').write_text('x'); Path('data/example.txt').write_text('changed\\\\n', encoding='utf-8')\\""
                    harness_check_cmd = "{sys.executable} -c \\"print('ok')\\""
                    worktree_root = "{tmpdir}/worktrees"
                    promotion_branch_prefix = "codex/research/"
                    min_promote_delta_bpb = 0.001

                    [runner_cmd]
                    record_10min_16mb = "{sys.executable} -c \\"print('val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path=/tmp/fineweb_1024_bpe.model'); print('train_loader:dataset:fineweb10B_sp1024 train_shards:1'); print('step:20/20 val_loss:2.0000 val_bpb:1.1111 train_time:100ms step_avg:5.0ms'); print('peak memory allocated: 10 MiB reserved: 12 MiB'); print('Total submission size int8+zlib: 123456 bytes'); print('final_int8_zlib_roundtrip val_loss:2.0000 val_bpb:1.1111 eval_time:7ms'); print('final_int8_zlib_roundtrip_exact val_loss:2.00000000 val_bpb:1.11110000')\\""
                    non_record_16mb = "{sys.executable} -c \\"print('val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path=/tmp/fineweb_1024_bpe.model'); print('train_loader:dataset:fineweb10B_sp1024 train_shards:1'); print('step:20/20 val_loss:2.0000 val_bpb:1.1111 train_time:100ms step_avg:5.0ms'); print('peak memory allocated: 10 MiB reserved: 12 MiB'); print('Total submission size int8+zlib: 123456 bytes'); print('final_int8_zlib_roundtrip val_loss:2.0000 val_bpb:1.1111 eval_time:7ms'); print('final_int8_zlib_roundtrip_exact val_loss:2.00000000 val_bpb:1.11110000')\\""
                    local_smoke = "{sys.executable} -c \\"print('smoke')\\""
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
            proposal_path = repo / "research/proposals/test.json"
            write_json(
                proposal_path,
                {
                    "id": "test_execute",
                    "base_ref": subprocess.run(
                        ["git", "rev-parse", "HEAD"],
                        cwd=repo,
                        check=True,
                        text=True,
                        capture_output=True,
                    ).stdout.strip(),
                    "title": "Test",
                    "hypothesis": "Changing non-trainer files should force non-record.",
                    "track_requested": "record_10min_16mb",
                    "allowed_paths": ["."],
                    "edit_brief": "Touch data/example.txt.",
                    "train_command_key": "record_10min_16mb",
                    "budget_overrides": {},
                    "comparison_group": "record_10min_16mb",
                    "rollback_notes": "Synthetic rollback.",
                },
            )
            result = execute_proposal(
                repo,
                config_path=repo / "research/config.toml",
                policy_path=repo / "AGENT_SPEC.md",
                ledger_path=repo / "research/experiments.jsonl",
                proposal_path=proposal_path,
            )
            self.assertEqual(result.track_effective, "non_record_16mb")
            self.assertEqual(result.decision, "promote")
            run_result = json.loads((repo / "research/runs/test_execute/result.json").read_text(encoding="utf-8"))
            self.assertEqual(run_result["track_effective"], "non_record_16mb")
            worktree_ledger = Path(result.worktree_path) / "research/experiments.jsonl"
            self.assertTrue(worktree_ledger.exists())
            ledger_text = worktree_ledger.read_text(encoding="utf-8")
            self.assertIn('"experiment_id": "test_execute"', ledger_text)

    def test_remove_worktree_raises_when_git_cleanup_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            with mock.patch("harness.worktree.run_shell") as run_shell:
                run_shell.return_value.returncode = 1
                run_shell.return_value.stdout = ""
                run_shell.return_value.stderr = "cleanup failed"
                with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                    remove_worktree(repo, worktree_path=repo / "wt", branch="codex/research/test", keep_branch=False)


if __name__ == "__main__":
    unittest.main()
