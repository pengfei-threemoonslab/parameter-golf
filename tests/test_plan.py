from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from harness.plan import scaffold_proposal
from harness.utils import read_json


class PlanTests(unittest.TestCase):
    def test_scaffold_proposal_writes_context_and_required_fields(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
            (repo / "AGENT_SPEC.md").write_text((root / "AGENT_SPEC.md").read_text(encoding="utf-8"), encoding="utf-8")
            (repo / "research").mkdir()
            (repo / "research/config.toml").write_text((root / "research/config.toml").read_text(encoding="utf-8"), encoding="utf-8")
            (repo / "research/experiments.jsonl").write_text("", encoding="utf-8")
            (repo / "README.md").write_text("stub\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
            output_path = repo / "research/proposals/test_plan.json"
            scaffold_proposal(
                repo,
                config_path=repo / "research/config.toml",
                ledger_path=repo / "research/experiments.jsonl",
                output_path=output_path,
                proposal_id="test_plan",
                title="Test Plan",
                hypothesis="Scaffolding should produce a valid proposal.",
                track_requested="record_10min_16mb",
                allowed_paths=["train_gpt.py"],
                edit_brief="Touch only the trainer.",
                train_command_key="record_10min_16mb",
                comparison_group="record_10min_16mb",
                rollback_notes="Synthetic test.",
                budget_overrides={"ITERATIONS": "1"},
            )
            payload = read_json(output_path)
            self.assertEqual(payload["id"], "test_plan")
            self.assertEqual(payload["train_command_key"], "record_10min_16mb")
            self.assertEqual(payload["allowed_paths"], ["train_gpt.py"])
            self.assertIn("recent_experiments", payload["planner_context"])


if __name__ == "__main__":
    unittest.main()
