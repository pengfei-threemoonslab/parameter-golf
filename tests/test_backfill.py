from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness.backfill import backfill_records


class BackfillTests(unittest.TestCase):
    def test_backfill_populates_two_reference_runs(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "experiments.jsonl"
            results = backfill_records(
                root,
                config_path=root / "research/config.toml",
                policy_path=root / "AGENT_SPEC.md",
                ledger_path=ledger_path,
            )
            self.assertEqual(len(results), 2)
            rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual({row["experiment_id"] for row in rows}, {
                "2026-03-17_NaiveBaseline",
                "2026-03-18_Quasi10Bfrom50B_SP1024_9x512_KV4_4h_pgut3",
            })
            baseline = next(row for row in rows if row["experiment_id"] == "2026-03-17_NaiveBaseline")
            self.assertEqual(baseline["bytes_total"], 15863489)
            self.assertAlmostEqual(baseline["val_bpb_final"], 1.22436570)


if __name__ == "__main__":
    unittest.main()
