from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.parser import parse_train_log_file, parse_train_log_text


class ParserTests(unittest.TestCase):
    def test_parse_baseline_record_log(self) -> None:
        root = Path(__file__).resolve().parents[1]
        log_path = root / "records/track_10min_16mb/2026-03-17_NaiveBaseline/train.log"
        parsed = parse_train_log_file(log_path)
        self.assertEqual(parsed.dataset, "fineweb10B_sp1024")
        self.assertEqual(Path(parsed.tokenizer_path or "").name, "fineweb_1024_bpe.model")
        self.assertAlmostEqual(parsed.val_bpb_final or 0.0, 1.22436570)
        self.assertAlmostEqual(parsed.val_bpb_prequant or 0.0, 1.2172, places=4)
        self.assertEqual(parsed.bytes_total, 15863489)
        self.assertEqual(parsed.stop_reason, "wallclock_cap")
        self.assertEqual(parsed.train_time_ms, 600038)

    def test_parse_non_record_log_uses_last_runtime_matches(self) -> None:
        root = Path(__file__).resolve().parents[1]
        log_path = root / "records/track_non_record_16mb/2026-03-18_Quasi10Bfrom50B_SP1024_9x512_KV4_4h_pgut3/train.log"
        parsed = parse_train_log_file(log_path)
        self.assertEqual(parsed.dataset, "fineweb10B_sp1024")
        self.assertAlmostEqual(parsed.val_bpb_final or 0.0, 1.20737944)
        self.assertEqual(parsed.bytes_total, 15810161)
        self.assertEqual(parsed.train_time_ms, 14400039)

    def test_missing_final_metric_stays_none(self) -> None:
        log_text = "\n".join(
            [
                "val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path=/tmp/test.model",
                "train_loader:dataset:fineweb10B_sp1024 train_shards:1",
                "step:20/100 val_loss:2.0000 val_bpb:1.1111 train_time:1200ms step_avg:60.0ms",
                "Total submission size int8+zlib: 12345678 bytes",
            ]
        )
        parsed = parse_train_log_text(log_text)
        self.assertIsNone(parsed.val_bpb_final)
        self.assertEqual(parsed.val_bpb_prequant, 1.1111)

    def test_parser_handles_temp_file(self) -> None:
        log_text = "\n".join(
            [
                "val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path=/tmp/model.model",
                "train_loader:dataset:toy train_shards:1",
                "peak memory allocated: 12 MiB reserved: 24 MiB",
                "Total submission size int8+zlib: 42 bytes",
                "final_int8_zlib_roundtrip val_loss:1.0000 val_bpb:2.0000 eval_time:123ms",
                "final_int8_zlib_roundtrip_exact val_loss:1.00000000 val_bpb:2.00000000",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "train.log"
            log_path.write_text(log_text, encoding="utf-8")
            parsed = parse_train_log_file(log_path)
        self.assertEqual(parsed.bytes_total, 42)
        self.assertEqual(parsed.eval_time_ms, 123)
        self.assertEqual(parsed.peak_memory_allocated_mib, 12)


if __name__ == "__main__":
    unittest.main()
