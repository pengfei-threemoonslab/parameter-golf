# Autonomous Research Harness Policy

This file is the machine-facing policy for the Parameter Golf autonomous research loop.
Execution plumbing lives in `research/config.toml`, but promotion thresholds, hard
constraints, and forbidden edit zones are controlled here and treated as authoritative.

```toml
[policy]
objective_metric = "final_int8_zlib_roundtrip_exact.val_bpb"
bytes_cap = 16000000
min_promote_delta_bpb = 0.001
wallclock_tolerance_ms = 1000
promotion_branch_prefix = "codex/research/"
forbidden_path_prefixes = ["records/"]
leaderboard_record_allowlist = ["train_gpt.py"]
harness_guard_prefixes = ["harness/", "tests/", "AGENT_SPEC.md", "research/config.toml"]

[track.record_10min_16mb]
max_wallclock_ms = 600000
authoritative = true
require_final_roundtrip = true
require_bytes = true

[track.non_record_16mb]
max_wallclock_ms = 0
authoritative = true
require_final_roundtrip = true
require_bytes = true

[track.local_smoke]
max_wallclock_ms = 0
authoritative = false
require_final_roundtrip = false
require_bytes = false
```

## Objective

Minimize the final `final_int8_zlib_roundtrip_exact val_bpb` reported by `train_gpt.py`.

## Invariants

- Use the official validation split and the trainer's own roundtrip path as the only
  authoritative score source for CUDA tracks.
- Never mutate historical `records/` entries from the harness.
- Do not introduce hidden evaluation logic outside the trainer.
- Treat `train_gpt_mlx.py` as a local smoke path only, never as a promotion comparator
  for leaderboard or non-record CUDA results.

## Promotion Rules

- A run is promotable only if all hard constraints pass.
- Compare against the best prior passing run in the same `comparison_group`,
  `track_effective`, dataset, and tokenizer family.
- Promote only when `val_bpb_final` improves by at least `min_promote_delta_bpb`.
- Break ties with lower total bytes, then lower training wallclock.

## Track Rules

- `record_10min_16mb` remains leaderboard-eligible only when the diff stays inside
  `train_gpt.py`.
- Any broader code, data, or tokenizer change is automatically classified as
  `non_record_16mb`.
