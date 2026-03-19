# Research Harness

This directory holds the repo-local system of record for the autonomous research loop.

## Files

- `config.toml`: execution plumbing for planner, editor, runner, and harness-check commands.
- `experiments.jsonl`: append-only experiment ledger.
- `proposals/`: proposal artifacts consumed by `python3 -m harness.execute`.
- `runs/`: parsed run artifacts, summaries, and copied proposal/result bundles.

## Command Templates

`research/config.toml` supports these placeholders:

- `{repo_root}`
- `{worktree}`
- `{run_dir}`
- `{proposal_path}`
- `{agent_spec_path}`
- `{config_path}`
- `{experiment_id}`
- `{branch}`
- `{base_ref}`
- `{budget_env}`

## Typical Flow

1. Backfill historical baselines:

   ```bash
   python3 -m harness.backfill
   ```

2. Scaffold a proposal artifact:

   ```bash
   python3 -m harness.plan \
     --output research/proposals/my_experiment.json \
     --id my_experiment \
     --title "My experiment" \
     --hypothesis "Why this should improve quality per byte." \
     --edit-brief "Describe the intended code change." \
     --train-command-key record_10min_16mb \
     --comparison-group record_10min_16mb
   ```

3. Execute the proposal with configured editor and runner commands:

   ```bash
   python3 -m harness.execute --proposal research/proposals/my_experiment.json
   ```

Use `--skip-editor` for no-op dry runs or executor tests.
