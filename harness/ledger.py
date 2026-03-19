from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import RunResult
from .utils import append_jsonl, read_jsonl


def load_ledger(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def append_ledger_row(path: Path, row: RunResult | dict[str, Any]) -> None:
    payload = row.to_dict() if isinstance(row, RunResult) else row
    append_jsonl(path, payload)


def ledger_ids(path: Path) -> set[str]:
    return {str(row.get("experiment_id")) for row in load_ledger(path)}

