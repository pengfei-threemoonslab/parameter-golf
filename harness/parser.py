from __future__ import annotations

import re
from pathlib import Path

from .models import ParsedTrainLog

_FLOAT = r"[-+]?\d+(?:\.\d+)?"
_INT = r"\d+"


def _last_match(pattern: str, text: str) -> re.Match[str] | None:
    match = None
    for candidate in re.finditer(pattern, text, re.MULTILINE):
        match = candidate
    return match


def parse_train_log_text(text: str, *, log_path: Path | None = None) -> ParsedTrainLog:
    dataset_match = _last_match(r"train_loader:dataset:(\S+)\s+train_shards:(\d+)", text)
    tokenizer_match = _last_match(r"val_bpb:enabled tokenizer_kind=\S+\s+tokenizer_path=(.+)", text)
    prequant_match = _last_match(
        rf"step:(\d+)/(\d+)\s+val_loss:({_FLOAT})\s+val_bpb:({_FLOAT})\s+train_time:({_INT})ms",
        text,
    )
    stop_match = _last_match(r"stopping_early:\s+(\S+)\s+train_time:(\d+)ms\s+step:(\d+)/(\d+)", text)
    peak_match = _last_match(r"peak memory allocated:\s+(\d+)\s+MiB\s+reserved:\s+(\d+)\s+MiB", text)
    bytes_match = _last_match(r"Total submission size int8\+zlib:\s+(\d+)\s+bytes", text)
    exact_match = _last_match(
        rf"final_int8_zlib_roundtrip_exact\s+val_loss:({_FLOAT})\s+val_bpb:({_FLOAT})",
        text,
    )
    eval_match = _last_match(
        rf"final_int8_zlib_roundtrip\s+val_loss:({_FLOAT})\s+val_bpb:({_FLOAT})\s+eval_time:({_INT})ms",
        text,
    )
    final_step = None
    final_step_total = None
    if stop_match is not None:
        final_step = int(stop_match.group(3))
        final_step_total = int(stop_match.group(4))
    elif prequant_match is not None:
        final_step = int(prequant_match.group(1))
        final_step_total = int(prequant_match.group(2))
    return ParsedTrainLog(
        dataset=None if dataset_match is None else dataset_match.group(1),
        tokenizer_path=None if tokenizer_match is None else tokenizer_match.group(1).strip(),
        val_loss_final=None if exact_match is None else float(exact_match.group(1)),
        val_bpb_final=None if exact_match is None else float(exact_match.group(2)),
        val_loss_prequant=None if prequant_match is None else float(prequant_match.group(3)),
        val_bpb_prequant=None if prequant_match is None else float(prequant_match.group(4)),
        bytes_total=None if bytes_match is None else int(bytes_match.group(1)),
        train_time_ms=(
            int(stop_match.group(2))
            if stop_match is not None
            else (int(prequant_match.group(5)) if prequant_match is not None else None)
        ),
        eval_time_ms=None if eval_match is None else int(eval_match.group(3)),
        stop_reason=None if stop_match is None else stop_match.group(1),
        peak_memory_allocated_mib=None if peak_match is None else int(peak_match.group(1)),
        peak_memory_reserved_mib=None if peak_match is None else int(peak_match.group(2)),
        final_step=final_step,
        final_step_total=final_step_total,
        raw_log_path=None if log_path is None else str(log_path),
    )


def parse_train_log_file(path: Path) -> ParsedTrainLog:
    return parse_train_log_text(path.read_text(encoding="utf-8"), log_path=path)

