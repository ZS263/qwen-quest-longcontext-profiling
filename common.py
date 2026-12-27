"""Self-contained runtime, I/O, and HuggingFace model-loading utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Iterator

import numpy as np

DEFAULT_HF_IDS = {
    "Qwen2.5-1.5B-Instruct": "Qwen/Qwen2.5-1.5B-Instruct",
}


def resolve_model_source(name: str) -> tuple[str, bool]:
    """Resolve a model name to either a local cache directory or a HuggingFace Hub ID.

    Search order:
    1. Explicit path if ``name`` already points to an existing local directory.
    2. ``$QUEST_MODEL_DIR/<name>`` if set and present.
    3. ``$HF_HOME/stage2/<name>`` if ``HF_HOME`` is set and present.
    4. Default HuggingFace Hub repository ID (downloads automatically if needed).
    """
    direct = Path(name)
    if direct.is_dir():
        return str(direct), True

    for env_var, sub in (("QUEST_MODEL_DIR", ""), ("HF_HOME", "stage2")):
        base = os.environ.get(env_var)
        if base:
            candidate = Path(base) / sub / name if sub else Path(base) / name
            if candidate.is_dir():
                return str(candidate), True

    return DEFAULT_HF_IDS.get(name, name), False


def load_json(path: str | Path) -> Any:
    """Read a JSON file (tolerating optional UTF-8 BOM)."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump_json(path: str | Path, obj: Any) -> None:
    """Write a formatted UTF-8 JSON file without NaN/Inf."""
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def iter_jsonl(path: str | Path) -> Iterator[Any]:
    """Stream non-empty JSON Lines records."""
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl_record(handle: Any, record: Any) -> None:
    """Append one JSONL record and flush immediately."""
    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def percentiles(values: list[float] | np.ndarray) -> dict[str, float]:
    """Compute p50/p95/p99 latency percentiles."""
    return dict(zip(("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]).tolist()))


def save_markdown(path: str | Path, text: str) -> None:
    """Save normalized UTF-8 Markdown text."""
    Path(path).write_text(text.strip() + "\n", encoding="utf-8")


def init_runtime(seed: int = 42, num_threads: int = 4) -> None:
    """Log environment metadata and fix deterministic PyTorch seeds."""
    import torch
    import transformers

    device_info = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else "CPU"
    print(
        time.strftime("%F %T"),
        sys.executable,
        platform.platform(),
        torch.__version__,
        transformers.__version__,
        device_info,
        flush=True,
    )
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)


def load_causal_lm(name: str, device: str | None = None):
    """Load tokenizer and FP16/FP32 CausalLM with SDPA enabled."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if target_device.startswith("cuda") else torch.float32
    source, local_only = resolve_model_source(name)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    model = (
        AutoModelForCausalLM.from_pretrained(
            source,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=local_only,
        )
        .eval()
        .to(target_device)
    )
    return tokenizer, model


# Backward-compatible aliases
load = load_json
dump = dump_json
lines = iter_jsonl
put = write_jsonl_record
pct = percentiles
save_md = save_markdown
start = init_runtime
model = load_causal_lm

__all__ = [
    "DEFAULT_HF_IDS",
    "Path",
    "dump",
    "dump_json",
    "hashlib",
    "init_runtime",
    "iter_jsonl",
    "json",
    "lines",
    "load",
    "load_causal_lm",
    "load_json",
    "math",
    "model",
    "np",
    "os",
    "pct",
    "percentiles",
    "put",
    "resolve_model_source",
    "save_markdown",
    "save_md",
    "start",
    "statistics",
    "sys",
    "time",
    "write_jsonl_record",
]
