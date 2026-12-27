"""LongBench sample curation (unclipped 1500-3500 token prompts for qasper & multifieldqa_zh)."""

from __future__ import annotations

from pathlib import Path
import random
import zipfile

import numpy as np

from common import dump_json, json, load_json, resolve_model_source

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "Qwen2.5-1.5B-Instruct"


def records(task: str, root: Path = ROOT) -> list[dict]:
    """Load raw LongBench task records from ``raw/data.zip``."""
    with zipfile.ZipFile(root / "raw" / "data.zip") as zf:
        return [json.loads(line) for line in zf.open(f"data/{task}.jsonl")]


def format_prompt(tokenizer, record: dict, root: Path = ROOT) -> str:
    """Apply the official LongBench prompt template wrapped in Qwen chat template."""
    template = load_json(root / "raw" / "dataset2prompt.json")[record["dataset"]]
    text = template.format(**record)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def freeze(root: Path = ROOT, seed: int = 20261222) -> dict:
    """Deterministically sample 20 unclipped prompts per task and persist ``selection.json``."""
    from transformers import AutoTokenizer

    source, local_only = resolve_model_source(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    selection: dict[str, dict] = {}
    for task in ("qasper", "multifieldqa_zh"):
        rows = records(task, root=root)
        lengths = {
            r["_id"]: len(tokenizer.encode(format_prompt(tokenizer, r, root=root), add_special_tokens=False))
            for r in rows
        }
        print(task, len(lengths), np.percentile(list(lengths.values()), [0, 10, 25, 50, 100]))
        chosen_hi = 8192
        eligible: list[str] = []
        for hi in (3500, 4096, 4608, 5120, 6144, 7168, 8192):
            eligible = [k for k, v in lengths.items() if 1500 <= v <= hi]
            chosen_hi = hi
            if len(eligible) >= 20:
                break
        print(chosen_hi, len(eligible))
        random.Random(seed).shuffle(eligible)
        selection[task] = {
            "total": len(rows),
            "eligible": len(eligible),
            "eligible_rate": len(eligible) / len(rows),
            "selected_rate": len(eligible[:20]) / len(rows),
            "bounds": [1500, chosen_hi],
            "ids": eligible[:20],
            "lengths": lengths,
        }
    dump_json(root / "selection.json", selection)
    return selection


# Backward-compatible aliases
P = ROOT
NAME = MODEL_NAME
prompt = format_prompt

if __name__ == "__main__":
    freeze()
