"""LongBench quality, autoregressive NLL, and 2K/4K/8K CUDA Event decode profiling runner."""

from __future__ import annotations

from collections import defaultdict
import random
from time import perf_counter as clock
import time

import torch

from common import dump_json, init_runtime, load_causal_lm, load_json, write_jsonl_record
from quest import Decoder, MODES, record_event, validate
from sample import MODEL_NAME, ROOT, format_prompt, records

STOP_TOKENS = {151643, 151645}


def encode_text(tokenizer, text: str, device: str | torch.device = "cuda") -> torch.Tensor:
    """Tokenize prompt text into a batch-1 tensor on ``device``."""
    return torch.tensor([tokenizer.encode(text, add_special_tokens=False)], device=device)


def generate(
    tokenizer,
    decoder: Decoder,
    text: str,
    mode: str,
    max_new_tokens: int = 32,
    fixed: bool = False,
    page: int = 16,
) -> dict:
    """Run greedy decoding and capture TTFT, TPOT, wall-clock duration, and peak VRAM."""
    device = next(decoder.m.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    begin = clock()
    x = encode_text(tokenizer, text, device=device)
    logits, cache = decoder.prefill(x, mode, page)
    tok = logits.argmax()
    ids = [tok.item()]
    first = clock()
    marks = [first]

    while len(ids) < max_new_tokens and (fixed or ids[-1] not in STOP_TOKENS):
        logits = decoder.step(tok, cache)
        tok = logits.argmax()
        ids.append(tok.item())
        marks.append(clock())

    last = marks[-1]
    peak_mib = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
    return {
        "mode": mode,
        "page": page,
        "length": x.size(1),
        "prediction": tokenizer.decode(ids, skip_special_tokens=True),
        "tokens": ids,
        "finish": "stop" if ids[-1] in STOP_TOKENS else "limit",
        "ttft_ms": (first - begin) * 1000.0,
        "tpot_ms": 1000.0 * (last - first) / (len(ids) - 1) if len(ids) > 1 else None,
        "wall_s": last - begin,
        "peak_mib": peak_mib,
        "marks_ms": [(m - begin) * 1000.0 for m in marks],
    }


def compute_nll(tokenizer, decoder: Decoder, record: dict, mode: str) -> dict:
    """Teacher-forced single-token decode NLL over the final 16 context tokens."""
    device = next(decoder.m.parameters()).device
    tokens = encode_text(tokenizer, record["context"], device=device)
    prefix = tokens[:, :-17]
    _, cache = decoder.prefill(prefix, mode)
    losses: list[float] = []
    for i in range(-17, -1):
        logits = decoder.step(tokens[0, i], cache)
        log_probs = logits.float().log_softmax(-1)
        losses.append(-log_probs[tokens[0, i + 1]].item())
    return {
        "id": record["_id"],
        "task": record["dataset"],
        "mode": mode,
        "prefix": prefix.size(1),
        "tokens": tokens[0, -17:].tolist(),
        "loss": losses,
    }


def profile_steps(tokenizer, decoder: Decoder, text: str, mode: str, page: int) -> dict:
    """Collect per-operator CUDA Event timings over 4 measured decode steps (discarding step 0)."""
    device = next(decoder.m.parameters()).device
    x = encode_text(tokenizer, text, device=device)
    logits, cache = decoder.prefill(x, mode, page, profile=True)
    tok = logits.argmax()
    result: list[dict] = []
    for step_idx in range(5):
        decoder.timings = defaultdict(list)
        st = record_event(device)
        z = decoder.step(tok, cache)
        end = record_event(device)
        if end is not None:
            end.synchronize()
        tok = z.argmax()
        row = {
            k: sum(a.elapsed_time(b) for a, b in pairs if a is not None and b is not None)
            for k, pairs in decoder.timings.items()
        }
        if mode == "dense":
            row.update(select=0.0, extrema=0.0, gather=0.0)
        elif mode.startswith("recent"):
            row["extrema"] = 0.0
        row["full"] = st.elapsed_time(end) if st is not None and end is not None else 0.0
        row["build"] = decoder.build_ms
        row["kept"] = list(decoder.kept) if mode != "dense" and decoder.kept is not None else None
        decoder.timings = None
        if step_idx > 0:
            result.append(row)
    return {"length": x.size(1), "mode": mode, "page": page, "steps": result}


@torch.inference_mode()
def run() -> None:
    """Execute the full LongBench accuracy + NLL + 2K/4K/8K profiling benchmark."""
    init_runtime()
    begin = clock()
    tokenizer, lm = load_causal_lm(MODEL_NAME)
    decoder = Decoder(lm)
    print("model loaded", decoder.layout)

    selection = load_json(ROOT / "selection.json")
    batch: list[dict] = []
    for task, meta in selection.items():
        rows = {x["_id"]: x for x in records(task)}
        batch.extend(rows[i] for i in meta["ids"])
    assert len(batch) == 40

    demo = format_prompt(tokenizer, batch[0])
    cold = generate(tokenizer, decoder, demo, "dense", max_new_tokens=2, fixed=True)
    cold["startup_s"] = clock() - begin
    dump_json(ROOT / "cold.json", cold)
    validate(decoder, encode_text(tokenizer, demo, device=next(lm.parameters()).device))

    with (ROOT / "warmup.jsonl").open("w", encoding="utf-8") as f:
        for mode in MODES:
            write_jsonl_record(f, generate(tokenizer, decoder, demo, mode, max_new_tokens=3, fixed=True))

    rng = random.Random(42)
    with (ROOT / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for j, rec in enumerate(batch):
            text = format_prompt(tokenizer, rec)
            for mode in rng.sample(MODES, len(MODES)):
                res = generate(tokenizer, decoder, text, mode)
                assert res["length"] == selection[rec["dataset"]]["lengths"][rec["_id"]]
                write_jsonl_record(f, {"id": rec["_id"], "task": rec["dataset"], **res})
            print("quality", j + 1, time.strftime("%T"), round(clock() - begin, 1), res["peak_mib"])

    with (ROOT / "nll.jsonl").open("w", encoding="utf-8") as f:
        for rec in batch[:4] + batch[20:24]:
            for mode in MODES:
                write_jsonl_record(f, compute_nll(tokenizer, decoder, rec, mode))
            print("nll", rec["_id"], round(clock() - begin, 1))

    long_doc = max(records("qasper"), key=lambda x: len(x["context"]))
    tokens = tokenizer.encode(long_doc["context"], add_special_tokens=False)
    with (ROOT / "performance.jsonl").open("w", encoding="utf-8") as perf, (
        ROOT / "profile.jsonl"
    ).open("w", encoding="utf-8") as prof:
        for seq_len in (2048, 4096, 8192):
            text = tokenizer.decode(tokens[:seq_len])
            print("timing", seq_len, time.strftime("%T"))
            for rep in range(2):
                for mode in rng.sample(MODES, len(MODES)):
                    res = generate(tokenizer, decoder, text, mode, max_new_tokens=12, fixed=True)
                    write_jsonl_record(perf, {"id": long_doc["_id"], "rep": rep, **res})
            for mode in MODES:
                write_jsonl_record(prof, profile_steps(tokenizer, decoder, text, mode, 16))
            write_jsonl_record(prof, profile_steps(tokenizer, decoder, text, "cached25", 32))
            print("done", seq_len, round(clock() - begin, 1), time.strftime("%T"))


if __name__ == "__main__":
    run()
