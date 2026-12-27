"""Real RTX 3060 frontier benchmark: Fast Sign-Split Quest vs. Dense, Eager Quest, SnapKV, PyramidKV & DuoAttention."""

from __future__ import annotations

import os
from pathlib import Path
import statistics
import sys
from time import perf_counter as clock

import torch

from benchmark import encode_text, generate, profile_steps
from common import dump_json, init_runtime, load_causal_lm, load_json
from quest import Decoder, FRONTIER_MODES
from report import load_reference_scorer
from sample import MODEL_NAME, ROOT, format_prompt, records

# Allow reading raw LongBench files from D:\resume_experiments\I1_qwen_quest_longbench when running locally
EXP_I1 = Path(r"D:\resume_experiments\I1_qwen_quest_longbench")


def _data_root() -> Path:
    if (ROOT / "raw" / "data.zip").is_file():
        return ROOT
    if (EXP_I1 / "raw" / "data.zip").is_file():
        return EXP_I1
    raise FileNotFoundError("LongBench raw/data.zip not found in repo or D:\\resume_experiments\\I1_qwen_quest_longbench")


@torch.inference_mode()
def main() -> None:
    os.environ.setdefault("HF_HOME", r"D:\hf_cache")
    init_runtime()
    data_root = _data_root()
    tokenizer, lm = load_causal_lm(MODEL_NAME)
    decoder = Decoder(lm)

    selection = load_json(data_root / "selection.json")
    batch: list[dict] = []
    raw_by_id: dict[str, dict] = {}
    for task, meta in selection.items():
        rows = {x["_id"]: x for x in records(task, root=data_root)}
        raw_by_id.update(rows)
        batch.extend(rows[i] for i in meta["ids"])

    # Load pinned LongBench QA F1 scorer from data_root
    import sample as sample_mod

    orig_root = sample_mod.ROOT
    import report as report_mod

    report_mod.ROOT = data_root
    scorer = load_reference_scorer()
    report_mod.ROOT = orig_root

    # 1. Exact numerical verification of fast100 vs dense
    demo_text = format_prompt(tokenizer, batch[0], root=data_root)
    demo_ids = encode_text(tokenizer, demo_text)
    _, ref_cache = decoder.prefill(demo_ids[:, :1535], "dense")
    ref_logits = decoder.step(demo_ids[0, 1535], ref_cache)
    _, fast_cache = decoder.prefill(demo_ids[:, :1535], "fast100")
    fast_logits = decoder.step(demo_ids[0, 1535], fast_cache)
    align_err = float((ref_logits.float() - fast_logits.float()).abs().max())
    align_match = bool(ref_logits.argmax() == fast_logits.argmax())
    print(f"[ALIGN] fast100 vs dense max_abs_logit_diff={align_err:.6f} argmax_equal={align_match}", flush=True)

    # Warmup all modes
    for mode in FRONTIER_MODES:
        generate(tokenizer, decoder, demo_text, mode, max_new_tokens=3, fixed=True)

    # 2. 4K & 8K End-to-End TPOT & CUDA Event Breakdown
    long_doc = max(records("qasper", root=data_root), key=lambda x: len(x["context"]))
    long_tokens = tokenizer.encode(long_doc["context"], add_special_tokens=False)
    timing_results: dict[str, dict] = {}
    profile_results: dict[str, dict] = {}

    for seq_len in (4096, 8192):
        text = tokenizer.decode(long_tokens[:seq_len])
        timing_results[str(seq_len)] = {}
        profile_results[str(seq_len)] = {}
        for mode in FRONTIER_MODES:
            tpots = []
            for _ in range(2):
                res = generate(tokenizer, decoder, text, mode, max_new_tokens=16, fixed=True)
                tpots.append(res["tpot_ms"])
            prof = profile_steps(tokenizer, decoder, text, mode, page=16)
            step_means = {
                k: statistics.mean(s[k] for s in prof["steps"])
                for k in ("build", "kv_update", "extrema", "select", "gather", "attention", "full")
            }
            timing_results[str(seq_len)][mode] = {"tpot_ms": statistics.median(tpots), "runs": tpots}
            profile_results[str(seq_len)][mode] = step_means
            print(
                f"[SPEED {seq_len}] {mode:10s} TPOT={statistics.median(tpots):6.2f} ms | "
                f"full={step_means['full']:6.2f} ext={step_means['extrema']:4.2f} "
                f"sel={step_means['select']:5.2f} gat={step_means['gather']:4.2f} attn={step_means['attention']:5.2f}",
                flush=True,
            )

    # 3. LongBench 40-sample QA F1 comparison across new frontier modes
    # (dense & recent25 baselines already verified in results/metrics.json: dense 25.48/52.85, recent25 22.94 zh)
    eval_modes = ["fast25", "snapkv25", "pyramid25", "duo25"]
    preds_by_mode: dict[str, list[dict]] = {m: [] for m in eval_modes}
    t0 = clock()
    for idx, rec in enumerate(batch, 1):
        prompt_text = format_prompt(tokenizer, rec, root=data_root)
        for mode in eval_modes:
            res = generate(tokenizer, decoder, prompt_text, mode, max_new_tokens=32, fixed=False)
            preds_by_mode[mode].append({"id": rec["_id"], "task": rec["dataset"], "prediction": res["prediction"]})
        if idx % 5 == 0:
            print(f"[QUALITY] {idx}/40 done in {clock() - t0:.1f}s", flush=True)

    quality_results: dict[str, dict] = {}
    for mode in eval_modes:
        f1_map = {}
        for task in ("qasper", "multifieldqa_zh"):
            sub = [r for r in preds_by_mode[mode] if r["task"] == task]
            f1_map[task] = scorer(task, [r["prediction"] for r in sub], [raw_by_id[r["id"]]["answers"] for r in sub], None)
        quality_results[mode] = f1_map
        print(f"[F1] {mode:10s} qasper={f1_map['qasper']:.2f} multifieldqa_zh={f1_map['multifieldqa_zh']:.2f}", flush=True)

    # Compute exact speedups vs dense and vs eager cached25
    speedups = {}
    for seq_key, m_map in timing_results.items():
        dense_t = m_map["dense"]["tpot_ms"]
        eager_t = m_map["cached25"]["tpot_ms"]
        speedups[seq_key] = {
            mode: {
                "vs_dense": round(dense_t / vals["tpot_ms"], 3),
                "vs_eager_cached25": round(eager_t / vals["tpot_ms"], 3),
            }
            for mode, vals in m_map.items()
        }

    out = {
        "model": MODEL_NAME,
        "gpu": torch.cuda.get_device_name(0),
        "alignment_fast100_vs_dense": {"max_abs_logit_diff": align_err, "argmax_equal": align_match},
        "timing_tpot_ms": timing_results,
        "speedups": speedups,
        "cuda_event_breakdown_ms": profile_results,
        "longbench_f1": quality_results,
    }
    dump_json(ROOT / "results" / "frontier_metrics.json", out)
    print("SAVED results/frontier_metrics.json", flush=True)


if __name__ == "__main__":
    main()
