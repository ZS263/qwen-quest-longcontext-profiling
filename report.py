"""Aggregate LongBench QA F1, autoregressive NLL, and CUDA Event profiling into metrics & SUMMARY.md."""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import math
import re
import statistics
import string

import jieba

from common import dump_json, iter_jsonl, load_json, percentiles, save_markdown
from sample import MODEL_NAME, ROOT, records


def load_reference_scorer():
    """Load pure QA F1 scoring functions from pinned LongBench reference files."""
    env = {"re": re, "string": string, "jieba": jieba, "Counter": Counter}
    pinned = [
        (
            "metrics.py",
            "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323",
            ["normalize_answer", "normalize_zh_answer", "f1_score", "qa_f1_score", "qa_f1_zh_score"],
        ),
        (
            "eval.py",
            "1a3acfc25d9b053e9bb75c479f7e385d0cb9989f0f7115346b7d632655967721",
            ["scorer"],
        ),
    ]
    for filename, expected_sha, names in pinned:
        data = (ROOT / "raw" / filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected_sha
        module = ast.parse(data)
        module.body = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
        exec(compile(module, filename, "exec"), env)
    env["dataset2metric"] = {"qasper": env["qa_f1_score"], "multifieldqa_zh": env["qa_f1_zh_score"]}
    return env["scorer"]


def summarize_speed(rows: list[dict]) -> dict:
    """Compute TTFT/TPOT percentiles and aggregate throughput from decode logs."""
    ttft: list[float] = []
    tpot: list[float] = []
    duration = 0.0
    total_tokens = 0
    for row in rows:
        stamps = row["marks_ms"]
        ttft.append(stamps[0])
        duration += stamps[-1] / 1000.0
        assert len(stamps) == len(row["tokens"])
        total_tokens += len(stamps)
        if len(stamps) > 1:
            tpot.append((stamps[-1] - stamps[0]) / (len(stamps) - 1))
    return {
        "n": len(rows),
        "ttft": percentiles(ttft),
        "tpot": percentiles(tpot) if tpot else None,
        "single": len(ttft) - len(tpot),
        "tokens_s": total_tokens / duration,
        "tokens": total_tokens,
        "wall_s": duration,
        "peak_mib": max(r["peak_mib"] for r in rows),
    }


def report() -> None:
    """Generate ``metrics.json`` and ``SUMMARY.md`` from completed benchmark logs."""
    scorer = load_reference_scorer()
    selection = load_json(ROOT / "selection.json")
    raw = {r["_id"]: r for task in selection for r in records(task)}
    selected_ids = {item_id for task in selection.values() for item_id in task["ids"]}
    align = load_json(ROOT / "alignment.json")
    assert len(align) == 8 and all(
        x["argmax_equal"] and max(x["logits"], x["keys"], x["values"]) < 0.01 for x in align
    )

    out = {
        "model": MODEL_NAME,
        "layout": [28, 12, 2, 128],
        "selection": {
            k: {
                **{a: b for a, b in d.items() if a != "lengths"},
                "minmax": [min(d["lengths"][i] for i in d["ids"]), max(d["lengths"][i] for i in d["ids"])],
            }
            for k, d in selection.items()
        },
        "alignment_max": {k: max(x[k] for x in align) for k in ("logits", "keys", "values")},
        "cold": load_json(ROOT / "cold.json"),
        "methods": {},
        "profile": {},
    }

    preds = list(iter_jsonl(ROOT / "predictions.jsonl"))
    perfs = list(iter_jsonl(ROOT / "performance.jsonl"))
    losses = list(iter_jsonl(ROOT / "nll.jsonl"))
    modes = ["dense", "recent25", "recompute25", "cached25", "recent50", "recompute50", "cached50"]
    assert len(preds) == 280 and len(perfs) == 42 and len(losses) == 56

    md = [
        "# I1 · Qwen2.5-1.5B-Instruct / Quest 解码",
        "",
        f"FP16，28 层，12 Q / 2 KV，头维 128。全选跨页对齐最大绝对误差 {out['alignment_max']}。"
        "稠密 prefill 按 1536 token 分块，保留全量 DynamicCache。Quest 只缩减解码时参与注意力的 KV，"
        "不能按保留比例宣称显存节省。每个 KV 头取对应 6 个查询头上界最大值排序，页长 16，预算向上取整且含首尾页。",
        "",
    ]
    for k, d in out["selection"].items():
        md.append(
            f"{k} 的 {d['total']} 条中 {d['eligible']} 条符合 1500–3500 token，入围 {d['eligible_rate']:.1%}。"
            f"种子 20261222 选 {len(d['ids'])} 条，实际范围 {d['minmax']}，完整问答提示无截断。"
        )
    md += [
        "",
        "## 质量与独立定长性能",
        "",
        "方法 | Qasper F1 | 中文 F1 | NLL | PPL | TTFT 中位 ms | TPOT 中位 ms | tok/s | 峰值 MiB",
        "---|---:|---:|---:|---:|---:|---:|---:|---:",
    ]

    token_check: dict[str, list[int]] = {}
    for mode in modes:
        mode_preds = [r for r in preds if r["mode"] == mode]
        mode_perfs = [r for r in perfs if r["mode"] == mode]
        mode_losses = [r for r in losses if r["mode"] == mode]
        assert len(mode_preds) == 40 and {r["id"] for r in mode_preds} == selected_ids
        assert len(mode_perfs) == 6 and len(mode_losses) == 8
        for r in mode_losses:
            assert len(r["loss"]) == 16 and token_check.setdefault(r["id"], r["tokens"]) == r["tokens"]
        mean_nll = statistics.mean(v for r in mode_losses for v in r["loss"])
        f1 = {}
        for k, d in selection.items():
            task_rows = [r for r in mode_preds if r["task"] == k]
            assert len(task_rows) == 20 and all(r["length"] == d["lengths"][r["id"]] for r in task_rows)
            f1[k] = scorer(k, [r["prediction"] for r in task_rows], [raw[r["id"]]["answers"] for r in task_rows], None)
        assert all(len(r["tokens"]) == 12 for r in mode_perfs)
        sp = summarize_speed(mode_perfs)
        by_length = {
            str(n): summarize_speed([r for r in mode_perfs if r["length"] == n])
            for n in sorted({r["length"] for r in mode_perfs})
        }
        out["methods"][mode] = {
            "f1": f1,
            "nll": mean_nll,
            "ppl": math.exp(mean_nll),
            "nll_tokens": sum(len(r["loss"]) for r in mode_losses),
            "quality_timing": summarize_speed(mode_preds),
            "fixed": sp,
            "by_length": by_length,
            "limit": sum(r["finish"] == "limit" for r in mode_preds),
            "failed": 40 - len(mode_preds),
        }
        md.append(
            " | ".join(
                [
                    mode,
                    *[
                        f"{v:.3f}"
                        for v in [
                            *f1.values(),
                            mean_nll,
                            math.exp(mean_nll),
                            sp["ttft"]["p50"],
                            sp["tpot"]["p50"],
                            sp["tokens_s"],
                            sp["peak_mib"],
                        ]
                    ],
                ]
            )
        )

    md += [
        "",
        "## CUDA 事件单步分解（ms）",
        "",
        "长度 | 策略 | 页长 | 建表一次 | KV 更新 | 极值 | 选页 | gather | SDPA | 全模型",
        "---|---|---:|---:|---:|---:|---:|---:|---:|---:",
    ]
    for r in iter_jsonl(ROOT / "profile.jsonl"):
        key = f"{r['length']}_{r['mode']}_{r['page']}"
        vals = {
            k: statistics.mean(v[k] for v in r["steps"])
            for k in ("build", "kv_update", "extrema", "select", "gather", "attention", "full")
        }
        out["profile"][key] = vals
        md.append(" | ".join([str(r["length"]), r["mode"], str(r["page"]), *[f"{v:.3f}" for v in vals.values()]]))
    assert len(out["profile"]) == 24

    save_markdown(ROOT / "SUMMARY.md", "\n".join(md))
    dump_json(ROOT / "metrics.json", out)
    print("\n".join(md))


if __name__ == "__main__":
    report()
