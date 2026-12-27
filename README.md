# Qwen2.5-1.5B Sparse KV-Cache Decoding: Quest, SnapKV, PyramidKV & DuoAttention Profiling

Self-contained real-model evaluation and systems profiling of **Quest (ICML 2024)**, **SnapKV (NeurIPS 2024)**, **PyramidKV**, and **DuoAttention (ICLR 2025)** on **Qwen2.5-1.5B-Instruct (FP16, 28L, 12Q/2KV GQA, `head_dim=128`, `page_size=16`)** running on a single RTX 3060 6GB GPU.

## Engineering Highlights
- **Zero Hardcoded Model Dimensions**: `Decoder` reads `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, and `head_dim` dynamically from `model.config`.
- **Exact Algebraic Sign-Split Quest (`fast25`)**: Uses the exact identity $\sum_d \max(q_d k^{\min}_d, q_d k^{\max}_d) = q_+ \cdot k^{\max} + q_- \cdot k^{\min}$ (`torch.bmm`) + pre-allocated page-extrema buffers + amortized page-cache reuse + native PyTorch `F.scaled_dot_product_attention(..., enable_gqa=True)`.
- **Exact Bit-Level Alignment**: Full-budget `fast100` matches dense SDPA with **`max_abs_logit_diff = 0.000000`** and `argmax_equal = True` (`results/frontier_metrics.json`).

## Verified RTX 3060 Benchmark: Accuracy vs. End-to-End Speed (25% KV Budget)

| Method (25% KV Budget) | LongBench `qasper` (EN F1) | LongBench `multifieldqa_zh` (ZH F1) | 4K TPOT (ms) | 8K TPOT (ms) | 8K Speedup vs. Eager Quest | Key Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dense SDPA (100% KV)** | 25.48 | 52.85 | 168.47 | 115.42 | — | Full KV baseline |
| Eager `cached25` (Quest) | **25.72** | 52.94 | 154.95 | 188.97 | 1.00× | Per-step 4D elementwise select + gather |
| **`fast25` (Amortized Sign-Split Quest)** | 22.08 | **53.39 (+30.45 vs Sliding)** | **126.97 (1.33× vs Dense)** | **117.70** | **1.61×** | Sign-split GEMM + amortized KV reuse + `enable_gqa` |
| **`pyramid25` (PyramidKV + Quest)** | 21.45 | **53.32** | 142.53 | 161.73 | 1.17× | Layer-wise linear pyramidal budget |
| **`duo25` (DuoAttention Hybrid Heads)** | 21.63 | 50.95 | 153.82 | 195.07 | 0.97× | Retrieval KV heads (Quest) + streaming KV heads |
| **`snapkv25` (Physical Post-Prefill Eviction)** | 16.29 | 17.15 | **106.39 (1.58× vs Dense)** | **98.19 (1.18× vs Dense)** | **1.92×** | Compacts KV cache once after prefill (`0.00 ms` select/gather) |
| `recent25` (Sliding Window) | — | 22.94 | 130.85 | 130.43 | 1.45× | Sink page 0 + recent tail pages |

### Core Systems & Algorithmic Takeaway
1. **Why Dynamic Query-Aware Sparsity Matters**: Physical post-prefill eviction (`snapkv25`) achieves the fastest 8K decode (`98.19 ms`, `0.00 ms` select/gather overhead, `1.18×` over dense), but collapses Chinese multi-field QA F1 (`52.85 → 17.15`) because a static observation window cannot foresee decode-time query shifts.
2. **Why Kernel Fusion / Amortization Matters**: Dynamic query-aware methods (`fast25` `53.39`, `pyramid25` `53.32`) fully preserve or exceed dense Chinese QA F1 at 25% KV budget; amortized reuse + sign-split GEMM cuts 8K decode time by **1.61×** over eager PyTorch Quest and reaches **1.33×** over dense at 4K, motivating fused Triton sparse kernels ([`ascend-triton-sparse-attention`](https://github.com/ZS263/ascend-triton-sparse-attention)).

## Repository Layout & Offline Tests
```text
├── common.py               # Self-contained HuggingFace/local model resolver & JSON helpers
├── sample.py               # Deterministic LongBench sample curation (1705–3490 tokens)
├── quest.py                # Dynamic GQA Decoder (Quest, Fast Quest, SnapKV, PyramidKV, DuoAttention)
├── benchmark.py            # Full LongBench accuracy, NLL & CUDA Event profiling suite
├── run_frontier_eval.py    # 2025-2026 frontier sparse-KV speed + accuracy comparison runner
├── report.py               # Metric aggregation & verification summary generator
├── results/                # Verified JSON outputs (metrics.json, frontier_metrics.json, SUMMARY.md)
└── tests/test_quest.py     # Offline unit tests (no 3GB weights required)
```

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```
