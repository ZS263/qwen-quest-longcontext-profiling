# Qwen2.5-1.5B Quest Sparse KV-Cache Decoding & LongBench / 8K CUDA Profiling

Real-model reproduction and systems profiling of **Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference** (ICML 2024) on **Qwen2.5-1.5B-Instruct (FP16, 28 layers, 12Q/2KV GQA, `head_dim=128`, `page_size=16`)** running on a single RTX 3060 6GB GPU.

## Highlights & Verified Results

### 1. Exact Full-Page Alignment
- Selecting 100% of KV pages matches dense PyTorch SDPA with **max abs error = `0.0`** (`results/alignment.json`).

### 2. Unclipped LongBench Evaluation (`qasper` 20 + `multifieldqa_zh` 20, 1,705–3,490 tokens)
| Method | KV Budget | `qasper` (EN F1) | `multifieldqa_zh` (ZH F1) | Autoregressive NLL (128 targets) |
| :--- | :---: | :---: | :---: | :---: |
| Dense SDPA | 100% | 25.48 | 52.85 | baseline |
| Recent Window (Sliding) | 25% | — | **22.94** (-29.91) | degrades |
| **Quest (Cached Page Extrema)** | **25%** | **25.72** | **52.94 (+30.00 vs Sliding)** | **2.097 – 2.127** |

- Recomputed vs. cached page min/max extrema produce **40/40 bit-identical outputs**.

### 3. CUDA Event 8K Decode Step Breakdown (Systems Insight)
At 8K context length with 25% KV budget:
- **Core SDPA latency drops by `-62.7%`** (`45.84 ms → 17.10 ms`).
- However, in non-fused eager PyTorch, auxiliary overhead — page selection (`15.07 ms`) + discrete K/V `gather` (`6.70 ms`) + extrema maintenance (`4.80 ms`) — pushes end-to-end TPOT from `74.03 ms` to `111.46 ms`.
- **Takeaway**: This profiling directly motivates fused Triton/CUDA kernels (combining page selection, indirect K/V gather, and online Softmax), implemented on Ascend NPU in [`ascend-triton-sparse-attention`](https://github.com/ZS263/ascend-triton-sparse-attention).

## Repository Layout
```text
├── quest.py          # Qwen2.5-1.5B GQA Quest page-cache & sparse decoding engine
├── sample.py         # Unclipped LongBench sample curation (1705–3490 tokens)
├── benchmark.py      # Alignment, LongBench accuracy, NLL & CUDA Event 2K/4K/8K profiling
├── report.py         # Metric aggregation & verification report generator
└── results/          # Verified JSON outputs & experiment SUMMARY.md
```

## Quick Start
```bash
pip install -r requirements.txt
python sample.py
python benchmark.py
python report.py
```

## References
- Tang et al., *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*, ICML 2024.
- Bai et al., *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*, ACL 2024.
