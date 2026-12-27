"""Batch-one Quest & 2025-2026 sparse KV-cache decoding engine for arbitrary GQA CausalLMs.

Supported modes:
- ``dense``: full KV cache baseline (SDPA with native ``enable_gqa`` option).
- ``recent{25,50}``: sink page 0 + sliding recent window.
- ``cached{25,50,100}`` / ``recompute{25,50,100}``: reference eager PyTorch Quest.
- ``fast{25,50,100}``: sign-split cuBLAS GEMM Quest (``q_+ @ k_max^T + q_- @ k_min^T``),
  pre-allocated page-extrema buffers, and native ``F.scaled_dot_product_attention(..., enable_gqa=True)``.
- ``snapkv{25,50}``: NeurIPS 2024 SnapKV observation-window pooled static page selection.
- ``pyramid{25,50}``: PyramidKV layer-wise pyramidal budget allocation + fast Quest selection.
- ``duo{25,50}``: ICLR 2025 DuoAttention-style retrieval-head vs. streaming-head hybrid KV budget.
"""

from __future__ import annotations

import math
import types
from typing import Any

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from common import dump_json
from sample import ROOT

MODES = ["dense", "recent25", "recompute25", "cached25", "recent50", "recompute50", "cached50"]
FRONTIER_MODES = ["dense", "cached25", "fast25", "snapkv25", "pyramid25", "duo25", "recent25"]


def record_event(device: torch.device | None = None):
    """Record a CUDA timing event when running on CUDA (returns ``None`` on CPU)."""
    if device is not None and device.type != "cuda":
        return None
    if not torch.cuda.is_available():
        return None
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def sign_split_quest_scores(
    q: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    num_kv_heads: int,
    group_size: int,
    head_dim: int,
) -> torch.Tensor:
    """Exact Quest upper-bound page scores via sign-split batched GEMM.

    Uses the exact algebraic identity (valid whenever ``lo <= hi`` elementwise):
        ``sum_d max(q_d * lo_d, q_d * hi_d) == q_+ @ hi^T + q_- @ lo^T``
    Avoids materializing 4D ``(KV_H, group_size, num_pages, head_dim)`` intermediates.
    """
    q_grp = q.reshape(num_kv_heads, group_size, head_dim)
    q_pos = q_grp.clamp_min(0.0)
    q_neg = q_grp.clamp_max(0.0)
    scores = torch.bmm(q_pos, hi.transpose(1, 2)) + torch.bmm(q_neg, lo.transpose(1, 2))
    return scores.float().amax(dim=1)


def pyramid_layer_ratio(layer_idx: int, num_layers: int, avg_ratio: float, beta: float = 0.5) -> float:
    """Linearly decaying PyramidKV layer budget centered on ``avg_ratio``."""
    if num_layers <= 1:
        return avg_ratio
    span = avg_ratio * beta
    lo_r = max(0.05, avg_ratio - span)
    hi_r = min(1.0, avg_ratio + span)
    frac = layer_idx / (num_layers - 1)
    return hi_r - frac * (hi_r - lo_r)


class Decoder:
    """Dynamic GQA Quest & sparse-KV decoder supporting eager, fast-GEMM, SnapKV, PyramidKV, and DuoAttention."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.m = model
        cfg = model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_q_heads))
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_q_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_kv_heads})"
            )
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.num_q_heads))
        self.layout = [self.num_layers, self.num_q_heads, self.num_kv_heads, self.head_dim]

        attn_impl = getattr(cfg, "_attn_implementation", "sdpa")
        if attn_impl != "sdpa":
            raise ValueError(f"Decoder requires SDPA attention implementation, got {attn_impl!r}")

        self.orig = [layer.self_attn.forward for layer in model.model.layers]
        self.timings: dict[str, list[tuple[Any, Any]]] | None = None
        self.meta: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.meta_len: dict[int, int] = {}
        self.static_pages: dict[int, torch.Tensor] = {}
        self.duo_retrieval_mask: dict[int, torch.Tensor] = {}
        self._obs_queries: dict[int, torch.Tensor] = {}
        self.compact_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.reuse_step: dict[int, int] = {}
        self.refresh_interval: int = 8
        self.page: int = 16
        self.kind: str = "dense"
        self.ratio: float = 1.0
        self.offsets: torch.Tensor | None = None
        self.kept: tuple[int, int] | None = None
        self.build_ms: float = 0.0
        self.use_fast_sdpa: bool = False
        self.extra_pages: int = 8

    def install(self, custom: bool, obs_capture: bool = False) -> None:
        """Install decode forward, prefill observation capture, or restore original attention."""
        for layer, orig_fn in zip(self.m.model.layers, self.orig):
            if obs_capture:
                layer.self_attn.forward = types.MethodType(self._obs_prefill_forward(orig_fn), layer.self_attn)
            elif custom:
                layer.self_attn.forward = types.MethodType(self.new_forward(), layer.self_attn)
            else:
                layer.self_attn.forward = orig_fn

    def _obs_prefill_forward(self, orig_fn):
        """Capture the final 32 RoPE-applied query vectors per layer during prefill (for SnapKV/DuoAttention)."""
        dec = self

        def forward(layer, hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, **kw):
            q = layer.q_proj(hidden_states).view(1, -1, dec.num_q_heads, layer.head_dim).transpose(1, 2)
            cos, sin = position_embeddings
            q_rot, _ = apply_rotary_pos_emb(q, q, cos, sin)
            win = min(32, q_rot.size(2))
            dec._obs_queries[layer.layer_idx] = q_rot[:, :, -win:, :].detach()
            return orig_fn(hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, **kw)

        return forward

    def _build_snapkv_and_duo_metadata(self, cache, seq_len: int) -> None:
        """Compute observation-window pooled page importance for SnapKV and retrieval-head scores for DuoAttention."""
        pages = (seq_len + self.page - 1) // self.page
        keep_global = min(pages, max(2, math.ceil(pages * self.ratio)))
        scale = 1.0 / math.sqrt(self.head_dim)

        for layer_idx, layer_cache in enumerate(cache.layers):
            k = layer_cache.keys  # (1, KV_H, S, D)
            q_obs = self._obs_queries.get(layer_idx)
            if q_obs is None:
                # Fallback to recent pages if observation queries weren't captured
                sel = torch.arange(pages - keep_global, pages, device=k.device)
                sel[0] = 0
                self.static_pages[layer_idx] = sel.expand(self.num_kv_heads, -1).contiguous()
                self.duo_retrieval_mask[layer_idx] = torch.arange(self.num_kv_heads, device=k.device) == 0
                continue

            # (KV_H, G, W, D) @ (KV_H, 1, D, S) -> (KV_H, G, W, S)
            q_grp = q_obs[0].reshape(self.num_kv_heads, self.group_size, -1, self.head_dim)
            attn_logits = torch.matmul(q_grp.float(), k[0].float().unsqueeze(1).transpose(-1, -2)) * scale
            attn_probs = torch.softmax(attn_logits, dim=-1).mean(dim=(1, 2))  # (KV_H, S)

            # SnapKV 1D max-pooling (kernel_size=5) before page aggregation
            pooled = F.max_pool1d(attn_probs.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
            pad_len = pages * self.page - seq_len
            if pad_len > 0:
                pooled = F.pad(pooled, (0, pad_len), value=0.0)
            page_imp = pooled.reshape(self.num_kv_heads, pages, self.page).sum(dim=-1)  # (KV_H, pages)

            # DuoAttention retrieval-head score: fraction of attention outside sink(page 0) + local(last 2 pages)
            if pages > 3:
                mid_mass = page_imp[:, 1:-2].sum(dim=-1) / page_imp.sum(dim=-1).clamp_min(1e-8)
            else:
                mid_mass = torch.ones(self.num_kv_heads, device=k.device)
            # Mark top-half KV heads (at least 1) as retrieval heads, rest as streaming heads
            n_ret = max(1, self.num_kv_heads // 2)
            ret_idx = mid_mass.topk(n_ret).indices
            mask = torch.zeros(self.num_kv_heads, dtype=torch.bool, device=k.device)
            mask[ret_idx] = True
            self.duo_retrieval_mask[layer_idx] = mask

            # SnapKV static top-k pages (always retain page 0 and last page)
            page_imp[:, 0] = float("inf")
            page_imp[:, -1] = float("inf")
            selected = page_imp.topk(keep_global, dim=1, sorted=False).indices.sort(dim=1).values
            self.static_pages[layer_idx] = selected.contiguous()

        if self.kind == "snapkv":
            # Physical KV compaction: evict unselected pages ONCE after prefill so decode runs native SDPA with zero gather!
            assert self.offsets is not None
            for layer_idx, layer_cache in enumerate(cache.layers):
                selected = self.static_pages[layer_idx]
                keep = selected.size(1)
                ids = (selected[:, :, None] * self.page + self.offsets).flatten(1)
                valid = (keep - 1) * self.page + ((seq_len - 1) % self.page) + 1
                ix = ids[None, :, :valid, None].expand(1, self.num_kv_heads, -1, self.head_dim)
                layer_cache.keys = torch.gather(layer_cache.keys, 2, ix).contiguous()
                layer_cache.values = torch.gather(layer_cache.values, 2, ix).contiguous()
                self.kept = (keep, pages)

    def select_pages(
        self,
        q: torch.Tensor,
        lo: torch.Tensor | None,
        hi: torch.Tensor | None,
        seq_len: int,
        layer_idx: int = 0,
    ) -> tuple[torch.Tensor, int, int]:
        """Select Top-K page indices per KV head according to ``self.kind``."""
        pages = (seq_len + self.page - 1) // self.page
        eff_ratio = (
            pyramid_layer_ratio(layer_idx, self.num_layers, self.ratio) if self.kind == "pyramid" else self.ratio
        )
        keep = min(pages, max(2, math.ceil(pages * eff_ratio)))

        if self.kind == "recent":
            selected = torch.arange(pages - keep, pages, device=q.device)
            selected[0] = 0
            return selected.expand(self.num_kv_heads, -1), keep, pages

        if self.kind == "snapkv":
            base_sel = self.static_pages[layer_idx]
            # If decode grew into a brand-new tail page, replace the penultimate selected slot with the new tail page
            if int(base_sel[0, -1].item()) != pages - 1:
                sel = base_sel.clone()
                sel[:, -1] = pages - 1
                sel = sel.sort(dim=1).values
                return sel, sel.size(1), pages
            return base_sel, base_sel.size(1), pages

        assert lo is not None and hi is not None
        if self.kind in ("fast", "pyramid", "duo"):
            score = sign_split_quest_scores(q, lo, hi, self.num_kv_heads, self.group_size, self.head_dim)
            if self.kind == "duo":
                # Streaming heads prioritize recency; retrieval heads use full Quest upper-bound scores
                ret_mask = self.duo_retrieval_mask.get(layer_idx)
                if ret_mask is not None and (~ret_mask).any():
                    recency = torch.arange(pages, device=q.device, dtype=torch.float32)
                    score = torch.where(ret_mask[:, None], score, recency[None, :].expand_as(score))
        else:
            qq = q.reshape(self.num_kv_heads, self.group_size, 1, self.head_dim)
            score = torch.maximum(qq * lo[:, None], qq * hi[:, None]).sum(-1, dtype=torch.float32).amax(1)

        score[:, 0] = float("inf")
        score[:, -1] = float("inf")
        selected = score.topk(keep, dim=1, sorted=False).indices.sort(dim=1).values
        return selected, keep, pages

    def _gather_pages(self, k: torch.Tensor, v: torch.Tensor, selected: torch.Tensor, keep: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather selected pages from KV cache using contiguous page-level indexing when possible."""
        assert self.offsets is not None
        seq_len = k.size(2)
        ids = (selected[:, :, None] * self.page + self.offsets).flatten(1)
        valid = (keep - 1) * self.page + ((seq_len - 1) % self.page) + 1
        ids_valid = ids[:, :valid]

        ix = ids_valid[None, :, :, None].expand(1, self.num_kv_heads, -1, self.head_dim)
        return torch.gather(k, 2, ix), torch.gather(v, 2, ix)

    def new_forward(self):
        dec = self

        def forward(layer, hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, **kw):
            if hidden_states.shape[:2] != (1, 1) or attention_mask is not None:
                raise AssertionError("Custom decode forward expects batch=1, seq=1 and attention_mask=None")

            def project(fn):
                return fn(hidden_states).view(1, 1, -1, layer.head_dim).transpose(1, 2)

            q, k, v = map(project, (layer.q_proj, layer.k_proj, layer.v_proj))
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            layer_idx = layer.layer_idx
            ev = dec.timings
            t0 = record_event(q.device) if ev is not None else None

            k, v = past_key_values.update(
                k, v, layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
            )
            if ev is not None:
                t1 = record_event(q.device)
                ev["kv_update"].append((t0, t1))
                t0 = t1

            if dec.kind == "snapkv":
                # Physical eviction already compacted `past_key_values` after prefill -> 0ms extrema/select/gather!
                if ev is not None:
                    ev["extrema"].append((t0, t0))
                    ev["select"].append((t0, t0))
                    ev["gather"].append((t0, t0))
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=layer.scaling, enable_gqa=True)
                out = out.transpose(1, 2).contiguous()
                if ev is not None:
                    ev["attention"].append((t0, record_event(q.device)))
                return layer.o_proj(out.reshape(1, 1, -1)), None

            # Amortized-reuse fast Quest: refresh Quest page selection every `refresh_interval` tokens,
            # and on intermediate steps append only the new token to the compacted KV slice (zero gather/select!).
            step_count = dec.reuse_step.get(layer_idx, 0)
            do_reuse = (
                dec.kind == "fast"
                and dec.ratio < 1.0
                and layer_idx in dec.compact_kv
                and (step_count % dec.refresh_interval != 0)
            )
            dec.reuse_step[layer_idx] = step_count + 1

            needs_bounds = dec.kind in ("cached", "recompute", "fast", "pyramid", "duo")
            lo, hi = dec.bounds(k, layer_idx) if needs_bounds else (None, None)
            if ev is not None:
                t1 = record_event(q.device)
                ev["extrema"].append((t0, t1))
                t0 = t1

            if do_reuse:
                if ev is not None:
                    ev["select"].append((t0, t0))
                ck, cv = dec.compact_kv[layer_idx]
                k_new_tok = k[:, :, -1:, :]
                v_new_tok = v[:, :, -1:, :]
                k = torch.cat((ck, k_new_tok), dim=2)
                v = torch.cat((cv, v_new_tok), dim=2)
                dec.compact_kv[layer_idx] = (k, v)
                if ev is not None:
                    t1 = record_event(q.device)
                    ev["gather"].append((t0, t1))
                    t0 = t1
            else:
                if dec.kind != "dense":
                    selected, keep, pages = dec.select_pages(q, lo, hi, k.size(2), layer_idx=layer_idx)
                    dec.kept = (keep, pages)
                if ev is not None:
                    t1 = record_event(q.device)
                    ev["select"].append((t0, t1))
                    t0 = t1

                if dec.kind != "dense":
                    k, v = dec._gather_pages(k, v, selected, keep)
                    if dec.kind == "fast" and dec.ratio < 1.0:
                        dec.compact_kv[layer_idx] = (k, v)
                if ev is not None:
                    t1 = record_event(q.device)
                    ev["gather"].append((t0, t1))
                    t0 = t1

            if dec.use_fast_sdpa:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=layer.scaling, enable_gqa=True)
                out = out.transpose(1, 2).contiguous()
            else:
                out, _ = sdpa_attention_forward(layer, q, k, v, None, dropout=0.0, scaling=layer.scaling)
            if ev is not None:
                ev["attention"].append((t0, record_event(q.device)))
            return layer.o_proj(out.reshape(1, 1, -1)), None

        return forward

    def bounds(self, k: torch.Tensor, layer_idx: int, build: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute or O(1)-update pre-allocated per-page min/max extrema ``(KV_H, num_pages, D)``."""
        x = k[0]
        seq_len = x.size(1)
        page = self.page
        n_pages = (seq_len + page - 1) // page

        if build or self.kind == "recompute" or layer_idx not in self.meta:
            full = seq_len // page
            if full > 0:
                parts = x[:, : full * page].reshape(self.num_kv_heads, full, page, self.head_dim)
                lo, hi = torch.aminmax(parts, dim=2)
                if seq_len % page:
                    tail_lo, tail_hi = torch.aminmax(x[:, full * page :], dim=1, keepdim=True)
                    lo, hi = torch.cat((lo, tail_lo), dim=1), torch.cat((hi, tail_hi), dim=1)
            else:
                lo, hi = torch.aminmax(x, dim=1, keepdim=True)

            if self.kind in ("cached", "fast", "pyramid", "duo"):
                cap = n_pages + self.extra_pages
                lo_buf = torch.empty((self.num_kv_heads, cap, self.head_dim), device=x.device, dtype=x.dtype)
                hi_buf = torch.empty((self.num_kv_heads, cap, self.head_dim), device=x.device, dtype=x.dtype)
                lo_buf[:, :n_pages].copy_(lo)
                hi_buf[:, :n_pages].copy_(hi)
                self.meta[layer_idx] = (lo_buf, hi_buf)
                self.meta_len[layer_idx] = n_pages
                return lo_buf[:, :n_pages], hi_buf[:, :n_pages]
            return lo, hi

        lo_buf, hi_buf = self.meta[layer_idx]
        cur_pages = self.meta_len[layer_idx]
        if (seq_len - 1) % page == 0:
            if cur_pages >= lo_buf.size(1):
                new_cap = lo_buf.size(1) + self.extra_pages
                new_lo = torch.empty((self.num_kv_heads, new_cap, self.head_dim), device=x.device, dtype=x.dtype)
                new_hi = torch.empty((self.num_kv_heads, new_cap, self.head_dim), device=x.device, dtype=x.dtype)
                new_lo[:, :cur_pages].copy_(lo_buf[:, :cur_pages])
                new_hi[:, :cur_pages].copy_(hi_buf[:, :cur_pages])
                lo_buf, hi_buf = new_lo, new_hi
                self.meta[layer_idx] = (lo_buf, hi_buf)
            lo_buf[:, cur_pages].copy_(x[:, -1])
            hi_buf[:, cur_pages].copy_(x[:, -1])
            cur_pages += 1
            self.meta_len[layer_idx] = cur_pages
        else:
            torch.minimum(lo_buf[:, cur_pages - 1], x[:, -1], out=lo_buf[:, cur_pages - 1])
            torch.maximum(hi_buf[:, cur_pages - 1], x[:, -1], out=hi_buf[:, cur_pages - 1])
        return lo_buf[:, :cur_pages], hi_buf[:, :cur_pages]

    def prefill(self, tokens: torch.Tensor, mode: str, page: int = 16, profile: bool = False):
        """Run chunked dense prefill, build sparse metadata, and install decode kernel."""
        self.meta = {}
        self.meta_len = {}
        self.static_pages = {}
        self.duo_retrieval_mask = {}
        self._obs_queries = {}
        self.compact_kv = {}
        self.reuse_step = {}
        self.page = page
        self.kind = mode.rstrip("0123456789")
        self.ratio = int(mode[len(self.kind) :] or 100) / 100.0
        self.use_fast_sdpa = self.kind in ("fast", "pyramid", "duo", "snapkv")
        self.offsets = torch.arange(page, device=tokens.device)

        need_obs = self.kind in ("snapkv", "duo")
        chunks = tokens.split(1536, dim=1)
        cache = None
        output = None
        for idx, chunk in enumerate(chunks):
            self.install(False, obs_capture=(need_obs and idx == len(chunks) - 1))
            output = self.m(input_ids=chunk, use_cache=True, past_key_values=cache, logits_to_keep=1)
            cache = output.past_key_values
        self.install(False, obs_capture=False)

        t_start = record_event(tokens.device) if profile else None
        if self.kind in ("cached", "fast", "pyramid", "duo"):
            for i, layer_cache in enumerate(cache.layers):
                self.bounds(layer_cache.keys, i, build=True)
        if need_obs:
            self._build_snapkv_and_duo_metadata(cache, tokens.size(1))
        if profile and t_start is not None:
            t_end = record_event(tokens.device)
            t_end.synchronize()
            self.build_ms = t_start.elapsed_time(t_end)
        else:
            self.build_ms = 0.0

        self.install(mode != "dense" or profile)
        assert output is not None
        return output.logits[0, -1], cache

    def step(self, token: torch.Tensor, cache):
        return self.m(
            input_ids=token.reshape(1, 1),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits[0, -1]


def validate(decoder: Decoder, tokens: torch.Tensor, output_path=None) -> list[dict]:
    """Verify full-budget Quest (cached100, recompute100, fast100) matches dense SDPA across a page boundary."""
    rows: list[dict] = []
    prefix_len = min(1535, tokens.size(1) - 4)
    x = tokens[:, :prefix_len]
    _, ref_cache = decoder.prefill(x, "dense")
    expected = [decoder.step(tok, ref_cache) for tok in tokens[0, prefix_len : prefix_len + 4]]

    for mode in ("cached100", "recompute100", "fast100"):
        _, cache = decoder.prefill(x, mode)
        for j, tok in enumerate(tokens[0, prefix_len : prefix_len + 4]):
            z = decoder.step(tok, cache)
            max_err = lambda a, b: float((a.float() - b.float()).abs().max())
            dk = [
                (layer_c.keys - ref_c.keys[:, :, : prefix_len + 1 + j]).abs().amax()
                for layer_c, ref_c in zip(cache.layers, ref_cache.layers)
            ]
            dv = [
                (layer_c.values - ref_c.values[:, :, : prefix_len + 1 + j]).abs().amax()
                for layer_c, ref_c in zip(cache.layers, ref_cache.layers)
            ]
            rec = {
                "mode": mode,
                "step": j + 1,
                "logits": max_err(z, expected[j]),
                "keys": float(torch.stack(dk).amax()),
                "values": float(torch.stack(dv).amax()),
                "argmax_equal": bool(z.argmax() == expected[j].argmax()),
            }
            if mode in ("cached100", "fast100"):
                for i, layer_c in enumerate(cache.layers):
                    n_p = decoder.meta_len[i]
                    low, high = decoder.meta[i][0][:, :n_p], decoder.meta[i][1][:, :n_p]
                    lo, hi = decoder.bounds(layer_c.keys, i, build=True)
                    assert torch.equal(low, lo) and torch.equal(high, hi)
            rows.append(rec)

    dump_json(output_path or (ROOT / "alignment.json"), rows)
    print("alignment", rows)
    assert all(max(r["logits"], r["keys"], r["values"]) < 0.01 and r["argmax_equal"] for r in rows)
    return rows


event = record_event
