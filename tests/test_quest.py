"""Offline unit tests for qwen-quest-longcontext-profiling (no 3GB weights required)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import types
import unittest
from unittest import mock

import torch

from common import resolve_model_source
from quest import Decoder, pyramid_layer_ratio, sign_split_quest_scores

ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_model(num_layers: int, num_q: int, num_kv: int, head_dim: int):
    cfg = types.SimpleNamespace(
        num_hidden_layers=num_layers,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        hidden_size=num_q * head_dim,
        head_dim=head_dim,
        _attn_implementation="sdpa",
    )
    layers = [
        types.SimpleNamespace(self_attn=types.SimpleNamespace(forward=lambda *a, **kw: None))
        for _ in range(num_layers)
    ]
    return types.SimpleNamespace(config=cfg, model=types.SimpleNamespace(layers=layers), dtype=torch.float32)


class TestQuestDecoder(unittest.TestCase):
    def test_no_bom_and_valid_syntax(self) -> None:
        for py_file in ROOT.glob("*.py"):
            raw = py_file.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {py_file.name}")
            ast.parse(raw.decode("utf-8"))

    def test_resolve_model_source_without_hf_home(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            source, local_only = resolve_model_source("Qwen2.5-1.5B-Instruct")
            self.assertEqual(source, "Qwen/Qwen2.5-1.5B-Instruct")
            self.assertFalse(local_only)

    def test_dynamic_gqa_layouts_not_hardcoded(self) -> None:
        for layout in ([28, 12, 2, 128], [4, 8, 2, 32], [2, 6, 3, 16]):
            dummy = _make_dummy_model(*layout)
            dec = Decoder(dummy)
            self.assertEqual(dec.layout, layout)
            self.assertEqual(dec.group_size, layout[1] // layout[2])

    def test_incremental_bounds_bit_exact_across_page_boundary(self) -> None:
        torch.manual_seed(42)
        dummy = _make_dummy_model(2, 12, 2, 32)
        dec = Decoder(dummy)
        dec.page = 16
        dec.kind = "cached"

        # Prefill 31 tokens (just before page boundary at 32)
        k_full = torch.randn(1, 2, 36, 32)
        lo, hi = dec.bounds(k_full[:, :, :31, :], layer_idx=0, build=True)
        self.assertEqual(lo.shape, (2, 2, 32))

        # Incrementally step through tokens 32..36 (crossing page boundary at index 32)
        for seq_len in range(32, 37):
            lo_inc, hi_inc = dec.bounds(k_full[:, :, :seq_len, :], layer_idx=0, build=False)
            lo_ref, hi_ref = dec.bounds(k_full[:, :, :seq_len, :], layer_idx=0, build=True)
            self.assertTrue(torch.equal(lo_inc, lo_ref), f"min mismatch at seq_len={seq_len}")
            self.assertTrue(torch.equal(hi_inc, hi_ref), f"max mismatch at seq_len={seq_len}")

    def test_select_pages_always_keeps_sink_and_tail_and_full_budget(self) -> None:
        torch.manual_seed(7)
        dummy = _make_dummy_model(2, 8, 2, 16)
        dec = Decoder(dummy)
        dec.page = 16
        dec.kind = "cached"
        dec.ratio = 0.25

        k = torch.randn(1, 2, 128, 16)
        q = torch.randn(1, 8, 1, 16)
        lo, hi = dec.bounds(k, layer_idx=0, build=True)
        selected, keep, pages = dec.select_pages(q, lo, hi, seq_len=128)
        self.assertEqual(pages, 8)
        self.assertEqual(keep, 2)
        self.assertTrue((selected[:, 0] == 0).all())
        self.assertTrue((selected[:, -1] == pages - 1).all())

        # Full budget selects all pages in sorted order
        dec.ratio = 1.0
        selected_full, keep_full, _ = dec.select_pages(q, lo, hi, seq_len=128)
        self.assertEqual(keep_full, pages)
        expected = torch.arange(pages).expand(2, -1)
        self.assertTrue(torch.equal(selected_full, expected))

    def test_sign_split_gemm_matches_elementwise_quest_exactly(self) -> None:
        torch.manual_seed(99)
        q = torch.randn(1, 12, 1, 64)
        k = torch.randn(1, 2, 256, 64)
        dummy = _make_dummy_model(2, 12, 2, 64)
        dec = Decoder(dummy)
        dec.page = 16
        dec.kind = "fast"
        lo, hi = dec.bounds(k, layer_idx=0, build=True)
        fast_scores = sign_split_quest_scores(q, lo, hi, 2, 6, 64)
        qq = q.reshape(2, 6, 1, 64)
        ref_scores = torch.maximum(qq * lo[:, None], qq * hi[:, None]).sum(-1, dtype=torch.float32).amax(1)
        self.assertTrue(torch.allclose(fast_scores, ref_scores, atol=1e-4, rtol=1e-4))

    def test_pyramid_ratio_preserves_mean_budget(self) -> None:
        ratios = [pyramid_layer_ratio(i, 28, 0.25) for i in range(28)]
        self.assertAlmostEqual(sum(ratios) / len(ratios), 0.25, places=6)
        self.assertGreater(ratios[0], ratios[-1])


if __name__ == "__main__":
    unittest.main()
