"""Fast CPU smoke tests for the `spillkv` unified release package."""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from spillkv import DeepDynamicRouterB8, QFStreamReader, load_pretrained_router, read_document
from spillkv.cli import build_parser
from spillkv.qf_stream.backbone import _torch_gated_delta_rule, compute_yarn_inv_freq
from spillkv.qf_stream.reader import load_corpus_text
from spillkv.spillkv_router.sandbox_l3 import PlainTextL3Archive


def test_exports_and_cli_parser() -> None:
    assert callable(read_document)
    assert QFStreamReader is not None
    assert callable(load_pretrained_router)
    ap = build_parser()
    args = ap.parse_args(["./docs", "-q", "What is the answer?"])
    assert args.source == "./docs"
    assert args.question == "What is the answer?"
    assert args.l2_budget == 16384


def test_load_corpus_text_and_missing_path_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "a.txt").write_text("Alpha fact 123.", encoding="utf-8")
        (p / "b.md").write_text("Beta fact 456.", encoding="utf-8")
        combined = load_corpus_text(p)
        assert "Alpha fact 123." in combined
        assert "Beta fact 456." in combined
        assert "=== FILE: a.txt ===" in combined
    try:
        load_corpus_text("/nonexistent_path_spillkv_test_12345.txt")
        raise AssertionError("Expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_deep_dynamic_router_exact_param_counts_and_zero_filler_suppression() -> None:
    r9 = DeepDynamicRouterB8(hidden_dim=4096, bottleneck=48, key_dim=64).eval()
    r35 = DeepDynamicRouterB8(hidden_dim=2048, bottleneck=48, key_dim=64).eval()
    assert sum(p.numel() for p in r9.parameters()) == 265635
    assert sum(p.numel() for p in r35.parameters()) == 167331

    torch.manual_seed(0)
    x_deep = torch.randn(10 * 8, 4096)
    raw_logits, topic_keys = r9(x_deep, block_size=8)
    assert raw_logits.shape == (10,) and topic_keys.shape == (10, 64)
    assert torch.allclose(topic_keys.norm(dim=-1), torch.ones(10), atol=1e-4)

    # Explicitly verify Proposition 1: non-positive filler pages exert IDENTICALLY 0.0 suppression!
    same_keys = torch.nn.functional.normalize(torch.ones(6, 64), dim=-1)
    filler_logits = torch.tensor([2.5, -1.0, -0.5, 0.0, -3.0, -0.1])
    eff = r9.apply_causal_supersession(filler_logits, same_keys, min_gap=1)
    assert torch.allclose(eff[0], filler_logits[0], atol=1e-6), f"Filler suppressed page 0: {eff[0]} vs {filler_logits[0]}"

    # Positive later same-topic page MUST strictly suppress earlier page 0!
    override_logits = torch.tensor([2.5, -1.0, -0.5, 0.0, 2.5, -0.1])
    eff_ov = r9.apply_causal_supersession(override_logits, same_keys, min_gap=1)
    assert float(eff_ov[0]) < float(override_logits[0]) - 0.5


def test_plain_text_l3_archive_and_torch_gdn_fallback() -> None:
    arch = PlainTextL3Archive("line one\ndef target_fn(x):\n    return x + 42\nline four")
    hits = arch.search("target_fn")
    assert len(hits) == 1 and hits[0][0] == 2 and "return x + 42" in hits[0][1]

    inv, sc = compute_yarn_inv_freq(torch.ones(16), yarn_factor=1.0)
    assert sc == 1.0 and inv.shape == (16,)
    q = torch.randn(1, 4, 2, 8)
    k = torch.randn(1, 4, 2, 8)
    v = torch.randn(1, 4, 2, 8)
    g = -torch.ones(1, 4, 2) * 0.1
    b = torch.ones(1, 4, 2) * 0.5
    y, st = _torch_gated_delta_rule(q, k, v, g, b)
    assert y.shape == (1, 4, 2, 8) and st is not None and st.shape == (1, 2, 8, 8)


if __name__ == "__main__":
    test_exports_and_cli_parser()
    test_load_corpus_text_and_missing_path_raises()
    test_deep_dynamic_router_exact_param_counts_and_zero_filler_suppression()
    test_plain_text_l3_archive_and_torch_gdn_fallback()
    print("ALL SPILLKV RELEASE V2 SMOKE TESTS PASSED!")
