"""End-to-end CPU test for WriteTimeSession with 2D `[K_len, rotary_half]` RoPE (regression test for Codex P0-7)."""
import torch
import torch.nn as nn

from spillkv.spillkv_router.router import DeepDynamicRouterB8
from spillkv.spillkv_router.session import WriteTimeSession, _apply_rope


class _MockAttn(nn.Module):
    def __init__(self, h: int, nq: int, nkv: int, hd: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(h, nq * hd * 2, bias=False)
        self.k_proj = nn.Linear(h, nkv * hd, bias=False)
        self.v_proj = nn.Linear(h, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nq * hd, h, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()


class _MockLayer(nn.Module):
    def __init__(self, h: int, nq: int, nkv: int, hd: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(h)
        self.post_attention_layernorm = nn.LayerNorm(h)
        self.self_attn = _MockAttn(h, nq, nkv, hd)
        self.mlp = nn.Linear(h, h, bias=False)


class _MockEng:
    def __init__(self) -> None:
        h, nq, nkv, hd = 32, 4, 2, 8
        self.hidden_size = h
        self.n_layers = 2
        self.gdn_idx = []
        self.gdn_set = set()
        self.gqa_idx = [0, 1]
        self.gqa_nq, self.gqa_nkv, self.gqa_hd, self.gqa_o_in = nq, nkv, hd, nq * hd
        self.gdn_conv_dim = self.gdn_nv = self.gdn_hk = self.gdn_hv = 1
        self.layer_dev = [torch.device("cpu")] * 2
        self.embed_dev = self.norm_dev = self.head_dev = torch.device("cpu")
        self.layers = nn.ModuleList([_MockLayer(h, nq, nkv, hd) for _ in range(2)])
        self.lm = nn.Module()
        self.lm.embed_tokens = nn.Embedding(64, h)
        self.lm.norm = nn.LayerNorm(h)
        self.model = nn.Module()
        self.model.lm_head = nn.Linear(h, 64, bias=False)
        self.tok = None

    def get_rope(self, pos: torch.Tensor, dev: torch.device, dtype: torch.dtype = torch.float32):
        # Exact 2D [K_len, rotary_half] contract matching SpillQwen35BMoEEngine.get_rope!
        half = 2  # partial rotary dim (4 of 8)
        angles = torch.outer(pos.float(), torch.linspace(0.1, 1.0, half, device=dev))
        return angles.cos().to(dtype), angles.sin().to(dtype)


def test_apply_rope_2d_partial():
    x = torch.randn(1, 4, 10, 8)
    cos = torch.ones(10, 2)
    sin = torch.zeros(10, 2)
    out = _apply_rope(x, cos, sin)
    assert out.shape == x.shape
    assert torch.allclose(out, x)


def test_write_time_session_end_to_end_cpu():
    eng = _MockEng()
    rtr = DeepDynamicRouterB8(hidden_dim=32, bottleneck=8, key_dim=8)
    sess = WriteTimeSession(engine=eng, router=rtr, recent_w=16, max_pages=4, block_size=8, admit_thresh=-10.0)
    sess.tap_layer = 1
    sess.ingest_ids([1, 2, 3, 4], chunk_size=4, update_l2=False, is_sink=True)
    logits = sess.ingest_ids(list(range(5, 37)), chunk_size=16, update_l2=True, is_sink=False)
    assert logits.shape == (1, 64)
    assert sess.l2_tokens > 0
