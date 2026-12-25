"""Self-contained frozen hybrid backbone loader for Qwen3.5 / Qwen3.6 (GDN + GQA).

Zero external research-tree imports. Supports both HuggingFace Hub download and local paths.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def compute_yarn_inv_freq(
    base_inv_freq: torch.Tensor,
    yarn_factor: float = 1.0,
    orig_max_pos: int = 262144,
) -> Tuple[torch.Tensor, float]:
    """Compute RoPE inverse frequencies (with optional YaRN scaling for >orig_max_pos)."""
    if yarn_factor <= 1.0:
        return base_inv_freq, 1.0
    mscale = 0.1 * math.log(yarn_factor) + 1.0
    return base_inv_freq / yarn_factor, mscale


def _torch_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pure-PyTorch reference fallback for Gated DeltaNet recurrence when `fla` is not installed."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    qf = F.normalize(q.float(), dim=-1, eps=1e-6) if use_qk_l2norm_in_kernel else q.float()
    kf = F.normalize(k.float(), dim=-1, eps=1e-6) if use_qk_l2norm_in_kernel else k.float()
    vf = v.float()
    gf = g.float().exp()
    bf = beta.float()
    state = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, H, K, V), dtype=torch.float32, device=q.device)
    )
    outs = []
    scale = K ** -0.5
    for t in range(T):
        state = state * gf[:, t, :, None, None]
        kt = kf[:, t]  # [B, H, K]
        vt = vf[:, t]  # [B, H, V]
        bt = bf[:, t, :, None]  # [B, H, 1]
        pred = torch.einsum("bhk,bhkv->bhv", kt, state)
        delta = (vt - pred) * bt
        state = state + torch.einsum("bhk,bhv->bhkv", kt, delta)
        yt = torch.einsum("bhk,bhkv->bhv", qf[:, t] * scale, state)
        outs.append(yt)
    y = torch.stack(outs, dim=1).to(q.dtype)
    return y, (state if output_final_state else None)


class SpillQwen35BMoEEngine:
    """Frozen BF16 inference engine for Qwen3.5 / Qwen3.6 hybrid (GDN + GQA) backbones."""

    def __init__(
        self,
        model_path: str,
        device_map: Optional[object] = None,
        local_files_only: bool = False,
    ):
        if device_map is None:
            device_map = {"": 0} if torch.cuda.is_available() else "cpu"

        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map=device_map,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        ).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.lm = getattr(self.model.model, "language_model", self.model.model)
        self.layers = self.lm.layers
        self.n_layers = len(self.layers)
        self.gdn_idx = [i for i, ly in enumerate(self.layers) if hasattr(ly, "linear_attn")]
        self.gqa_idx = [i for i, ly in enumerate(self.layers) if hasattr(ly, "self_attn")]
        self.gdn_set = set(self.gdn_idx)
        self.gqa_set = set(self.gqa_idx)
        self.layer_dev = [next(ly.parameters()).device for ly in self.layers]
        self.embed_dev = self.lm.embed_tokens.weight.device
        self.norm_dev = self.lm.norm.weight.device
        self.head_dev = self.model.lm_head.weight.device
        self.hidden_size = int(self.lm.config.hidden_size)
        self.orig_max_pos = int(self.lm.config.max_position_embeddings)

        gdn0 = self.layers[self.gdn_idx[0]].linear_attn
        sa0 = self.layers[self.gqa_idx[0]].self_attn
        self.gdn_k_dim = int(gdn0.key_dim)
        self.gdn_v_dim = int(gdn0.value_dim)
        self.gdn_conv_dim = int(gdn0.conv1d.weight.shape[0])
        self.gdn_hk = int(gdn0.head_k_dim)
        self.gdn_hv = int(gdn0.head_v_dim)
        self.gdn_nk = int(gdn0.num_k_heads)
        self.gdn_nv = int(gdn0.num_v_heads)
        self.gdn_rep = self.gdn_nv // self.gdn_nk
        self.gqa_hd = int(sa0.head_dim)
        self.gqa_nq = int(sa0.q_proj.out_features) // (2 * self.gqa_hd)
        self.gqa_nkv = int(sa0.k_proj.out_features) // self.gqa_hd
        self.gqa_o_in = self.gqa_nq * self.gqa_hd

        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
            self.chunk_rule = chunk_gated_delta_rule
            self.recurrent_rule = fused_recurrent_gated_delta_rule
            self.using_fla = True
        except ImportError:
            self.chunk_rule = _torch_gated_delta_rule
            self.recurrent_rule = _torch_gated_delta_rule
            self.using_fla = False

        self.base_inv_freq = self.lm.rotary_emb.inv_freq.float().cpu()
        self.base_rope_scale = float(self.lm.rotary_emb.attention_scaling)
        self.refresh_gdn_caches()

    @torch.no_grad()
    def refresh_gdn_caches(self) -> None:
        self.rates: Dict[int, torch.Tensor] = {}
        self.biases: Dict[int, torch.Tensor] = {}
        self.long_heads_12: Dict[int, torch.Tensor] = {}
        for i in self.gdn_idx:
            gdn = self.layers[i].linear_attn
            rate = gdn.A_log.float().clamp(-8.0, 4.0).exp()
            self.rates[i] = -rate
            self.biases[i] = gdn.dt_bias.float()
            decay = rate * F.softplus(self.biases[i])
            self.long_heads_12[i] = (-decay).topk(min(12, self.gdn_nv)).indices.sort().values

    def get_rope(
        self, positions: torch.Tensor, device: torch.device, yarn_factor: float = 1.0, dtype=torch.bfloat16
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_f, mscale = compute_yarn_inv_freq(self.base_inv_freq.to(device), yarn_factor, self.orig_max_pos)
        angles = positions.float()[:, None] * inv_f[None, :]
        scale = self.base_rope_scale * mscale
        return (angles.cos() * scale).to(dtype), (angles.sin() * scale).to(dtype)

    def _conv_step(self, x: torch.Tensor, state: torch.Tensor, conv) -> torch.Tensor:
        padded = F.pad(x, (3, 0))
        padded[..., :3].copy_(state[..., 1:])
        state.copy_(padded[..., -4:])
        return F.silu(F.conv1d(padded, conv.weight, conv.bias, groups=conv.groups))

    def _mlp_step(self, layer, h_norm: torch.Tensor) -> torch.Tensor:
        out = layer.mlp(h_norm)
        return out[0] if isinstance(out, tuple) else out
