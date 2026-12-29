"""Track 2 Write-Time DeepDynamicRouterB8 — EXACT trained architecture with strict=True checkpoint loading.

Matches the trained checkpoints hosted on `huggingface.co/SII-YmMao/SpillKV`:
  - `qwen35_9b_x23/step2_deep_dyn_router.pt`  (265,635 params = 0.0030% of Qwen3.5-9B, H=4096)
  - `qwen36_35b_x29/step2_deep_dyn_router.pt` (167,331 params = 0.00048% of Qwen3.6-35B-A3B, H=2048)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepDynamicRouterB8(nn.Module):
    """Taps 75%-depth residual stream (x23 on 9B, x29 on 35B-A3B) at L0 exit (B=8 page granularity).

    Outputs:
      - raw_logits: [P] scalar counterfactual retention score
      - topic_keys: [P, key_dim] L2-normalized semantic topic key for causal supersession
    """

    def __init__(self, hidden_dim: int = 4096, bottleneck: int = 48, key_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck = bottleneck
        self.key_dim = key_dim

        self.proj_h = nn.Linear(hidden_dim, bottleneck, bias=False)
        in_dim = bottleneck * 2  # mean + max over B=8 tokens -> 96
        self.norm = nn.LayerNorm(in_dim)
        self.conv1 = nn.Conv1d(in_dim, 96, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(96, 64, kernel_size=3, padding=1)
        self.head_logit = nn.Linear(64, 1)
        self.head_topic = nn.Linear(64, key_dim, bias=False)

        # Learnable supersession strength and cosine margin m0 in [0.35, 0.75]
        self.raw_alpha_sup = nn.Parameter(torch.tensor(2.9))
        self.raw_margin = nn.Parameter(torch.tensor(0.0))

        nn.init.normal_(self.proj_h.weight, std=0.02)
        nn.init.zeros_(self.head_logit.weight)
        nn.init.constant_(self.head_logit.bias, -2.0)
        nn.init.normal_(self.head_topic.weight, std=0.05)

    @property
    def alpha_sup(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_sup)

    @property
    def margin_m0(self) -> torch.Tensor:
        return 0.35 + 0.40 * torch.sigmoid(self.raw_margin)

    def forward(self, x_deep: torch.Tensor, block_size: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score a sequence of 75%-depth residual states `x_deep: [T, H]` in B=8-token pages."""
        P = x_deep.shape[0] // block_size
        h = self.proj_h(x_deep[: P * block_size].float()).view(P, block_size, self.bottleneck)
        feat = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)  # [P, 2*bottleneck]
        feat = self.norm(feat).transpose(0, 1).unsqueeze(0)  # [1, 2*bottleneck, P]
        z = F.gelu(self.conv1(feat))
        z = F.gelu(self.conv2(z)).squeeze(0).transpose(0, 1)  # [P, 64]
        raw_logits = self.head_logit(z).squeeze(-1)  # [P]
        topic_keys = F.normalize(self.head_topic(z), dim=-1, eps=1e-6)  # [P, key_dim]
        return raw_logits, topic_keys

    def apply_causal_supersession(
        self,
        raw_logits: torch.Tensor,  # [P]
        topic_keys: torch.Tensor,  # [P, D]
        min_gap: int = 3,
    ) -> torch.Tensor:
        """Strictly causal dynamic supersession: newer salient page j suppresses older same-topic page i.
        Non-positive-logit filler pages (s_j <= 0) exert identically 0.0 suppression."""
        P = raw_logits.shape[0]
        if P <= min_gap:
            return raw_logits
        sim = torch.matmul(topic_keys, topic_keys.transpose(0, 1))
        idx = torch.arange(P, device=raw_logits.device)
        causal_mask = (idx[:, None] - idx[None, :]) >= min_gap
        sal_j = 2.0 * F.relu(torch.sigmoid(raw_logits) - 0.5)
        pen_mat = F.relu(sim - self.margin_m0) * sal_j[:, None] * causal_mask.float()
        sup_i = self.alpha_sup * pen_mat.sum(dim=0)
        return raw_logits - sup_i


_HF_FILENAMES = {
    "9b": "qwen35_9b_x23/router_real.pt",
    "35b": "qwen36_35b_x29/router_real.pt",
    "9b_v2": "qwen35_9b_x23/step2_deep_dyn_router.pt",
    "35b_v2": "qwen36_35b_x29/step2_deep_dyn_router.pt",
}
_EXPECTED_PARAMS = {
    "9b": 265635,
    "35b": 167331,
    "9b_v2": 265635,
    "35b_v2": 167331,
}


def load_pretrained_router(
    repo_or_path: str = "SII-YmMao/SpillKV",
    variant: str = "9b",
    device: str = "cpu",
    token: Optional[str] = None,
) -> Tuple[DeepDynamicRouterB8, Dict[str, Any]]:
    """Load a frozen Track-2 `DeepDynamicRouterB8` checkpoint with `strict=True` verification."""
    v = variant.lower()
    if v not in _HF_FILENAMES:
        raise ValueError(f"Unsupported variant '{variant}'. Expected one of {list(_HF_FILENAMES)}.")

    p = Path(repo_or_path)
    if p.is_file():
        ckpt_path = p
    else:
        from huggingface_hub import hf_hub_download

        ckpt_path = Path(hf_hub_download(repo_id=repo_or_path, filename=_HF_FILENAMES[v], token=token))

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = ck.get("meta", {})
    sd = ck["state_dict"] if "state_dict" in ck else ck
    hidden_dim = int(sd["proj_h.weight"].shape[1]) if "proj_h.weight" in sd else int(meta.get("hidden_dim", 4096 if v == "9b" else 2048))
    bottleneck = int(sd["proj_h.weight"].shape[0]) if "proj_h.weight" in sd else int(meta.get("bottleneck", 48))
    key_dim = int(sd["head_topic.weight"].shape[0]) if "head_topic.weight" in sd else int(meta.get("key_dim", 64))

    router = DeepDynamicRouterB8(hidden_dim=hidden_dim, bottleneck=bottleneck, key_dim=key_dim)
    router.load_state_dict(sd, strict=True)  # Fail loudly on any key mismatch!
    n_params = sum(param.numel() for param in router.parameters())
    if v in _EXPECTED_PARAMS and hidden_dim in (4096, 2048):
        assert n_params == _EXPECTED_PARAMS[v], f"Expected {_EXPECTED_PARAMS[v]} params for {v}, got {n_params}"
    router.to(device).eval()
    for param in router.parameters():
        param.requires_grad_(False)
    return router, meta
