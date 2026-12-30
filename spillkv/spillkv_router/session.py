"""Self-contained Mode A (Write-Time Retention + L3 Lookup) Inference Session.

Implements the exact bounded-working-memory Mode A stack on top of `SpillQwen35BMoEEngine`:
  - Fixed sink + sliding window L0 (`recent_w`) on GPU
  - Zero-extra-pass 75%-depth residual tap (`x23` on 9B, `x29` on 35B-A3B) at L0 exit
  - `DeepDynamicRouterB8` page scoring (`B=8`) + strictly causal topic supersession + empty gating
  - Bounded L2 KV cache (`max_pages=43`, 344 tokens) + lossless plain-text L3 archive (`PlainTextL3Archive`)
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from spillkv.qf_stream.backbone import SpillQwen35BMoEEngine
from spillkv.spillkv_router.router import DeepDynamicRouterB8, load_pretrained_router
from spillkv.spillkv_router.sandbox_l3 import PlainTextL3Archive

_WORD_RE = re.compile(r"[a-z0-9]+")


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply partial/full rotary embedding matching `SpillQwen35BMoEEngine.get_rope` (2D `[L, half]`)."""
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    half = cos.shape[-1]
    a, b = x[..., :half], x[..., half : 2 * half]
    rot = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
    if 2 * half < x.shape[-1]:
        return torch.cat([rot, x[..., 2 * half :]], dim=-1)
    return rot


def _bm25_chunks(text: str, query: str, chunk_chars: int = 2400, top_k: int = 5) -> str:
    parts = re.split(r"(?=\[Session \d+ \|)", text)
    chunks: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= chunk_chars:
            chunks.append(p)
        else:
            for st in range(0, len(p), chunk_chars):
                chunks.append(p[st : st + chunk_chars])
    if not chunks:
        return ""
    docs = [_WORD_RE.findall(c.lower()) for c in chunks]
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, N)
    df: Counter[str] = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    q_terms = _WORD_RE.findall(query.lower())
    scored: List[Tuple[float, int]] = []
    for idx, d in enumerate(docs):
        tf = Counter(d)
        dl = len(d)
        sc = 0.0
        for w in q_terms:
            if w in tf:
                idf = math.log((N - df[w] + 0.5) / (df[w] + 0.5) + 1.0)
                f = tf[w]
                sc += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / max(1.0, avgdl)))
        scored.append((sc, idx))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = sorted(scored[:top_k], key=lambda x: x[1])
    return "\n\n---\n\n".join(chunks[idx] for sc, idx in chosen if sc > 0.0)


class WriteTimeSession:
    """End-to-end Mode A bounded-working-memory session (`router_real.pt` + L3 archive).

    Example:
        >>> sess = WriteTimeSession("Qwen/Qwen3.5-9B", router_variant="9b")
        >>> sess.ingest_text(long_conversation_history)
        >>> ans = sess.ask("What brand are my favorite running shoes?", use_bm25=True)
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen3.5-9B",
        router_repo_or_path: Optional[str] = "SII-YmMao/SpillKV",
        router_variant: str = "9b",
        recent_w: int = 16384,
        max_pages: int = 43,
        admit_thresh: float = 0.0,
        recency_decay: float = 0.004,
        block_size: int = 8,
        min_gap: int = 3,
        engine: Optional[SpillQwen35BMoEEngine] = None,
        router: Optional[DeepDynamicRouterB8] = None,
    ):
        self.eng = engine if engine is not None else SpillQwen35BMoEEngine(model_path)
        self.tok = self.eng.tok
        self.recent_w = int(recent_w)
        self.max_pages = int(max_pages)
        self.admit_thresh = float(admit_thresh)
        self.recency_decay = float(recency_decay)
        self.block_size = int(block_size)
        self.min_gap = int(min_gap)

        if router is not None:
            self.router: Optional[DeepDynamicRouterB8] = router
            self.tap_layer = 23 if self.eng.hidden_size == 4096 else 29
        elif router_repo_or_path is not None:
            self.router, meta = load_pretrained_router(
                router_repo_or_path, variant=router_variant, device=str(self.eng.layer_dev[min(23, self.eng.n_layers - 1)])
            )
            self.tap_layer = int(meta.get("tap_layer", 23 if self.eng.hidden_size == 4096 else 29))
            self.router.to(self.eng.layer_dev[self.tap_layer])
        else:
            self.router = None
            self.tap_layer = 23 if self.eng.hidden_size == 4096 else 29

        self.reset()

    def reset(self) -> None:
        self.conv_states = {
            i: torch.zeros((1, self.eng.gdn_conv_dim, 4), dtype=torch.bfloat16, device=self.eng.layer_dev[i])
            for i in self.eng.gdn_idx
        }
        self.gdn_states = {
            i: torch.zeros((1, self.eng.gdn_nv, self.eng.gdn_hk, self.eng.gdn_hv), dtype=torch.float32, device=self.eng.layer_dev[i])
            for i in self.eng.gdn_idx
        }
        self.gqa_sink: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {i: None for i in self.eng.gqa_idx}
        self.gqa_l2: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {i: None for i in self.eng.gqa_idx}
        self.gqa_l0: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {i: None for i in self.eng.gqa_idx}
        self._xdeep_buf: Optional[torch.Tensor] = None
        self.l2_raw_logits: Optional[torch.Tensor] = None
        self.l2_eff_logits: Optional[torch.Tensor] = None
        self.l2_keys: Optional[torch.Tensor] = None
        self.l2_page_pos: Optional[torch.Tensor] = None
        self._page_cursor = 0
        self.n_sink = 0
        self.archive_text = ""
        self.archive: Optional[PlainTextL3Archive] = None

    @property
    def l2_tokens(self) -> int:
        g0 = self.eng.gqa_idx[0]
        return 0 if self.gqa_l2[g0] is None else int(self.gqa_l2[g0][0].shape[2])

    @torch.inference_mode()
    def _evict_from_l0(self, n_ex: int, update_l2: bool) -> None:
        if n_ex <= 0:
            return
        if not update_l2 or self.router is None or self.max_pages <= 0:
            for i in self.eng.gqa_idx:
                k, v = self.gqa_l0[i]
                self.gqa_l0[i] = (k[:, :, n_ex:].contiguous(), v[:, :, n_ex:].contiguous())
            if self._xdeep_buf is not None:
                self._xdeep_buf = self._xdeep_buf[n_ex:].contiguous()
            return

        B = self.block_size
        n_pages = n_ex // B
        if n_pages <= 0:
            return
        n_use = n_pages * B
        dev_r = self.eng.layer_dev[self.tap_layer]
        x_ex = self._xdeep_buf[:n_use].to(dev_r)
        self._xdeep_buf = self._xdeep_buf[n_use:].contiguous()
        new_raw, new_keys = self.router(x_ex, block_size=B)
        new_pos = torch.arange(self._page_cursor, self._page_cursor + n_pages, device=dev_r, dtype=torch.long)
        self._page_cursor += n_pages

        # Decay existing L2 logits slightly and run strictly causal supersession
        if self.l2_raw_logits is not None and self.l2_raw_logits.numel() > 0:
            old_raw = self.l2_raw_logits - self.recency_decay * n_pages
            all_raw = torch.cat([old_raw, new_raw], dim=0)
            all_keys = torch.cat([self.l2_keys, new_keys], dim=0)
            all_pos = torch.cat([self.l2_page_pos, new_pos], dim=0)
            n_old = old_raw.numel()
        else:
            all_raw, all_keys, all_pos, n_old = new_raw, new_keys, new_pos, 0

        eff = self.router.apply_causal_supersession(all_raw, all_keys, min_gap=self.min_gap)
        keep_idx = torch.nonzero(eff > self.admit_thresh, as_tuple=False).squeeze(-1)
        if keep_idx.numel() > self.max_pages:
            top = torch.topk(eff[keep_idx], k=self.max_pages).indices
            keep_idx = torch.sort(keep_idx[top]).values

        # Update L2 KV tensors across all GQA layers
        if keep_idx.numel() == 0:
            for i in self.eng.gqa_idx:
                self.gqa_l2[i] = None
                k, v = self.gqa_l0[i]
                self.gqa_l0[i] = (k[:, :, n_use:].contiguous(), v[:, :, n_use:].contiguous())
            self.l2_raw_logits = self.l2_eff_logits = self.l2_keys = self.l2_page_pos = None
            return

        tok_idx_list = [int(p) * B + o for p in keep_idx.tolist() for o in range(B)]
        for i in self.eng.gqa_idx:
            k0, v0 = self.gqa_l0[i]
            k_ex, v_ex = k0[:, :, :n_use], v0[:, :, :n_use]
            self.gqa_l0[i] = (k0[:, :, n_use:].contiguous(), v0[:, :, n_use:].contiguous())
            if self.gqa_l2[i] is not None:
                k_cat = torch.cat([self.gqa_l2[i][0], k_ex], dim=2)
                v_cat = torch.cat([self.gqa_l2[i][1], v_ex], dim=2)
            else:
                k_cat, v_cat = k_ex, v_ex
            t_idx = torch.tensor(tok_idx_list, device=k_cat.device, dtype=torch.long)
            self.gqa_l2[i] = (k_cat.index_select(2, t_idx).contiguous(), v_cat.index_select(2, t_idx).contiguous())

        self.l2_raw_logits = all_raw[keep_idx].detach()
        self.l2_eff_logits = eff[keep_idx].detach()
        self.l2_keys = all_keys[keep_idx].detach()
        self.l2_page_pos = all_pos[keep_idx].detach()

    @torch.inference_mode()
    def ingest_ids(self, token_ids: List[int], chunk_size: int = 1024, update_l2: bool = True, is_sink: bool = False) -> torch.Tensor:
        last_logits = None
        for st in range(0, len(token_ids), chunk_size):
            seg = token_ids[st : st + chunk_size]
            L = len(seg)
            x = self.eng.lm.embed_tokens(torch.tensor([seg], dtype=torch.long, device=self.eng.embed_dev))
            for i, ly in enumerate(self.eng.layers):
                dev = self.eng.layer_dev[i]
                if x.device != dev:
                    x = x.to(dev)
                if i in self.eng.gdn_set:
                    x = self._step_gdn(i, ly, x)
                else:
                    x = self._step_gqa(i, ly, x, is_sink=is_sink)
                if (not is_sink) and i == self.tap_layer:
                    tap = x[0].detach()
                    self._xdeep_buf = tap if self._xdeep_buf is None else torch.cat([self._xdeep_buf, tap], dim=0)
            if not is_sink:
                g0 = self.eng.gqa_idx[0]
                l0_len = 0 if self.gqa_l0[g0] is None else int(self.gqa_l0[g0][0].shape[2])
                if l0_len > self.recent_w:
                    n_ex = ((l0_len - self.recent_w) // self.block_size) * self.block_size
                    if n_ex > 0:
                        self._evict_from_l0(n_ex, update_l2=update_l2)
            if x.device != self.eng.norm_dev:
                x = x.to(self.eng.norm_dev)
            last_logits = self.eng.model.lm_head(self.eng.lm.norm(x[:, -1:, :]).to(self.eng.head_dev))[:, 0, :]
        return last_logits

    def _step_gdn(self, i: int, ly: Any, x: torch.Tensor) -> torch.Tensor:
        res = x
        h = ly.input_layernorm(x)
        la = ly.linear_attn
        B, T, _ = h.shape
        qkv = la.in_proj_qkv(h)
        z = la.in_proj_z(h).reshape(B, T, -1, la.head_v_dim)
        b = la.in_proj_b(h)
        a = la.in_proj_a(h)
        cs = self.conv_states[i]
        w = la.conv1d.weight.squeeze(1)
        x_cat = torch.cat([cs, qkv.transpose(1, 2)], dim=-1)
        self.conv_states[i] = x_cat[:, :, -4:].contiguous()
        conv_out = F.silu(F.conv1d(x_cat, w.unsqueeze(1), la.conv1d.bias, groups=w.shape[0])[:, :, -T:]).transpose(1, 2)
        q, k, v = torch.split(conv_out, [self.eng.gdn_k_dim, self.eng.gdn_k_dim, self.eng.gdn_v_dim], dim=-1)
        q = q.reshape(B, T, self.eng.gdn_nk, self.eng.gdn_hk).repeat_interleave(self.eng.gdn_rep, dim=2)
        k = k.reshape(B, T, self.eng.gdn_nk, self.eng.gdn_hk).repeat_interleave(self.eng.gdn_rep, dim=2)
        v = v.reshape(B, T, self.eng.gdn_nv, self.eng.gdn_hv)
        g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias.float())
        beta = b.sigmoid()
        y, new_st = self.eng.chunk_rule(q, k, v, g=g, beta=beta, initial_state=self.gdn_states[i], output_final_state=True, use_qk_l2norm_in_kernel=True)
        self.gdn_states[i] = new_st.detach()
        y = la.norm(y.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
        x = res + la.out_proj(y)
        return x + ly.mlp(ly.post_attention_layernorm(x))

    def _step_gqa(self, i: int, ly: Any, x: torch.Tensor, is_sink: bool) -> torch.Tensor:
        res = x
        h = ly.input_layernorm(x)
        sa = ly.self_attn
        B, L, _ = h.shape
        qg = sa.q_proj(h).view(B, L, self.eng.gqa_nq, self.eng.gqa_hd * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        q = sa.q_norm(q).transpose(1, 2)
        k = sa.k_norm(sa.k_proj(h).view(B, L, self.eng.gqa_nkv, self.eng.gqa_hd)).transpose(1, 2)
        v = sa.v_proj(h).view(B, L, self.eng.gqa_nkv, self.eng.gqa_hd).transpose(1, 2)
        if is_sink:
            self.gqa_sink[i] = (k, v) if self.gqa_sink[i] is None else (torch.cat([self.gqa_sink[i][0], k], dim=2), torch.cat([self.gqa_sink[i][1], v], dim=2))
            k_all, v_all = self.gqa_sink[i]
        else:
            self.gqa_l0[i] = (k, v) if self.gqa_l0[i] is None else (torch.cat([self.gqa_l0[i][0], k], dim=2), torch.cat([self.gqa_l0[i][1], v], dim=2))
            parts_k = [t[0] for t in (self.gqa_sink[i], self.gqa_l2[i], self.gqa_l0[i]) if t is not None]
            parts_v = [t[1] for t in (self.gqa_sink[i], self.gqa_l2[i], self.gqa_l0[i]) if t is not None]
            k_all, v_all = torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)
        K_len = k_all.shape[2]
        cos, sin = self.eng.get_rope(torch.arange(K_len, device=h.device, dtype=torch.long), h.device, dtype=q.dtype)
        q_rot = _apply_rope(q, cos[K_len - L :], sin[K_len - L :])
        k_rot = _apply_rope(k_all, cos, sin)
        k_rep = k_rot.repeat_interleave(self.eng.gqa_nq // self.eng.gqa_nkv, dim=1)
        v_rep = v_all.repeat_interleave(self.eng.gqa_nq // self.eng.gqa_nkv, dim=1)
        if L == 1:
            attn_out = F.scaled_dot_product_attention(q_rot, k_rep, v_rep, is_causal=False)
        else:
            mask = torch.ones((L, K_len), dtype=torch.bool, device=h.device)
            past = K_len - L
            mask[:, past:] = torch.tril(torch.ones((L, L), dtype=torch.bool, device=h.device))
            attn_out = F.scaled_dot_product_attention(q_rot, k_rep, v_rep, attn_mask=mask)
        out = attn_out.transpose(1, 2).contiguous().view(B, L, self.eng.gqa_o_in) * torch.sigmoid(gate.reshape(B, L, self.eng.gqa_o_in))
        x = res + sa.o_proj(out)
        return x + ly.mlp(ly.post_attention_layernorm(x))

    def ingest_text(self, history_text: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Stream an arbitrarily long conversation/history through bounded Mode A memory."""
        self.reset()
        sys_txt = system_prompt or (
            "<|im_start|>system\nYou are a helpful personal assistant with long-term memory. "
            "Answer concisely and accurately based on the conversation history and any retrieved archive excerpts.<|im_end|>\n"
            "<|im_start|>user\nConversation history:\n"
        )
        sys_ids = self.tok.encode(sys_txt, add_special_tokens=False)
        self.n_sink = len(sys_ids)
        self.ingest_ids(sys_ids, chunk_size=max(512, len(sys_ids)), update_l2=False, is_sink=True)
        self.archive_text = history_text
        self.archive = PlainTextL3Archive(history_text)
        ctx_ids = self.tok.encode(history_text, add_special_tokens=False)
        self.ingest_ids(ctx_ids, chunk_size=1024, update_l2=True, is_sink=False)
        return {"context_tokens": len(ctx_ids), "l2_tokens": self.l2_tokens, "recent_w": self.recent_w}

    @torch.inference_mode()
    def ask(self, question: str, use_bm25: bool = True, bm25_topk: int = 5, max_new_tokens: int = 128) -> str:
        """Answer a question using retained Mode A L2 KV + optional BM25 archive lookup."""
        ret = _bm25_chunks(self.archive_text, question, top_k=bm25_topk) if (use_bm25 and self.archive_text) else ""
        prefix = f"\n\n[Retrieved Archive Excerpts]\n{ret}\n\n" if ret else "\n\n"
        q_str = f"{prefix}Question: {question}\nAnswer concisely:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = self.tok.encode(q_str, add_special_tokens=False)
        lg = self.ingest_ids(q_ids, chunk_size=256, update_l2=False, is_sink=False)
        eos = {self.tok.eos_token_id} if self.tok.eos_token_id is not None else set()
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos.add(im_end)
        gen: List[int] = []
        for _ in range(max_new_tokens):
            nxt = int(lg[0].float().argmax(dim=-1).item())
            if nxt in eos:
                break
            gen.append(nxt)
            lg = self.ingest_ids([nxt], chunk_size=1, update_l2=False, is_sink=False)
        return self.tok.decode(gen, skip_special_tokens=True).strip()
