#!/usr/bin/env python3
"""Neural Streaming Read into Elastic L2 KV (O(1) HBM) — Core Engine.

Strictly isolated in `neural-streaming-memory/`. Reads `SpillQwen35BMoEEngine`
and helpers from `overflow-hybrid-kv/src` (read-only via PYTHONPATH).

Supports:
  1. Full KV baseline (no tool, Fair-Decode)
  2. Query-Conditioned Streaming Read with O(1) HBM:
     Layout: [Sink | (optional Pinned-Q) | Elastic L2 (<= B_L2, chronological) | L0 stream (<= W_L0)]
     Scorers (zero-train):
       - `x2q_raw`:      chunk X -> Pinned-Q raw attention mass (upper GQA layers)
       - `x2q_sinkfree`: chunk X -> Pinned-Q attention excluding Sink, top-k heads/toks
       - `qprobe_attn`:  shadow reverse probe Q_probe -> chunk X attention (matches [Doc|Q] prior!)
       - `qprobe_yesno`: chunk-level Yes/No relevance logit * qprobe_attn page scores
  3. Direct L2 decode (`K_raw` RoPE re-indexed, zero re-prefill) vs Clean Re-prefill
     of the exact selected pages (isolates KV splicing & GDN drift from selector quality).
  4. Classical BM25 RAG baseline over identical page_size chunks for honest comparison.
"""
from __future__ import annotations

import gc
import math
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def _rotate_half_inplace(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """Apply rotary embedding in-place to leading 2*half dims of t [B, H, L, D]."""
    half = cos.shape[-1]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    a = t[..., :half].clone()
    b = t[..., half : 2 * half].clone()
    t[..., :half] = a * c - b * s
    t[..., half : 2 * half] = b * c + a * s


def _sdpa_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal SDPA for q [1, nq, Lq, D] attending to k, v [1, nkv, Lk, D] where Lk >= Lq."""
    Lq = q.shape[2]
    Lk = k.shape[2]
    if Lq == 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
    if Lq == Lk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    # Prefix of length (Lk - Lq) is fully visible; last Lq tokens are causal.
    prefix = Lk - Lq
    mask = torch.ones((Lq, Lk), dtype=torch.bool, device=q.device)
    mask[:, prefix:] = torch.tril(torch.ones((Lq, Lq), dtype=torch.bool, device=q.device))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


def _compute_cross_attn_weights(
    q_rot: torch.Tensor,      # [1, nq, Lq, D]
    k_rot: torch.Tensor,      # [1, nkv, Lk, D]
    target_start: int,
    target_end: int,
    sink_len: int = 0,
    exclude_sink: bool = True,
) -> torch.Tensor:
    """Compute exact softmax attention mass from q_rot onto k_rot[:, :, target_start:target_end].

    Returns tensor of shape [nq, Lq, target_end - target_start] in float32.
    Memory-safe: only materializes logits for [nq, Lq, Lk] when Lq * Lk is small (e.g. Lq<=256 or Lk<=12K);
    for large Lq (e.g. chunk C=2048), tiles over Lq in strips of 256!
    """
    _, nq, Lq, D = q_rot.shape
    nkv = k_rot.shape[1]
    Lk = k_rot.shape[2]
    rep = nq // nkv
    k_exp = k_rot.repeat_interleave(rep, dim=1) if rep > 1 else k_rot  # [1, nq, Lk, D]
    scale = 1.0 / math.sqrt(D)
    prefix = Lk - Lq
    t_len = target_end - target_start
    out = torch.empty((nq, Lq, t_len), dtype=torch.float32, device=q_rot.device)

    strip = 256
    for s0 in range(0, Lq, strip):
        s1 = min(Lq, s0 + strip)
        qs = q_rot[0, :, s0:s1, :]  # [nq, strip, D]
        logits = torch.matmul(qs.float(), k_exp[0].float().transpose(-1, -2)) * scale  # [nq, strip, Lk]
        # Apply causal mask for positions >= prefix
        q_pos = torch.arange(prefix + s0, prefix + s1, device=q_rot.device)[:, None]  # [strip, 1]
        k_pos = torch.arange(Lk, device=q_rot.device)[None, :]                        # [1, Lk]
        causal_bad = k_pos > q_pos
        logits.masked_fill_(causal_bad[None, :, :], float("-inf"))
        if exclude_sink and sink_len > 0:
            # Exclude sink tokens (unless target itself overlaps sink)
            mask_s = min(sink_len, target_start)
            if mask_s > 0:
                logits[:, :, :mask_s] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        out[:, s0:s1, :] = probs[:, :, target_start:target_end]
    return out


class BM25PageRetriever:
    """Fast pure-Python BM25 retriever over fixed-token pages (strong zero-GPU baseline)."""

    _STOP = {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
        "be", "been", "being", "that", "this", "it", "for", "on", "with", "as", "by",
        "at", "from", "but", "not", "which", "what", "who", "whom", "whose", "where",
        "when", "why", "how", "select", "single", "best", "option", "output", "only",
        "letter", "following", "based", "context", "above", "question", "answer",
    }

    @classmethod
    def _tok(cls, text: str) -> List[str]:
        return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in cls._STOP]

    @classmethod
    def select_pages(
        cls,
        tok: Any,
        ctx_ids: List[int],
        query: str,
        page_size: int = 128,
        max_pages: int = 64,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> Tuple[List[int], List[float]]:
        n_pages = math.ceil(len(ctx_ids) / page_size)
        if n_pages <= max_pages:
            return list(range(n_pages)), [1.0] * n_pages
        q_terms = cls._tok(query)
        if not q_terms:
            return list(range(max_pages)), [0.0] * max_pages
        q_set = set(q_terms)

        page_tfs: List[Counter] = []
        page_lens: List[int] = []
        df: Counter = Counter()
        for p in range(n_pages):
            seg = ctx_ids[p * page_size : (p + 1) * page_size]
            words = cls._tok(tok.decode(seg, skip_special_tokens=True))
            tf = Counter(words)
            page_tfs.append(tf)
            page_lens.append(max(1, len(words)))
            for w in (q_set & tf.keys()):
                df[w] += 1

        avgdl = sum(page_lens) / max(1, len(page_lens))
        scores: List[float] = []
        for p in range(n_pages):
            sc = 0.0
            tf = page_tfs[p]
            dl = page_lens[p]
            for w in q_terms:
                f = tf.get(w, 0)
                if f <= 0:
                    continue
                idf = math.log((n_pages - df[w] + 0.5) / (df[w] + 0.5) + 1.0)
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
            scores.append(sc)

        top_idx = sorted(range(n_pages), key=lambda i: scores[i], reverse=True)[:max_pages]
        top_idx.sort()  # Chronological order!
        return top_idx, scores


class NeuralStreamingSession:
    """O(1) HBM Query-Conditioned Neural Streaming Engine for Qwen3.5 / Qwen3.6 Hybrid Models."""

    def __init__(self, eng: Any):
        self.eng = eng
        self.tok = eng.tok
        self.gdn_idx = eng.gdn_idx
        self.gdn_set = eng.gdn_set
        self.gqa_idx = eng.gqa_idx
        self.gqa_set = eng.gqa_set
        self.layer_dev = eng.layer_dev
        self.embed_dev = eng.embed_dev
        self.norm_dev = eng.norm_dev
        self.head_dev = eng.head_dev
        self.vocab_size = int(eng.model.lm_head.weight.shape[0])
        # Upper half of GQA layers carry the sharpest semantic/retrieval attention heads
        self.score_gqa_layers = set(self.gqa_idx[len(self.gqa_idx) // 2 :])
        self._rope_cache: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.reset()

    def reset(self) -> None:
        self.conv_states: Dict[int, torch.Tensor] = {}
        self.gdn_states: Dict[int, torch.Tensor] = {}
        for i in self.gdn_idx:
            dev = self.layer_dev[i]
            self.conv_states[i] = torch.zeros(
                (1, self.eng.gdn_conv_dim, 4), dtype=torch.bfloat16, device=dev
            )
            self.gdn_states[i] = torch.zeros(
                (1, self.eng.gdn_nv, self.eng.gdn_hk, self.eng.gdn_hv), dtype=torch.float32, device=dev
            )
        # Prefix segments stored as unrotated K_raw, V: [1, nkv, L, hd]
        self.kv_sink: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {i: None for i in self.gqa_idx}
        self.kv_pinq: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {i: None for i in self.gqa_idx}
        self.kv_l2: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {i: None for i in self.gqa_idx}
        self.kv_l0: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {i: None for i in self.gqa_idx}
        self.l2_page_ids: List[int] = []
        self.l2_page_scores: List[float] = []
        self.l2_page_lens: List[int] = []
        self.pos = 0

    def _get_rope_compact(self, dev: torch.device, K_len: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        ckey = (dev, K_len)
        if ckey not in self._rope_cache:
            if len(self._rope_cache) > 64:
                self._rope_cache.clear()
            self._rope_cache[ckey] = self.eng.get_rope(
                torch.arange(K_len, device=dev, dtype=torch.long), dev, yarn_factor=1.0, dtype=dtype
            )
        return self._rope_cache[ckey]

    def _snapshot_gdn(self) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        cs = {i: self.conv_states[i].clone() for i in self.gdn_idx}
        gs = {i: self.gdn_states[i].clone() for i in self.gdn_idx}
        return cs, gs

    def _restore_gdn(self, snap: Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]) -> None:
        cs, gs = snap
        for i in self.gdn_idx:
            self.conv_states[i].copy_(cs[i])
            self.gdn_states[i].copy_(gs[i])

    @torch.inference_mode()
    def _forward_chunk(
        self,
        token_ids: List[int],
        store_into: str = "l0",  # "sink" | "pinq" | "l0" | "shadow"
        score_mode: Optional[str] = None,  # None | "x2q_raw" | "x2q_sinkfree" | "qprobe_attn"
        q_target_span: Optional[Tuple[int, int]] = None,  # (start, end) in combined KV
        exclude_sink_in_score: bool = True,
    ) -> Tuple[torch.Tensor, Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]], Optional[torch.Tensor]]:
        """Forward a single chunk against [Sink | PinQ | L2 | L0 | chunk].

        Returns:
          last_logits: [1, vocab]
          chunk_kv:    {gqa_i: (k_raw, v)} for just this chunk (if store_into == "shadow" or needed)
          tok_scores:  [target_len] or [L] float32 attention scores aggregated across score_gqa_layers
        """
        ids = torch.tensor([token_ids], dtype=torch.long)
        L = ids.shape[1]
        x = self.eng.lm.embed_tokens(ids.to(self.embed_dev))
        chunk_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        score_accum: Optional[torch.Tensor] = None
        n_score_layers = 0

        for i, layer in enumerate(self.eng.layers):
            dev = self.layer_dev[i]
            if x.device != dev:
                x = x.to(dev)
            xn = layer.input_layernorm(x)

            if i in self.gdn_set:
                gdn = layer.linear_attn
                raw = gdn.in_proj_qkv(xn).transpose(1, 2)
                cv = self.eng._conv_step(raw, self.conv_states[i], gdn.conv1d).transpose(1, 2)
                q, k, v = cv.split((self.eng.gdn_k_dim, self.eng.gdn_k_dim, self.eng.gdn_v_dim), dim=-1)
                q = q.reshape(1, L, self.eng.gdn_nk, self.eng.gdn_hk).repeat_interleave(self.eng.gdn_rep, dim=2)
                k = k.reshape(1, L, self.eng.gdn_nk, self.eng.gdn_hk).repeat_interleave(self.eng.gdn_rep, dim=2)
                v = v.reshape(1, L, self.eng.gdn_nv, self.eng.gdn_hv)
                beta = gdn.in_proj_b(xn).float().sigmoid_()
                g = self.eng.rates[i] * F.softplus(gdn.in_proj_a(xn).float() + self.eng.biases[i])
                rule = self.eng.recurrent_rule if L == 1 else self.eng.chunk_rule
                y, st_out = rule(
                    q, k, v, g=g, beta=beta,
                    initial_state=self.gdn_states[i],
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                self.gdn_states[i] = st_out.float()
                z = gdn.in_proj_z(xn).reshape(-1, self.eng.gdn_hv)
                attn = gdn.out_proj(gdn.norm(y.reshape(-1, self.eng.gdn_hv), z).reshape(1, L, self.eng.gdn_v_dim))
            else:
                sa = layer.self_attn
                q, gate = sa.q_proj(xn).view(1, L, self.eng.gqa_nq, 2 * self.eng.gqa_hd).chunk(2, dim=-1)
                q = sa.q_norm(q).transpose(1, 2)
                k_raw = sa.k_norm(sa.k_proj(xn).view(1, L, self.eng.gqa_nkv, self.eng.gqa_hd)).transpose(1, 2)
                v = sa.v_proj(xn).view(1, L, self.eng.gqa_nkv, self.eng.gqa_hd).transpose(1, 2)

                pk_l, pv_l = [], []
                len_s = 0
                if self.kv_sink[i] is not None:
                    pk_l.append(self.kv_sink[i][0]); pv_l.append(self.kv_sink[i][1])
                    len_s = self.kv_sink[i][0].shape[2]
                if self.kv_pinq[i] is not None:
                    pk_l.append(self.kv_pinq[i][0]); pv_l.append(self.kv_pinq[i][1])
                if self.kv_l2[i] is not None:
                    pk_l.append(self.kv_l2[i][0]); pv_l.append(self.kv_l2[i][1])
                if self.kv_l0[i] is not None:
                    pk_l.append(self.kv_l0[i][0]); pv_l.append(self.kv_l0[i][1])
                pk_l.append(k_raw); pv_l.append(v)

                k_raw_tot = torch.cat(pk_l, dim=2)
                v_tot = torch.cat(pv_l, dim=2)
                K_len = k_raw_tot.shape[2]

                cos_all, sin_all = self._get_rope_compact(dev, K_len, x.dtype)
                k_rot = k_raw_tot.clone()
                _rotate_half_inplace(k_rot, cos_all, sin_all)
                _rotate_half_inplace(q, cos_all[K_len - L :], sin_all[K_len - L :])

                out = _sdpa_causal(q, k_rot, v_tot)

                # Optional zero-train attention scoring on upper GQA layers
                if score_mode is not None and i in self.score_gqa_layers and q_target_span is not None:
                    ts, te = q_target_span
                    if te > ts:
                        # attn_w: [nq, L, te - ts]
                        attn_w = _compute_cross_attn_weights(
                            q, k_rot, ts, te,
                            sink_len=len_s,
                            exclude_sink=exclude_sink_in_score,
                        )
                        if score_mode in ("x2q_raw", "x2q_sinkfree"):
                            # Each token in chunk L attends to fixed-length PinQ span [ts:te]
                            per_head = attn_w.sum(dim=-1)  # [nq, L]
                            k_h = min(4, per_head.shape[0])
                            layer_sc = per_head.topk(k_h, dim=0).values.mean(dim=0).cpu()  # [L]
                        elif score_mode == "x2q_l2chain":
                            # Length-invariant dual score:
                            #   sum over PinQ + 0.5 * top-8 sharp peak over L2_acc (prevents L2-length bias!)
                            q_len = int(getattr(self, "_cur_q_core_len", te - ts))
                            q_len = max(1, min(q_len, attn_w.shape[-1]))
                            per_head_q = attn_w[:, :, :q_len].sum(dim=-1)  # [nq, L]
                            k_h = min(4, per_head_q.shape[0])
                            sc_q = per_head_q.topk(k_h, dim=0).values.mean(dim=0)
                            if attn_w.shape[-1] > q_len:
                                l2_w = attn_w[:, :, q_len:]
                                k_l2 = min(8, l2_w.shape[-1])
                                per_head_l2 = l2_w.topk(k_l2, dim=-1).values.sum(dim=-1)  # [nq, L]
                                sc_l2 = per_head_l2.topk(k_h, dim=0).values.mean(dim=0)
                                layer_sc = (sc_q + 0.5 * sc_l2).cpu()
                            else:
                                layer_sc = sc_q.cpu()
                        elif score_mode == "qprobe_attn":
                            # Q_probe tokens (L) attend to chunk X span [ts:te]
                            per_head = attn_w.sum(dim=1)  # [nq, target_len]
                            k_h = min(4, per_head.shape[0])
                            layer_sc = per_head.topk(k_h, dim=0).values.mean(dim=0).cpu()  # [target_len]
                        else:
                            layer_sc = None
                        if layer_sc is not None:
                            score_accum = layer_sc if score_accum is None else (score_accum + layer_sc)
                            n_score_layers += 1

                if store_into == "sink":
                    if self.kv_sink[i] is None:
                        self.kv_sink[i] = (k_raw.clone(), v.clone())
                    else:
                        self.kv_sink[i] = (
                            torch.cat([self.kv_sink[i][0], k_raw], dim=2),
                            torch.cat([self.kv_sink[i][1], v], dim=2),
                        )
                elif store_into == "pinq":
                    if self.kv_pinq[i] is None:
                        self.kv_pinq[i] = (k_raw.clone(), v.clone())
                    else:
                        self.kv_pinq[i] = (
                            torch.cat([self.kv_pinq[i][0], k_raw], dim=2),
                            torch.cat([self.kv_pinq[i][1], v], dim=2),
                        )
                elif store_into == "l0":
                    if self.kv_l0[i] is None:
                        self.kv_l0[i] = (k_raw.clone(), v.clone())
                    else:
                        self.kv_l0[i] = (
                            torch.cat([self.kv_l0[i][0], k_raw], dim=2),
                            torch.cat([self.kv_l0[i][1], v], dim=2),
                        )
                elif store_into == "return":
                    chunk_kv[i] = (k_raw.clone(), v.clone())
                # "shadow": discard KV completely

                attn = sa.o_proj((out.transpose(1, 2) * gate.sigmoid()).reshape(1, L, self.eng.gqa_o_in))

            x = x + attn
            x = x + self.eng._mlp_step(layer, layer.post_attention_layernorm(x))

        if store_into != "shadow":
            self.pos += L
        if x.device != self.norm_dev:
            x = x.to(self.norm_dev)
        last_logits = self.eng.model.lm_head(self.eng.lm.norm(x[:, -1:, :]).to(self.head_dev))[:, 0, :]
        if score_accum is not None and n_score_layers > 0:
            score_accum = score_accum / float(n_score_layers)
        return last_logits, (chunk_kv if store_into == "return" else None), score_accum

    @torch.inference_mode()
    def ingest_plain(
        self,
        token_ids: List[int],
        store_into: str = "l0",
        chunk_size: int = 2048,
        max_l0: Optional[int] = None,
    ) -> torch.Tensor:
        """Ingest tokens in chunks without scoring."""
        last_logits = None
        for st in range(0, len(token_ids), chunk_size):
            seg = token_ids[st : st + chunk_size]
            last_logits, _, _ = self._forward_chunk(seg, store_into=store_into)
            if store_into == "l0" and max_l0 is not None:
                gqa0 = self.gqa_idx[0]
                if self.kv_l0[gqa0] is not None and self.kv_l0[gqa0][0].shape[2] > max_l0:
                    for i in self.gqa_idx:
                        k, v = self.kv_l0[i]
                        self.kv_l0[i] = (k[:, :, -max_l0:].clone(), v[:, :, -max_l0:].clone())
        return last_logits

    def _absorb_pages_into_l2(
        self,
        new_page_ids: List[int],
        new_page_scores: List[float],
        new_page_lens: List[int],
        new_chunk_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        max_l2_pages: int,
        refreshed_l2_scores: Optional[List[float]] = None,
    ) -> None:
        """Merge candidate pages from current chunk into chronological Elastic L2 pool (capped at max_l2_pages)."""
        all_ids = self.l2_page_ids + new_page_ids
        old_scores = refreshed_l2_scores if refreshed_l2_scores is not None else self.l2_page_scores
        all_scores = old_scores + new_page_scores
        all_lens = self.l2_page_lens + new_page_lens

        # Build token offset ranges for every page in concatenated [old_l2 | new_chunk]
        offsets: List[Tuple[int, int]] = []
        cur = 0
        for ln in all_lens:
            offsets.append((cur, cur + ln))
            cur += ln

        n_tot = len(all_ids)
        if n_tot <= max_l2_pages:
            keep_pos = list(range(n_tot))
        else:
            # Keep top max_l2_pages by score, then sort by page_id (chronological!)
            top_pos = sorted(range(n_tot), key=lambda idx: all_scores[idx], reverse=True)[:max_l2_pages]
            keep_pos = sorted(top_pos, key=lambda idx: all_ids[idx])

        # Gather token indices once on CPU, then index each GQA layer
        tok_idx_list: List[int] = []
        for idx in keep_pos:
            s, e = offsets[idx]
            tok_idx_list.extend(range(s, e))
        tok_idx_cpu = torch.tensor(tok_idx_list, dtype=torch.long)

        for i in self.gqa_idx:
            ck_new, cv_new = new_chunk_kv[i]
            if self.kv_l2[i] is None:
                ck_all, cv_all = ck_new, cv_new
            else:
                ck_all = torch.cat([self.kv_l2[i][0], ck_new], dim=2)
                cv_all = torch.cat([self.kv_l2[i][1], cv_new], dim=2)
            tidx = tok_idx_cpu.to(ck_all.device)
            self.kv_l2[i] = (ck_all[:, :, tidx].clone(), cv_all[:, :, tidx].clone())

        self.l2_page_ids = [all_ids[idx] for idx in keep_pos]
        self.l2_page_scores = [all_scores[idx] for idx in keep_pos]
        self.l2_page_lens = [all_lens[idx] for idx in keep_pos]

    @torch.inference_mode()
    def stream_read_document(
        self,
        sys_ids: List[int],
        ctx_ids: List[int],
        query_text: str,
        scorer: str = "qprobe_attn",  # "x2q_raw" | "x2q_sinkfree" | "x2q_l2chain" | "qprobe_attn" | "qprobe_yesno"
        pin_query: bool = False,
        page_size: int = 128,
        chunk_size: int = 2048,
        max_l2_toks: int = 8192,
        include_l2_in_probe: bool = True,
        reset_gdn_after_scan: bool = False,
    ) -> Dict[str, Any]:
        """Single-pass O(1)-HBM Query-Conditioned Streaming Read over ctx_ids.

        Populates self.kv_l2 with the top max_l2_toks pages in chronological order,
        and clears self.kv_l0 at the end of the scan so the caller can immediately
        append [Re-ask Q] and decode (Direct L2) or re-prefill the selected pages!
        """
        t0 = time.perf_counter()
        self.reset()
        max_l2_pages = max(1, max_l2_toks // page_size)

        # 1. Ingest Sink (system prompt)
        self.ingest_plain(sys_ids, store_into="sink", chunk_size=max(512, len(sys_ids)))
        len_s = self.kv_sink[self.gqa_idx[0]][0].shape[2]

        # 2. Optionally ingest Pinned-Q into prefix
        len_pinq = 0
        q_core_span = None
        if pin_query or scorer in ("x2q_raw", "x2q_sinkfree", "x2q_l2chain", "dual_qprobe", "dual_rescore"):
            pinq_prefix = self.tok.encode("Focus Question:\n", add_special_tokens=False)
            pinq_body = self.tok.encode(query_text, add_special_tokens=False)
            pinq_suffix = self.tok.encode("\n\nContext:\n", add_special_tokens=False)
            pinq_ids = pinq_prefix + pinq_body + pinq_suffix
            self.ingest_plain(pinq_ids, store_into="pinq", chunk_size=max(512, len(pinq_ids)))
            len_pinq = len(pinq_ids)
            # Score specifically on the core question tokens (skip boilerplate prefix/suffix!)
            q_core_span = (len_s + len(pinq_prefix), len_s + len(pinq_prefix) + len(pinq_body))

        # Prepare shadow probe token IDs if needed
        probe_ids: List[int] = []
        yes_id = no_id = -1
        if scorer in ("qprobe_attn", "qprobe_rescore", "dual_qprobe", "dual_rescore"):
            probe_ids = self.tok.encode(
                f"\n\nQuestion: {query_text}\nRelevant details from the passage above:",
                add_special_tokens=False,
            )
        elif scorer == "qprobe_yesno":
            probe_ids = self.tok.encode(
                f"\n\nQuestion: {query_text}\nDoes the passage above contain information useful to answer this question? Answer Yes or No:",
                add_special_tokens=False,
            )
            y_ids = self.tok.encode(" Yes", add_special_tokens=False)
            n_ids = self.tok.encode(" No", add_special_tokens=False)
            yes_id = y_ids[0] if y_ids else -1
            no_id = n_ids[0] if n_ids else -1

        all_page_scores: Dict[int, float] = {}
        chunk_gate_logits: List[float] = []
        n_chunks = math.ceil(len(ctx_ids) / chunk_size)
        gqa0 = self.gqa_idx[0]

        for c_idx in range(n_chunks):
            st = c_idx * chunk_size
            ed = min(len(ctx_ids), st + chunk_size)
            seg = ctx_ids[st:ed]
            L = len(seg)
            refreshed_l2_scores: Optional[List[float]] = None

            if scorer in ("x2q_raw", "x2q_sinkfree", "x2q_l2chain"):
                self._cur_q_core_len = q_core_span[1] - q_core_span[0]
                if scorer == "x2q_l2chain":
                    # Attend to [PinQ_core ... end_of_L2] with length-invariant top-8 peak over L2!
                    len_l2_now = self.kv_l2[gqa0][0].shape[2] if self.kv_l2[gqa0] is not None else 0
                    target_span = (q_core_span[0], len_s + len_pinq + len_l2_now)
                else:
                    target_span = q_core_span
                _, chunk_kv, tok_sc = self._forward_chunk(
                    seg,
                    store_into="return",
                    score_mode=scorer,
                    q_target_span=target_span,
                    exclude_sink_in_score=(scorer != "x2q_raw"),
                )
            else:
                # Forward chunk into L0 temporarily so shadow Q_probe can attend to it!
                for i in self.gqa_idx:
                    self.kv_l0[i] = None
                self._forward_chunk(seg, store_into="l0", score_mode=None)
                chunk_kv = {i: self.kv_l0[i] for i in self.gqa_idx}

                # Compute exact span inside [Sink | (PinQ) | (L2) | L0]
                saved_l2 = None
                saved_pinq = None
                if not include_l2_in_probe:
                    saved_l2 = {i: self.kv_l2[i] for i in self.gqa_idx}
                    for i in self.gqa_idx:
                        self.kv_l2[i] = None
                # For Dual-Channel QF-Stream: temporarily hide PinQ during shadow Q_probe
                # so verbatim copy-heads on PinQ cannot hijack Q_probe -> L0_chunk attention!
                eff_len_pinq = len_pinq
                if scorer in ("dual_qprobe", "dual_rescore"):
                    saved_pinq = {i: self.kv_pinq[i] for i in self.gqa_idx}
                    for i in self.gqa_idx:
                        self.kv_pinq[i] = None
                    eff_len_pinq = 0

                len_l2_now = self.kv_l2[gqa0][0].shape[2] if self.kv_l2[gqa0] is not None else 0
                if scorer in ("dual_rescore", "qprobe_rescore"):
                    # Same-denominator Online Re-scoring: score BOTH existing L2 pages AND new L0_chunk
                    # inside the exact same softmax pass (zero extra forward FLOPs, eliminates early-chunk bias!)
                    probe_span = (len_s + eff_len_pinq, len_s + eff_len_pinq + len_l2_now + L)
                else:
                    probe_span = (len_s + eff_len_pinq + len_l2_now, len_s + eff_len_pinq + len_l2_now + L)

                # Shadow forward of Q_probe: snapshot GDN, run shadow, restore GDN!
                gdn_snap = self._snapshot_gdn()
                probe_logits, _, tok_sc = self._forward_chunk(
                    probe_ids,
                    store_into="shadow",
                    score_mode="qprobe_attn",
                    q_target_span=probe_span,
                    exclude_sink_in_score=True,
                )
                self._restore_gdn(gdn_snap)
                if saved_pinq is not None:
                    self.kv_pinq = saved_pinq
                if saved_l2 is not None:
                    self.kv_l2 = saved_l2

                # Clear L0 right after absorbing
                for i in self.gqa_idx:
                    self.kv_l0[i] = None

                if scorer in ("dual_rescore", "qprobe_rescore"):
                    # Split tok_sc [len_l2_now + L] into fresh L2 page scores + new chunk token scores
                    refreshed_l2_scores = []
                    cur_off = 0
                    for p_len in self.l2_page_lens:
                        seg_l2 = tok_sc[cur_off : cur_off + p_len]
                        k_t = min(16, seg_l2.shape[0])
                        refreshed_l2_scores.append(float(seg_l2.topk(k_t).values.mean().item()))
                        cur_off += p_len
                    assert cur_off == len_l2_now, f"L2 rescore len mismatch: {cur_off} vs {len_l2_now}"
                    tok_sc = tok_sc[len_l2_now:]

                if scorer == "qprobe_yesno" and yes_id >= 0 and no_id >= 0:
                    yn_diff = float((probe_logits[0, yes_id].float() - probe_logits[0, no_id].float()).item())
                    chunk_gate_logits.append(yn_diff)
                    gate_prob = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, yn_diff))))
                    tok_sc = tok_sc * (0.25 + 0.75 * gate_prob)

            # Aggregate token scores into page_size pages
            p_ids: List[int] = []
            p_scs: List[float] = []
            p_lens: List[int] = []
            base_pid = st // page_size
            for off in range(0, L, page_size):
                p_end = min(L, off + page_size)
                p_len = p_end - off
                pid = base_pid + (off // page_size)
                seg_sc = tok_sc[off:p_end]
                # Use top-16 tokens mean in each page so a crisp relevant sentence isn't diluted by boilerplate!
                k_t = min(16, seg_sc.shape[0])
                sc_val = float(seg_sc.topk(k_t).values.mean().item())
                p_ids.append(pid)
                p_scs.append(sc_val)
                p_lens.append(p_len)
                all_page_scores[pid] = sc_val

            self._absorb_pages_into_l2(
                p_ids, p_scs, p_lens, chunk_kv,
                max_l2_pages=max_l2_pages,
                refreshed_l2_scores=refreshed_l2_scores,
            )

        # Ensure L0 is empty at end of scan
        for i in self.gqa_idx:
            self.kv_l0[i] = None

        # Optional B1 causal ablation: wipe streamed L1 GDN recurrent states before decoding
        if reset_gdn_after_scan:
            for i in self.gdn_idx:
                self.conv_states[i].zero_()
                self.gdn_states[i].zero_()

        scan_s = time.perf_counter() - t0
        l2_toks = self.kv_l2[gqa0][0].shape[2] if self.kv_l2[gqa0] is not None else 0
        return {
            "scan_s": round(scan_s, 3),
            "n_chunks": n_chunks,
            "l2_pages": len(self.l2_page_ids),
            "l2_toks": int(l2_toks),
            "selected_page_ids": list(self.l2_page_ids),
            "selected_page_scores": [round(s, 6) for s in self.l2_page_scores],
            "chunk_gate_logits": [round(g, 3) for g in chunk_gate_logits],
        }

    @torch.inference_mode()
    def _build_decode_cache(self, extra_slots: int) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]], int]:
        """Pre-rotate [Sink | PinQ | L2 | L0] AND precompute RoPE tables ONCE for the entire decode."""
        k_bufs: Dict[int, torch.Tensor] = {}
        v_bufs: Dict[int, torch.Tensor] = {}
        rope_bufs: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
        prefix_len = 0
        for i in self.gqa_idx:
            pk_l, pv_l = [], []
            for seg in (self.kv_sink[i], self.kv_pinq[i], self.kv_l2[i], self.kv_l0[i]):
                if seg is not None:
                    pk_l.append(seg[0])
                    pv_l.append(seg[1])
            dev = self.layer_dev[i]
            dtype = pk_l[0].dtype if pk_l else torch.bfloat16
            K0 = sum(t.shape[2] for t in pk_l) if pk_l else 0
            prefix_len = K0
            cap = K0 + extra_slots
            if dev not in rope_bufs:
                rope_bufs[dev] = self.eng.get_rope(
                    torch.arange(cap, device=dev, dtype=torch.long), dev, yarn_factor=1.0, dtype=dtype
                )
            cos_cap, sin_cap = rope_bufs[dev]
            kb = torch.empty((1, self.eng.gqa_nkv, cap, self.eng.gqa_hd), dtype=dtype, device=dev)
            vb = torch.empty((1, self.eng.gqa_nkv, cap, self.eng.gqa_hd), dtype=dtype, device=dev)
            if K0 > 0:
                k_rot = torch.cat(pk_l, dim=2).clone()
                _rotate_half_inplace(k_rot, cos_cap[:K0], sin_cap[:K0])
                kb[:, :, :K0, :].copy_(k_rot)
                vb[:, :, :K0, :].copy_(torch.cat(pv_l, dim=2))
            k_bufs[i] = kb
            v_bufs[i] = vb
        return k_bufs, v_bufs, rope_bufs, prefix_len

    @torch.inference_mode()
    def _decode_step_fast(
        self,
        token_ids: List[int],
        k_bufs: Dict[int, torch.Tensor],
        v_bufs: Dict[int, torch.Tensor],
        rope_bufs: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]],
        cur_len: int,
    ) -> Tuple[torch.Tensor, int]:
        """Zero-H2D-stall forward step writing directly into pre-rotated KV buffers."""
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.embed_dev)
        L = ids.shape[1]
        x = self.eng.lm.embed_tokens(ids)
        new_len = cur_len + L

        for i, layer in enumerate(self.eng.layers):
            dev = self.layer_dev[i]
            if x.device != dev:
                x = x.to(dev)
            xn = layer.input_layernorm(x)

            if i in self.gdn_set:
                gdn = layer.linear_attn
                raw = gdn.in_proj_qkv(xn).transpose(1, 2)
                cv = self.eng._conv_step(raw, self.conv_states[i], gdn.conv1d).transpose(1, 2)
                q, k, v = cv.split((self.eng.gdn_k_dim, self.eng.gdn_k_dim, self.eng.gdn_v_dim), dim=-1)
                q = q.reshape(1, L, self.eng.gdn_nk, self.eng.gdn_hk).repeat_interleave(self.eng.gdn_rep, dim=2)
                k = k.reshape(1, L, self.eng.gdn_nk, self.eng.gdn_hk).repeat_interleave(self.eng.gdn_rep, dim=2)
                v = v.reshape(1, L, self.eng.gdn_nv, self.eng.gdn_hv)
                beta = gdn.in_proj_b(xn).float().sigmoid_()
                g = self.eng.rates[i] * F.softplus(gdn.in_proj_a(xn).float() + self.eng.biases[i])
                rule = self.eng.recurrent_rule if L == 1 else self.eng.chunk_rule
                y, st_out = rule(
                    q, k, v, g=g, beta=beta,
                    initial_state=self.gdn_states[i],
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                self.gdn_states[i] = st_out.float()
                z = gdn.in_proj_z(xn).reshape(-1, self.eng.gdn_hv)
                attn = gdn.out_proj(gdn.norm(y.reshape(-1, self.eng.gdn_hv), z).reshape(1, L, self.eng.gdn_v_dim))
            else:
                sa = layer.self_attn
                q, gate = sa.q_proj(xn).view(1, L, self.eng.gqa_nq, 2 * self.eng.gqa_hd).chunk(2, dim=-1)
                q = sa.q_norm(q).transpose(1, 2)
                k_new = sa.k_norm(sa.k_proj(xn).view(1, L, self.eng.gqa_nkv, self.eng.gqa_hd)).transpose(1, 2)
                v_new = sa.v_proj(xn).view(1, L, self.eng.gqa_nkv, self.eng.gqa_hd).transpose(1, 2)

                cos_cap, sin_cap = rope_bufs[dev]
                cos_n = cos_cap[cur_len:new_len]
                sin_n = sin_cap[cur_len:new_len]
                _rotate_half_inplace(k_new, cos_n, sin_n)
                _rotate_half_inplace(q, cos_n, sin_n)

                k_bufs[i][:, :, cur_len:new_len, :].copy_(k_new)
                v_bufs[i][:, :, cur_len:new_len, :].copy_(v_new)
                out = _sdpa_causal(q, k_bufs[i][:, :, :new_len, :], v_bufs[i][:, :, :new_len, :])
                attn = sa.o_proj((out.transpose(1, 2) * gate.sigmoid()).reshape(1, L, self.eng.gqa_o_in))

            x = x + attn
            x = x + self.eng._mlp_step(layer, layer.post_attention_layernorm(x))

        self.pos += L
        if x.device != self.norm_dev:
            x = x.to(self.norm_dev)
        last_logits = self.eng.model.lm_head(self.eng.lm.norm(x[:, -1:, :]).to(self.head_dev))[:, 0, :]
        return last_logits, new_len

    @torch.inference_mode()
    def fair_decode(
        self,
        prompt_ids: List[int],
        max_total_toks: int = 2048,
        reserve_ans: int = 256,
        temp: float = 0.6,
        top_p: float = 0.95,
        rep_pen: float = 1.05,
        seed: int = 1042,
        max_l0_decode: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Exact Fair-Decode matching stage22r_lbv2_aalcr_eval.py (no-tool mode), with fast pre-rotated KV."""
        t0 = time.perf_counter()
        tok = self.tok
        gen_rng = torch.Generator(device=self.head_dev).manual_seed(seed)

        eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        think_close_tok = tok.convert_tokens_to_ids("</think>")
        think_open_tok = tok.convert_tokens_to_ids("<think>")
        ban_force_ids = [
            tid for tid in (think_open_tok,)
            if isinstance(tid, int) and 0 <= tid < self.vocab_size
        ]

        rep_scale = torch.ones(self.vocab_size, dtype=torch.float32, device=self.head_dev)
        exempt_set = set(tok.encode("<think></think>\nFinal Answer: ", add_special_tokens=False))

        def _sample_1(logits_1d: torch.Tensor) -> int:
            lg = logits_1d.float()
            if rep_pen > 1.0:
                lg = torch.where(lg > 0, lg / rep_scale, lg * rep_scale)
            if temp <= 0.0:
                return int(lg.argmax(dim=-1).item())
            lg = lg / temp
            # Fast top-256 nucleus sampling (zero CPU-GPU sync from seen_mask.any() or full-vocab sort!)
            k_cap = min(256, lg.shape[-1])
            top_v, top_i = torch.topk(lg, k=k_cap, sorted=True)
            probs = torch.softmax(top_v, dim=-1)
            cs = torch.cumsum(probs, dim=-1)
            keep = cs <= top_p
            keep[0] = True
            probs = torch.where(keep, probs, torch.zeros_like(probs))
            probs = probs / probs.sum().clamp_min(1e-12)
            pick = torch.multinomial(probs, 1, generator=gen_rng)
            return int(top_i[pick].item())

        # Pre-allocate rotated KV + RoPE tables ONCE (eliminates 14,000 H2D stalls per item!)
        extra_slots = len(prompt_ids) + max_total_toks + reserve_ans + 128
        k_bufs, v_bufs, rope_bufs, cur_len = self._build_decode_cache(extra_slots)

        gqa0 = self.gqa_idx[0]
        kv_s = self.kv_sink[gqa0][0].shape[2] if self.kv_sink[gqa0] is not None else 0
        kv_p = self.kv_pinq[gqa0][0].shape[2] if self.kv_pinq[gqa0] is not None else 0
        kv_l2 = self.kv_l2[gqa0][0].shape[2] if self.kv_l2[gqa0] is not None else 0

        lg = None
        for st in range(0, len(prompt_ids), 512):
            lg, cur_len = self._decode_step_fast(prompt_ids[st : st + 512], k_bufs, v_bufs, rope_bufs, cur_len)

        main_budget = max(64, max_total_toks - reserve_ans)
        seg_ids: List[int] = []
        seen_close = False
        hit_eos = False
        gen_toks = 0
        force_gen_toks = 0

        for _ in range(main_budget):
            nxt = _sample_1(lg[0])
            seg_ids.append(nxt)
            if rep_pen > 1.0 and nxt not in exempt_set:
                rep_scale[nxt] = rep_pen
            gen_toks += 1
            if nxt == think_close_tok:
                seen_close = True
            if nxt in eos_ids:
                hit_eos = True
                break
            lg, cur_len = self._decode_step_fast([nxt], k_bufs, v_bufs, rope_bufs, cur_len)

        raw_with_special = tok.decode(seg_ids, skip_special_tokens=False)
        if "</think>" in raw_with_special:
            seen_close = True
            cand = raw_with_special.split("</think>")[-1]
            cand = re.sub(r"<\|[^>]+\|>", "", cand).strip()
        else:
            cand = ""

        if hit_eos and seen_close and cand:
            final_ans = cand
            stop_reason = "eos"
            natural_eos = True
        else:
            stop_reason = "force_close_unclosed" if not seen_close else "force_close_empty"
            force_suf = "\n</think>\nFinal Answer: " if not seen_close else "\nFinal Answer: "
            f_ids = tok.encode(force_suf, add_special_tokens=False)
            lg, cur_len = self._decode_step_fast(f_ids, k_bufs, v_bufs, rope_bufs, cur_len)
            ans_ids: List[int] = []
            for _ in range(reserve_ans):
                f_lg = lg[0].float().clone()
                for b_id in ban_force_ids:
                    f_lg[b_id] = -1e9
                nxt = int(f_lg.argmax(dim=-1).item())
                ans_ids.append(nxt)
                force_gen_toks += 1
                if nxt in eos_ids:
                    break
                lg, cur_len = self._decode_step_fast([nxt], k_bufs, v_bufs, rope_bufs, cur_len)
            final_ans = re.sub(r"<\|[^>]+\|>", "", tok.decode(ans_ids, skip_special_tokens=True)).strip()
            natural_eos = False

        del k_bufs, v_bufs, rope_bufs
        return {
            "ans": final_ans,
            "gen_toks": gen_toks,
            "force_gen_toks": force_gen_toks,
            "stop_reason": stop_reason,
            "natural_eos": natural_eos,
            "kv_toks_end": int(cur_len),
            "kv_breakdown": {"sink": kv_s, "pinq": kv_p, "l2": kv_l2, "l0": max(0, cur_len - kv_s - kv_p - kv_l2)},
            "decode_s": round(time.perf_counter() - t0, 3),
        }


def gather_selected_tokens(ctx_ids: List[int], page_ids: List[int], page_size: int = 128) -> List[int]:
    """Gather exact raw token IDs for chronological page_ids with brief gap markers omitted (pure contiguous tokens)."""
    out: List[int] = []
    for pid in sorted(page_ids):
        out.extend(ctx_ids[pid * page_size : (pid + 1) * page_size])
    return out


def _self_test() -> None:
    # 1. Test cross-attention mask & sink exclusion on synthetic tensors
    torch.manual_seed(0)
    q = torch.randn(1, 8, 4, 16)
    k = torch.randn(1, 2, 20, 16)
    # Put huge attention sink at position 0..3 and strong match at 6..10
    k[:, :, 0:4, :] = q[:, :2, :1, :].mean(dim=2, keepdim=True) * 20.0
    w_raw = _compute_cross_attn_weights(q, k, 6, 10, sink_len=4, exclude_sink=False)
    w_sf = _compute_cross_attn_weights(q, k, 6, 10, sink_len=4, exclude_sink=True)
    assert w_raw.shape == (8, 4, 4)
    assert w_sf.sum() > w_raw.sum(), f"Expected sink-free mass {w_sf.sum():.4f} > raw {w_raw.sum():.4f}"

    # 2. Test BM25 page retriever
    class _DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            vocab = ["alpha", "beta", "revenue", "ebitda", "cloud", "filler", "routine", "log"]
            return " ".join(vocab[i % len(vocab)] for i in ids)

    ctx = [5, 6, 7] * 400
    ctx[256:272] = [2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2]  # page 2 has revenue/ebitda/cloud
    sel, _ = BM25PageRetriever.select_pages(_DummyTok(), ctx, "What was cloud revenue and ebitda?", page_size=128, max_pages=2)
    assert 2 in sel, f"Expected page 2 in BM25 top pages, got {sel}"
    print("SELF-TEST PASSED: nmem_engine cross-attn, sink-free norm, and BM25 verified!")


if __name__ == "__main__":
    _self_test()
