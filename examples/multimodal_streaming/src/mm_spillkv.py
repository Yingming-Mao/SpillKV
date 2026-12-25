"""Multimodal Dual-Track SpillKV Engine for Qwen3.5-VL (MLX, Apple Silicon).

Zero weight modifications. Implements:
  - L1: Unmodified 24-layer Gated DeltaNet recurrent state (O(1) memory, Pinned-Goal conditioned)
  - L0: Recent W_l0 visual frames + action/text blocks
  - L2-Task: Shadow Q_probe -> Frame reverse-attention frame selector (for current Active-Goal)
  - L2-Salience: Visual novelty / surprise frame selector (query-blind, catches sudden popups/alerts)
  - Compact Temporal M-RoPE: Preserves exact 2D (dh, dw) spatial coordinates inside each kept frame
    while compacting temporal offsets across kept [Prefix | L2 | L0] blocks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from PIL import Image

from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.rope_utils import apply_multimodal_rotary_pos_emb
from mlx_vlm.utils import prepare_inputs


@dataclass
class KVBlock:
    block_id: int
    kind: str  # "prefix", "frame", "text"
    k_raw: Dict[int, mx.array]  # layer_idx -> [1, n_kv, L, head_dim] (post k_norm, pre-RoPE)
    v: Dict[int, mx.array]      # layer_idx -> [1, n_kv, L, head_dim]
    rel_pos: mx.array           # [3, 1, L] relative 3D M-RoPE offsets starting at 0
    pos_span: int               # max(rel_pos) + 1
    n_tokens: int
    task_score: float = 0.0
    salience_score: float = 0.0
    label: str = ""


def _build_compact_positions(blocks: List[KVBlock]) -> Tuple[mx.array, int]:
    """Assign compact monotone base positions while preserving exact 2D (dh, dw) within each block."""
    parts = []
    cursor = 0
    for b in blocks:
        parts.append(b.rel_pos + cursor)
        cursor += b.pos_span
    return mx.concatenate(parts, axis=2), cursor


def _apply_mrope_single(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply interleaved M-RoPE to a single tensor x [1, H, L, D]."""
    out, _ = apply_multimodal_rotary_pos_emb(x, x, cos, sin, style="interleaved", unsqueeze_dim=1)
    return out


class MultimodalSpillKVEngine:
    """Streaming Multimodal SpillKV engine on stock Qwen3.5-VL (MLX)."""

    def __init__(
        self,
        model,
        processor,
        mode: str = "dual_track",
        l0_frames: int = 3,
        l2_task_cap: int = 2,
        l2_sal_cap: int = 2,
        skip_probe_threshold: float = 0.0015,
    ):
        assert mode in {
            "full_kv",
            "sliding_window_nogdn",
            "sliding_window_gdn",
            "task_only",
            "dual_track",
        }, f"Unknown mode: {mode}"
        self.model = model
        self.processor = processor
        self.lm = model.language_model
        self.core = self.lm.model
        self.layers = self.core.layers
        self.config = model.config
        self.mode = mode
        self.l0_frames = l0_frames
        self.l2_task_cap = l2_task_cap if mode == "dual_track" else (l2_task_cap + l2_sal_cap if mode == "task_only" else 0)
        self.l2_sal_cap = l2_sal_cap if mode == "dual_track" else 0
        self.skip_probe_threshold = skip_probe_threshold

        self.gqa_layers = [i for i, l in enumerate(self.layers) if not l.is_linear]
        self.gdn_layers = [i for i, l in enumerate(self.layers) if l.is_linear]
        # Upper half of GQA layers for Q_probe -> Frame scoring (matches retrieval heads)
        self.probe_layers = self.gqa_layers[len(self.gqa_layers) // 2 :]
        self.rotary_emb = self.layers[self.gqa_layers[0]].self_attn.rotary_emb

        self.reset()

    def reset(self):
        self.gdn_cache: Dict[int, ArraysCache] = {
            i: ArraysCache(size=2) for i in self.gdn_layers
        }
        self.prefix_blocks: List[KVBlock] = []
        self.l2_task: List[KVBlock] = []
        self.l2_sal: List[KVBlock] = []
        self.l0_blocks: List[KVBlock] = []
        self.all_frames: List[KVBlock] = []  # only populated in full_kv mode
        self.next_block_id = 0
        self.total_tokens_seen = 0
        self.total_frames_seen = 0

        # Shadow Q_probe state (for zero-copy relevance suffix probe)
        self.q_probe: Dict[int, mx.array] = {}
        self.q_probe_len: int = 0
        self.active_goal: str = ""
        self.yes_id: int = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
        self.no_id: int = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
        self.shadow_probe_ids: Optional[mx.array] = None

        # Visual salience state (L2-normalized mean vision embeddings)
        self.prev_vis_emb: Optional[mx.array] = None
        self.ema_vis_emb: Optional[mx.array] = None
        self.last_delta_prev: float = 1.0
        self.probe_runs: int = 0
        self.probe_skips: int = 0

    def _active_blocks(self) -> List[KVBlock]:
        if self.mode == "full_kv":
            return self.prefix_blocks + self.all_frames
        # Deduplicate L2-Task union L2-Salience and sort chronologically
        l2_map: Dict[int, KVBlock] = {}
        for b in self.l2_task:
            l2_map[b.block_id] = b
        for b in self.l2_sal:
            l2_map[b.block_id] = b
        l2_sorted = [l2_map[k] for k in sorted(l2_map.keys())]
        return self.prefix_blocks + l2_sorted + self.l0_blocks

    def active_kv_tokens(self) -> int:
        return sum(b.n_tokens for b in self._active_blocks())

    def kept_frame_ids(self) -> Dict[str, List[int]]:
        return {
            "l2_task": [b.block_id for b in self.l2_task],
            "l2_salience": [b.block_id for b in self.l2_sal],
            "l0": [b.block_id for b in self.l0_blocks],
        }

    def _concat_kv(self, blocks: List[KVBlock], layer_idx: int) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        if not blocks:
            return None, None
        ks = [b.k_raw[layer_idx] for b in blocks]
        vs = [b.v[layer_idx] for b in blocks]
        return mx.concatenate(ks, axis=2), mx.concatenate(vs, axis=2)

    def _score_frame_qprobe(
        self,
        frame_blk: KVBlock,
    ) -> float:
        """Zero-copy Shadow Suffix Relevance Probe: logit('Yes') - logit('No').

        Snapshots immutable MLX GDN array references, runs a tiny ~20-token suffix probe
        attending to [Prefix | Current Frame] (matching Qwen's native [Image | Q] prior),
        and restores GDN state with zero pollution.
        """
        if self.shadow_probe_ids is None:
            return 0.0

        # Zero-copy snapshot of immutable MLX GDN states + active lists
        saved_gdn = {i: list(c.cache) for i, c in self.gdn_cache.items()}
        saved_l0 = self.l0_blocks
        saved_l2_t = self.l2_task
        saved_l2_s = self.l2_sal
        saved_all = self.all_frames

        # Temporarily expose ONLY [Prefix | Current Frame] to the shadow suffix
        if self.mode == "full_kv":
            self.all_frames = [frame_blk]
        else:
            self.l2_task = []
            self.l2_sal = []
            self.l0_blocks = [frame_blk]

        L_p = int(self.shadow_probe_ids.shape[1])
        rel_p = mx.broadcast_to(mx.arange(L_p).reshape(1, 1, -1), (3, 1, L_p))
        emb_p = self.core.embed_tokens(self.shadow_probe_ids)
        _, _, logits = self._forward_block(emb_p, rel_p, L_p, return_logits=True, commit_gdn=True)
        last_logits = logits[0, -1, :].astype(mx.float32)
        score = float((last_logits[self.yes_id] - last_logits[self.no_id]).item())

        # Restore GDN states and KV lists (zero mutation!)
        for i, arrs in saved_gdn.items():
            self.gdn_cache[i].cache = arrs
        self.l0_blocks = saved_l0
        self.l2_task = saved_l2_t
        self.l2_sal = saved_l2_s
        self.all_frames = saved_all
        return score

    def _compute_visual_salience(self, vis_embeds: mx.array) -> float:
        """Query-blind visual novelty / surprise score vs slow background EMA.

        Uses pure delta_ema (ignoring delta_prev) so transient popups spike while
        return-to-normal frames after a popup disappears do NOT waste an L2-Salience slot.
        """
        mean_e = mx.mean(vis_embeds.astype(mx.float32), axis=0)
        norm = mx.sqrt(mx.sum(mean_e * mean_e) + 1e-8)
        e = mean_e / norm

        if self.ema_vis_emb is None:
            self.prev_vis_emb = e
            self.ema_vis_emb = e
            self.last_delta_prev = 1.0  # always probe Frame 0
            mx.eval(self.prev_vis_emb, self.ema_vis_emb)
            return 0.0

        cos_prev = float(mx.sum(e * self.prev_vis_emb).item())
        self.last_delta_prev = max(0.0, 1.0 - cos_prev)
        cos_ema = float(mx.sum(e * self.ema_vis_emb).item())
        salience = max(0.0, 1.0 - cos_ema)

        # Only update background EMA gently when frame is not an extreme outlier
        alpha = 0.04 if salience > 0.015 else 0.12
        new_ema = (1.0 - alpha) * self.ema_vis_emb + alpha * e
        new_ema = new_ema / mx.sqrt(mx.sum(new_ema * new_ema) + 1e-8)
        self.prev_vis_emb = e
        self.ema_vis_emb = new_ema
        mx.eval(self.prev_vis_emb, self.ema_vis_emb)
        return salience

    def _forward_block(
        self,
        inputs_embeds: mx.array,     # [1, L, D]
        rel_pos: mx.array,           # [3, 1, L] starting at 0
        pos_span: int,
        *,
        capture_q_probe: bool = False,
        return_logits: bool = False,
        commit_gdn: bool = True,
    ) -> Tuple[Dict[int, mx.array], Dict[int, mx.array], Optional[mx.array]]:
        """Forward a single block through all 32 layers attending to active [Prefix | L2 | L0]."""
        active = self._active_blocks()
        if active:
            past_pos, cursor = _build_compact_positions(active)
            q_pos = rel_pos + cursor
            all_pos = mx.concatenate([past_pos, q_pos], axis=2)
        else:
            q_pos = rel_pos
            all_pos = rel_pos

        x = inputs_embeds
        B, L, _ = x.shape
        cos_q, sin_q = self.rotary_emb(x, q_pos)
        cos_k, sin_k = self.rotary_emb(x, all_pos)

        new_k_raw: Dict[int, mx.array] = {}
        new_v: Dict[int, mx.array] = {}
        if capture_q_probe:
            self.q_probe = {}
            self.q_probe_len = L

        for i, layer in enumerate(self.layers):
            u = layer.input_layernorm(x)
            if layer.is_linear:
                cache = self.gdn_cache[i] if commit_gdn else None
                y = layer.linear_attn(u, cache=cache)
                if commit_gdn and cache[0] is not None:
                    # Prevent conv state slice from retaining large backing buffer
                    cache[0] = mx.take(cache[0], mx.arange(cache[0].shape[1]), axis=1)
            else:
                attn = layer.self_attn
                q_proj_out = attn.q_proj(u)
                queries, gate = mx.split(
                    q_proj_out.reshape(B, L, attn.num_attention_heads, -1), 2, axis=-1
                )
                gate = gate.reshape(B, L, -1)
                q_normed = attn.q_norm(queries).transpose(0, 2, 1, 3)  # [1, n_q, L, D]
                k_new = attn.k_norm(
                    attn.k_proj(u).reshape(B, L, attn.num_key_value_heads, -1)
                ).transpose(0, 2, 1, 3)
                v_new = attn.v_proj(u).reshape(
                    B, L, attn.num_key_value_heads, -1
                ).transpose(0, 2, 1, 3)

                new_k_raw[i] = k_new
                new_v[i] = v_new
                if capture_q_probe and i in self.probe_layers:
                    self.q_probe[i] = q_normed

                past_k, past_v = self._concat_kv(active, i)
                if past_k is not None:
                    k_all = mx.concatenate([past_k, k_new], axis=2)
                    v_all = mx.concatenate([past_v, v_new], axis=2)
                else:
                    k_all, v_all = k_new, v_new

                q_rot = _apply_mrope_single(q_normed, cos_q, sin_q)
                k_rot = _apply_mrope_single(k_all, cos_k, sin_k)

                out = mx.fast.scaled_dot_product_attention(
                    q_rot,
                    k_rot,
                    v_all,
                    scale=attn.scale,
                    mask="causal" if L > 1 else None,
                )
                out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
                y = attn.o_proj(out * mx.sigmoid(gate))

            h = x + y
            x = h + layer.mlp(layer.post_attention_layernorm(h))

        last = self.core.norm(x[:, -1:, :])
        logits = self.lm.lm_head(last) if (return_logits and hasattr(self.lm, "lm_head") and self.lm.lm_head is not None) else (
            self.core.embed_tokens.as_linear(last) if return_logits else None
        )

        # Evaluate state eagerly so memory stays strictly bounded
        eval_list = [last]
        if logits is not None:
            eval_list.append(logits)
        for c in self.gdn_cache.values():
            for arr in c.cache:
                if arr is not None:
                    eval_list.append(arr)
        eval_list.extend(new_k_raw.values())
        eval_list.extend(new_v.values())
        if capture_q_probe:
            eval_list.extend(self.q_probe.values())
        mx.eval(*eval_list)
        return new_k_raw, new_v, logits

    def _evict_if_needed(self):
        """Enforce O(1) bounded [L2-Task | L2-Salience | L0] budgets."""
        if self.mode == "full_kv":
            return
        while len(self.l0_blocks) > self.l0_frames:
            evicted = self.l0_blocks.pop(0)
            if self.mode == "sliding_window_nogdn":
                # Pure dense sliding window baseline: no L2, and no cross-window GDN memory
                continue
            if self.mode == "sliding_window_gdn":
                # Keep GDN L1 running, but no L2
                continue
            # Consider promoting evicted frame into L2-Task (with score > 0 empty-gating!)
            if self.l2_task_cap > 0 and evicted.task_score > 0.0:
                self.l2_task.append(evicted)
                if len(self.l2_task) > self.l2_task_cap:
                    self.l2_task.sort(key=lambda b: b.task_score, reverse=True)
                    self.l2_task = self.l2_task[: self.l2_task_cap]
                    self.l2_task.sort(key=lambda b: b.block_id)
            # Consider promoting evicted frame into L2-Salience (query-blind)
            if self.l2_sal_cap > 0:
                self.l2_sal.append(evicted)
                if len(self.l2_sal) > self.l2_sal_cap:
                    self.l2_sal.sort(key=lambda b: b.salience_score, reverse=True)
                    self.l2_sal = self.l2_sal[: self.l2_sal_cap]
                    self.l2_sal.sort(key=lambda b: b.block_id)

    def ingest_prefix(self, system_prompt: str, active_goal: str):
        """Ingest pinned system prompt and Pinned-Goal, caching Q_probe for L2-Task."""
        tok = self.processor.tokenizer
        sys_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n"
        sys_ids = mx.array([tok.encode(sys_text, add_special_tokens=False)], dtype=mx.int32)
        L_sys = sys_ids.shape[1]
        rel_sys = mx.broadcast_to(mx.arange(L_sys).reshape(1, 1, -1), (3, 1, L_sys))
        emb_sys = self.core.embed_tokens(sys_ids)
        k_s, v_s, _ = self._forward_block(emb_sys, rel_sys, L_sys, capture_q_probe=False)
        self.prefix_blocks.append(
            KVBlock(self.next_block_id, "prefix", k_s, v_s, rel_sys, L_sys, L_sys, label="system")
        )
        self.next_block_id += 1
        self.total_tokens_seen += L_sys

        goal_text = f"[ACTIVE GOAL]: {active_goal}\n[DESKTOP STREAM START]\n"
        goal_ids = mx.array([tok.encode(goal_text, add_special_tokens=False)], dtype=mx.int32)
        L_g = goal_ids.shape[1]
        rel_g = mx.broadcast_to(mx.arange(L_g).reshape(1, 1, -1), (3, 1, L_g))
        emb_g = self.core.embed_tokens(goal_ids)
        k_g, v_g, _ = self._forward_block(emb_g, rel_g, L_g, capture_q_probe=True)
        self.prefix_blocks.append(
            KVBlock(self.next_block_id, "prefix", k_g, v_g, rel_g, L_g, L_g, label="goal")
        )
        self.next_block_id += 1
        self.total_tokens_seen += L_g
        self.set_active_goal(active_goal)

    def set_active_goal(self, active_goal: str):
        """Update the shadow relevance probe prompt dynamically (supports mid-stream goal switch!)."""
        self.active_goal = active_goal
        tok = self.processor.tokenizer
        probe_text = (
            f"\nDoes the latest screenshot above contain specific information directly answering "
            f"or matching this goal: '{active_goal}'? Answer strictly Yes or No.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        self.shadow_probe_ids = mx.array([tok.encode(probe_text, add_special_tokens=False)], dtype=mx.int32)

    def ingest_frame(self, image: Image.Image, timestamp_s: int, label: str = "") -> KVBlock:
        """Encode a single desktop image frame via vision_tower and stream into SpillKV."""
        prompt = f"\n[t={timestamp_s}s]<|vision_start|><|image_pad|><|vision_end|>"
        inputs = prepare_inputs(
            self.processor,
            images=[image],
            prompts=prompt,
            image_token_index=self.config.image_token_index,
            add_special_tokens=False,
        )
        input_ids = inputs["input_ids"]
        pixel_values = inputs["pixel_values"]
        image_grid_thw = inputs["image_grid_thw"]

        # Encode vision features once so we also get salience embedding for free
        v_dtype = self.model.vision_tower.patch_embed.proj.weight.dtype
        vis_feats, _ = self.model.vision_tower(pixel_values.astype(v_dtype), image_grid_thw)
        salience = self._compute_visual_salience(vis_feats)

        # Merge into text token embeddings
        embeds = self.core.embed_tokens(input_ids)
        embeds, _ = self.model.merge_input_ids_with_image_features(
            vis_feats,
            embeds,
            input_ids,
            self.config.image_token_index,
            self.config.video_token_index,
        )
        rel_pos, _ = self.lm.get_rope_index(input_ids, image_grid_thw=image_grid_thw)
        pos_span = int(mx.max(rel_pos).item()) + 1
        L = int(input_ids.shape[1])

        if self.mode == "sliding_window_nogdn":
            # Reset GDN state on every frame step? No: to simulate a pure dense sliding window
            # of W frames, we reset GDN before each frame outside L0, or better: zero GDN right
            # before decoding so GDN holds zero pre-window memory while keeping L0 exact.
            pass

        k_f, v_f, _ = self._forward_block(embeds, rel_pos, pos_span, capture_q_probe=False)
        blk = KVBlock(
            block_id=self.total_frames_seen,
            kind="frame",
            k_raw=k_f,
            v=v_f,
            rel_pos=rel_pos,
            pos_span=pos_span,
            n_tokens=L,
            task_score=0.0,
            salience_score=salience,
            label=label or f"t={timestamp_s}s",
        )
        if self.l2_task_cap > 0:
            if self.skip_probe_threshold > 0.0 and self.last_delta_prev < self.skip_probe_threshold:
                # Static-frame skip gate: skip Yes/No suffix probe when frame barely changed from previous frame
                blk.task_score = -9.9
                self.probe_skips += 1
            else:
                blk.task_score = self._score_frame_qprobe(blk)
                self.probe_runs += 1
        self.total_frames_seen += 1
        self.total_tokens_seen += L

        if self.mode == "full_kv":
            self.all_frames.append(blk)
        else:
            self.l0_blocks.append(blk)
            self._evict_if_needed()

        return blk

    def generate_answer(self, question: str, max_tokens: int = 48) -> str:
        """Query the current streaming state directly (zero re-prefill, zero rg grep)."""
        if self.mode == "sliding_window_nogdn":
            # Zero GDN L1 to isolate pure sliding-window GQA capacity (no recurrent history)
            for i in self.gdn_layers:
                self.gdn_cache[i] = ArraysCache(size=2)

        tok = self.processor.tokenizer
        q_text = (
            f"\n[STREAM PAUSED — USER QUESTION]: {question}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        q_ids = mx.array([tok.encode(q_text, add_special_tokens=False)], dtype=mx.int32)
        L_q = q_ids.shape[1]
        rel_q = mx.broadcast_to(mx.arange(L_q).reshape(1, 1, -1), (3, 1, L_q))
        emb_q = self.core.embed_tokens(q_ids)

        # Prefill question onto current [Prefix | L2 | L0] without polluting L0 permanently
        k_q, v_q, logits = self._forward_block(emb_q, rel_q, L_q, return_logits=True)
        q_blk = KVBlock(999999, "text", k_q, v_q, rel_q, L_q, L_q, label="question")
        temp_blocks = [q_blk]

        # Temporarily attach question & generated tokens to l0/all_frames for decode
        target_list = self.all_frames if self.mode == "full_kv" else self.l0_blocks
        target_list.append(q_blk)

        eos_ids = {tok.eos_token_id}
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

        out_ids: List[int] = []
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        for step in range(max_tokens):
            if next_tok in eos_ids:
                break
            out_ids.append(next_tok)
            t_id = mx.array([[next_tok]], dtype=mx.int32)
            rel_1 = mx.zeros((3, 1, 1), dtype=mx.int32)
            emb_1 = self.core.embed_tokens(t_id)
            k_1, v_1, logits = self._forward_block(emb_1, rel_1, 1, return_logits=True)
            tok_blk = KVBlock(1000000 + step, "text", k_1, v_1, rel_1, 1, 1, label="gen")
            target_list.append(tok_blk)
            temp_blocks.append(tok_blk)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())

        # Remove temporary decode blocks so stream state stays clean if inspected
        for _ in temp_blocks:
            target_list.pop()

        return tok.decode(out_ids, skip_special_tokens=True).strip()
