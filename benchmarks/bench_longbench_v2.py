#!/usr/bin/env python3
"""Reproduce SpillKV Mode B (Read-Time O(1) 16K) vs Full KV vs Sliding Window 16K on LongBench v2.

Supports either:
  1. Direct HuggingFace loading (`--hf-dataset THUDM/LongBench-v2`, default), or
  2. Local `.json` / `.json.xz` pack (`--pack /path/to/longbench_v2_120_pack.json.xz`).

Usage:
  python benchmarks/bench_longbench_v2.py --model Qwen/Qwen3.6-35B-A3B --arm mode_b_16k --n 120
  python benchmarks/bench_longbench_v2.py --model Qwen/Qwen3.6-35B-A3B --arm sw_16k --n 120
  python benchmarks/bench_longbench_v2.py --model Qwen/Qwen3.6-35B-A3B --arm full_kv --n 120
"""
from __future__ import annotations

import argparse
import gc
import json
import lzma
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch

from spillkv.qf_stream.backbone import SpillQwen35BMoEEngine
from spillkv.qf_stream.engine import NeuralStreamingSession


def extract_mcq_letter(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for pat in [
        r"(?:final answer|answer)\s*[:：]?\s*\(?([ABCD])\)?\b",
        r"\b([ABCD])\b\s*[\.\)]?\s*$",
        r"^\s*\(?([ABCD])\)?[\.\s]",
    ]:
        m = re.search(pat, cleaned, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    letters = re.findall(r"\b([ABCD])\b", cleaned)
    return letters[-1].upper() if letters else ""


def load_longbench_v2(pack_path: str | None, hf_dataset: str, n: int) -> List[Dict[str, Any]]:
    if pack_path:
        p = Path(pack_path)
        raw = lzma.decompress(p.read_bytes()).decode("utf-8") if p.suffix == ".xz" else p.read_text(encoding="utf-8")
        items = json.loads(raw)
    else:
        from datasets import load_dataset
        items = list(load_dataset(hf_dataset, split="train"))
    return items[:n] if n > 0 else items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--arm", choices=["mode_b_16k", "sw_16k", "full_kv"], default="mode_b_16k")
    ap.add_argument("--pack", default=None, help="Optional local .json or .json.xz LongBench v2 pack")
    ap.add_argument("--hf-dataset", default="THUDM/LongBench-v2")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--l2-toks", type=int, default=16384)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--max-toks", type=int, default=2048)
    ap.add_argument("--out", default="longbench_v2_results.json")
    args = ap.parse_args()

    items = load_longbench_v2(args.pack, args.hf_dataset, args.n)
    backbone = SpillQwen35BMoEEngine(args.model)
    sess = NeuralStreamingSession(backbone)
    tok = backbone.tok

    sys_msg = (
        "You are a precise, thorough assistant. Answer the user's question concisely and accurately "
        "based strictly on the provided context."
    )
    rendered = tok.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Context:\n__CTX__\n\nQuestion: __Q__"}],
        enable_thinking=True, tokenize=False, add_generation_prompt=True,
    )
    sys_ids = tok.encode(rendered.split("<|im_start|>user\n", 1)[0] + "<|im_start|>user\n", add_special_tokens=False)
    q_suffix = rendered.split("__Q__", 1)[1]
    hdr_ids = tok.encode("Context:\n", add_special_tokens=False)

    rows: List[Dict[str, Any]] = []
    by_domain: Dict[str, List[int]] = defaultdict(list)

    for idx, ex in enumerate(items):
        q = (
            f"{ex['question']}\n"
            f"A. {ex['choice_A']}\nB. {ex['choice_B']}\nC. {ex['choice_C']}\nD. {ex['choice_D']}\n"
            "Select the single best option and output ONLY the letter (A, B, C, or D)."
        )
        gold = str(ex["answer"]).strip().upper()
        ctx_ids = tok.encode(ex["context"], add_special_tokens=False)[: args.max_ctx]
        q_prompt_ids = tok.encode(f"\n\nQuestion: {q}{q_suffix}", add_special_tokens=False)

        t0 = time.perf_counter()
        if args.arm == "mode_b_16k":
            sess.stream_read_document(
                sys_ids=sys_ids, ctx_ids=ctx_ids, query_text=q,
                scorer="qprobe_rescore", pin_query=False,
                page_size=128, chunk_size=args.chunk_size,
                max_l2_toks=args.l2_toks, include_l2_in_probe=True,
            )
        elif args.arm == "sw_16k":
            sess.reset()
            sess.ingest_plain(sys_ids, store_into="sink", chunk_size=max(512, len(sys_ids)))
            sess.ingest_plain(hdr_ids + ctx_ids, store_into="l0", chunk_size=args.chunk_size, max_l0=args.l2_toks)
        else:  # full_kv
            sess.reset()
            sess.ingest_plain(sys_ids, store_into="sink", chunk_size=max(512, len(sys_ids)))
            sess.ingest_plain(hdr_ids + ctx_ids, store_into="l0", chunk_size=args.chunk_size, max_l0=None)

        dec = sess.fair_decode(q_prompt_ids, max_total_toks=args.max_toks, reserve_ans=256, temp=0.6, top_p=0.95, rep_pen=1.05, seed=1042 + idx)
        pick = extract_mcq_letter(dec["ans"])
        ok = int(pick == gold)
        dom = str(ex.get("domain", "unknown"))
        by_domain[dom].append(ok)
        rows.append({"idx": idx, "id": str(ex.get("id", idx)), "domain": dom, "gold": gold, "pick": pick, "ok": ok, "total_s": round(time.perf_counter() - t0, 2)})
        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            print(f"[{args.arm} {idx+1}/{len(items)}] acc={100*sum(r['ok'] for r in rows)/len(rows):.2f}%", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "arm": args.arm,
        "n": len(rows),
        "overall_acc": round(100.0 * sum(r["ok"] for r in rows) / max(1, len(rows)), 2),
        "by_domain": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_domain.items())},
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
    print("SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
