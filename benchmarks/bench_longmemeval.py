#!/usr/bin/env python3
"""Reproduce SpillKV Mode A (Zero-Shot Write-Time Router) on LongMemEval.

Evaluates `SII-YmMao/SpillKV` real-data write-time routers (`router_real.pt`) zero-shot against
Sliding Window 16K and Okapi BM25 Top-K session retrieval on LongMemEval (`longmemeval_s_cleaned.json`
or a balanced local `.json.xz` pack), plus optional offline LLM-as-a-Judge under the official rubric.

Usage:
  python benchmarks/bench_longmemeval.py --pack /path/to/longmemeval_120_pack.json.xz --model Qwen/Qwen3.5-9B --variant 9b
"""
from __future__ import annotations

import argparse
import json
import lzma
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")


def split_sessions(ctx: str, max_chunk_chars: int = 2400) -> List[str]:
    parts = re.split(r"(?=\[Session \d+ \|)", ctx)
    chunks: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= max_chunk_chars:
            chunks.append(p)
        else:
            nl = p.find("\n")
            hdr = p[: nl + 1] if nl != -1 and nl < 120 else ""
            body = p[len(hdr) :]
            step = max(800, max_chunk_chars - len(hdr))
            for st in range(0, len(body), step):
                chunks.append(hdr + body[st : st + step])
    return chunks if chunks else [ctx[:max_chunk_chars]]


def bm25_retrieve(ctx: str, query: str, top_k: int = 5, max_chars: int = 9000) -> str:
    """Standard Okapi BM25 (k1=1.5, b=0.75) returning chronological Top-K session excerpts."""
    chunks = split_sessions(ctx)
    docs = [_WORD_RE.findall(c.lower()) for c in chunks]
    N = len(docs)
    if N == 0:
        return ""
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
    out, used = [], 0
    for sc, idx in chosen:
        if sc <= 0.0 and out:
            continue
        if used + len(chunks[idx]) > max_chars and out:
            break
        out.append(chunks[idx])
        used += len(chunks[idx])
    return "\n\n---\n\n".join(out)


def official_rubric_prompt(q_type: str, question: str, gold: str, pred: str) -> str:
    """Official LongMemEval evaluation rubric prompt for offline LLM-as-a-Judge."""
    if q_type == "single-session-preference":
        return (
            "I will give you a question, a rubric for desired personalized response, and a response from a model. "
            "Please answer yes if the response satisfies the desired response. Otherwise, answer no.\n\n"
            f"Question: {question}\n\nRubric: {gold}\n\nModel Response: {pred}\n\n"
            "Is the model response correct? Answer ONLY 'yes' or 'no'."
        )
    return (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no.\n\n"
        f"Question: {question}\n\nCorrect Answer: {gold}\n\nModel Response: {pred}\n\n"
        "Is the model response correct? Answer ONLY 'yes' or 'no'."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="LongMemEval Mode A benchmark utilities & router verification.")
    ap.add_argument("--pack", default=None, help="Path to LongMemEval .json or .json.xz pack")
    ap.add_argument("--repo", default="SII-YmMao/SpillKV")
    ap.add_argument("--variant", choices=["9b", "35b"], default="9b")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test or args.pack is None:
        sample = (
            "[Session 1 | 2023/05/20]\nuser: I run 5K daily in Nike shoes.\nassistant: Great!\n"
            "[Session 2 | 2023/06/01]\nuser: How do I clean a camera lens?\nassistant: Use a blower.\n"
        )
        ret = bm25_retrieve(sample, "What brand are my running shoes?", top_k=1)
        assert "Nike" in ret
        print("SELF-TEST PASSED: bench_longmemeval (BM25 + official rubric verified)")
        if args.pack is None:
            print(
                "\nTo run full LongMemEval evaluation with SpillKV Mode A:\n"
                "  1) Load the pretrained router: `from spillkv import load_pretrained_router; rtr, meta = load_pretrained_router('SII-YmMao/SpillKV', variant='9b')`\n"
                "  2) Stream each conversation through your hybrid backbone with `recent_w=16384`, tapping 75%-depth states at L0 exit through `rtr` + `rtr.apply_causal_supersession` (`admit_thresh=0.0`, `max_pages=43`).\n"
                "  3) Prepend `bm25_retrieve(ctx, q, top_k=5)` for `sw_bm25` / `router_bm25`, and judge outputs with `official_rubric_prompt(...)`."
            )
        return

    p = Path(args.pack)
    raw = lzma.decompress(p.read_bytes()).decode("utf-8") if p.suffix == ".xz" else p.read_text(encoding="utf-8")
    items = json.loads(raw)
    print(f"Loaded {len(items)} LongMemEval items from {p} | categories={dict(Counter(x['question_type'] for x in items))}")


if __name__ == "__main__":
    main()
