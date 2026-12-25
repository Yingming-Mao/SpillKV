#!/usr/bin/env python3
"""Self-contained 512K / 1M Attribute-Blind 2-Hop Chaining Benchmark (imports ONLY from `spillkv`).

Runs out of the box on a clean `pip install -e .` installation with zero external research dependencies.
"""
from __future__ import annotations

import argparse
import random
import time
from typing import Dict, List, Tuple

from spillkv.qf_stream.reader import QFStreamReader

_FILLER = [
    "Annual Audit Record: Routine regional station ALPHA-00 finalized its verified figure at 11.2 under standard quarterly telemetry review.",
    "Annual Audit Record: Standard compliance unit BETA-00 finalized its verified figure at 22.4 during scheduled calibration oversight.",
    "Annual Audit Record: Municipal logistics hub GAMMA-00 finalized its verified figure at 33.6 following ordinary freight consolidation.",
    "Annual Audit Record: Automated batch cluster DELTA-00 finalized its verified figure at 44.8 across background archival pipelines.",
]
_P1 = ["AX", "BK", "CR", "DV", "EX", "FN", "GR", "HX"]
_P2 = ["NORTH", "SOUTH", "EAST", "WEST", "CORE", "NODE", "PORT", "GATE"]


def make_2hop_document(target_chars: int = 2_000_000, seed: int = 42, reverse: bool = False) -> Tuple[str, str, str]:
    """Build a synthetic attribute-blind 2-hop document (~500K tokens at 2M chars)."""
    rng = random.Random(seed)
    div = f"{rng.choice(_P1)}-{rng.choice(_P2)}-{rng.randint(1000, 9999)}"
    fig = f"{rng.randint(120, 989)}.{rng.randint(1, 9)}"
    proj = f"Project Meridian-{seed}"
    hop1 = f"\nGovernance Assignment: Responsibility for {proj} was transferred to division {div}.\n"
    hop2 = f"\nAnnual Audit Record: {div} finalized its verified figure at {fig}.\n"
    q = f"What verified figure was finalized in the annual audit record by the division assigned responsibility for {proj}?"

    first, second = (hop2, hop1) if reverse else (hop1, hop2)
    t1, t2 = int(target_chars * 0.20), int(target_chars * 0.78)
    parts: List[str] = []
    cur = 0
    ins1 = ins2 = False
    while cur < target_chars:
        if not ins1 and cur >= t1:
            parts.append(first); cur += len(first); ins1 = True
        if not ins2 and cur >= t2:
            parts.append(second); cur += len(second); ins2 = True
        p = _FILLER[rng.randrange(len(_FILLER))] + "\n"
        parts.append(p); cur += len(p)
    return "".join(parts), q, fig


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-contained 512K/1M Attribute-Blind 2-Hop Benchmark.")
    ap.add_argument("-m", "--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--chars", type=int, default=2_000_000, help="Target document size in chars (~4 chars/tok).")
    ap.add_argument("--n-items", type=int, default=5)
    ap.add_argument("--reverse", action="store_true", help="Place Hop-2 before Hop-1.")
    args = ap.parse_args()

    reader = QFStreamReader(args.model, l2_budget_tokens=16384)
    hits = 0
    t0 = time.perf_counter()
    for i in range(args.n_items):
        doc, q, gold = make_2hop_document(target_chars=args.chars, seed=100 + i, reverse=args.reverse)
        res = reader.ask(inline_text=doc, question=q, max_new_tokens=512, temperature=0.0)
        ok = gold in res["answer"]
        hits += int(ok)
        print(f"[{i+1}/{args.n_items}] ok={ok} gold={gold} scan={res['scan_s']}s HBM={res['peak_hbm_gib']}GiB ans={res['answer'][:80]}")
    print(f"Summary: {hits}/{args.n_items} ({100.0*hits/args.n_items:.1f}%) in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
