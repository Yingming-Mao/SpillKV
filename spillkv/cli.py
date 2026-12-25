#!/usr/bin/env python3
"""`qf-read` CLI: Zero-training single-GPU 1M-token document & directory reader (O(1) GPU HBM)."""
from __future__ import annotations

import argparse
import sys


def _pos_int(val: str) -> int:
    iv = int(val)
    if iv <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {val}")
    return iv


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="qf-read",
        description="Read a local document or directory up to 1M+ tokens in O(1) GPU HBM with Dual-Channel QF-Stream (0% weight edits).",
    )
    ap.add_argument("source", help="Path to a local file or directory of text/code documents.")
    ap.add_argument("-q", "--question", required=True, help="Question to answer over the document/archive.")
    ap.add_argument("-m", "--model", default="Qwen/Qwen3.5-9B", help="Frozen hybrid backbone (default: Qwen/Qwen3.5-9B).")
    ap.add_argument("--l2-budget", type=_pos_int, default=16384, help="Elastic L2 KV budget in tokens (default: 16384).")
    ap.add_argument("--chunk-size", type=_pos_int, default=4096, help="Streaming L0 chunk size (default: 4096).")
    ap.add_argument("--max-tokens", type=_pos_int, default=1024, help="Maximum generation tokens (default: 1024).")
    ap.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (0.0 for greedy).")
    ap.add_argument("--max-ctx", type=_pos_int, default=None, help="Optional maximum input context tokens.")
    ap.add_argument("--local-only", action="store_true", help="Load model weights strictly from local cache.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    from spillkv.qf_stream.reader import QFStreamReader

    reader = QFStreamReader(
        model_name_or_path=args.model,
        l2_budget_tokens=args.l2_budget,
        chunk_size=args.chunk_size,
        local_files_only=args.local_only,
    )
    res = reader.ask(
        args.source,
        args.question,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        max_context_tokens=args.max_ctx,
    )
    print(res["answer"])
    print(
        f"\n[qf-read] tokens={res['context_tokens']:,} | L2={res['l2_tokens']:,} | "
        f"scan={res['scan_s']}s | total={res['total_s']}s | peak_HBM={res['peak_hbm_gib']} GiB",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
