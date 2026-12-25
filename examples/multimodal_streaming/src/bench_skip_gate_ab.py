"""Strict A/B Benchmark of Static-Frame Skip Gate (delta_prev < 0.0015) on Apple M4 Pro.

Measures exact ms/frame, probe skip rate, and accuracy regression (if any) across:
  1. Mostly-Static Desktop + Subtle 1-Line Terminal Error (20 frames: 15 static repeats + 4 slight scroll + 1 red error line at f=8)
  2. High-Motion Multi-App Browsing (20 frames: every frame changes app + Invoice at f=8)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from falsify_phase0 import SNAPSHOT, RESULTS_DIR, draw_coding_frame
from falsify_phase0b_60f import draw_subtle_terminal_error_frame
from test_high_motion_l2task import draw_diverse_app_frame, draw_invoice_target_frame
from mm_spillkv import MultimodalSpillKVEngine


def run_ab(model, processor, name: str, goal: str, frames, question: str, expected: list[str], tau: float):
    mx.reset_peak_memory()
    gc.collect()
    eng = MultimodalSpillKVEngine(
        model, processor, mode="dual_track", l0_frames=3, l2_task_cap=2, l2_sal_cap=2, skip_probe_threshold=tau
    )
    eng.ingest_prefix("You are Open-Skydive. Answer concisely and accurately.", goal)
    f_ms = []
    for idx, img in enumerate(frames):
        t0 = time.perf_counter()
        eng.ingest_frame(img, timestamp_s=idx * 2)
        f_ms.append((time.perf_counter() - t0) * 1000.0)
    ans = eng.generate_answer(question, max_tokens=40)
    passed = all(e.lower() in ans.lower() for e in expected)
    return {
        "regime": name,
        "skip_tau": tau,
        "passed": passed,
        "mean_ms_per_frame": round(sum(f_ms) / len(f_ms), 1),
        "probe_runs": eng.probe_runs,
        "probe_skips": eng.probe_skips,
        "skip_rate_pct": round(100.0 * eng.probe_skips / max(1, eng.probe_runs + eng.probe_skips), 1),
        "kept": eng.kept_frame_ids(),
        "peak_gib": round(mx.get_peak_memory() / (2**30), 3),
        "answer": ans,
    }


def main():
    model, processor = load(SNAPSHOT)

    # Regime 1: Realistic mostly-static desktop (15 truly static frames, 4 scroll frames, 1 subtle red terminal error at f=8)
    base_0 = draw_coding_frame(0)
    base_1 = draw_coding_frame(5)
    frames_static = []
    for t in range(20):
        if t == 8:
            frames_static.append(draw_subtle_terminal_error_frame(8))
        elif t in (3, 12, 16, 19):
            frames_static.append(draw_coding_frame(t))
        elif t < 12:
            frames_static.append(base_0)
        else:
            frames_static.append(base_1)

    # Regime 2: High-motion multi-app browsing (every frame changes app + Invoice at f=8)
    frames_hm = [
        draw_invoice_target_frame(8) if t == 8 else draw_diverse_app_frame(t)
        for t in range(20)
    ]

    results = []
    for name, goal, frames, q, exp in [
        (
            "mostly_static_subtle_error",
            "Monitor my desktop terminal for any DB_TIMEOUT error code and failing shard.",
            frames_static,
            "What were the exact DB_TIMEOUT error code and shard shown earlier? Reply briefly.",
            ["9314", "shard-07"],
        ),
        (
            "high_motion_multi_app",
            "Find the Cloud Compute Invoice Number and Total Amount Due while I browse my apps.",
            frames_hm,
            "What were the Invoice Number and Total Amount Due? Reply briefly.",
            ["8821", "4,390"],
        ),
    ]:
        print(f"\n=== {name} (20 frames) ===", flush=True)
        for tau in (0.0, 0.0015):
            r = run_ab(model, processor, name, goal, frames, q, exp, tau)
            results.append(r)
            tag = "SKIP_OFF" if tau == 0.0 else f"SKIP_ON({tau})"
            print(
                f"  [{tag:15s}] {'PASS' if r['passed'] else 'FAIL'} | {r['mean_ms_per_frame']:5.1f} ms/f | "
                f"probes={r['probe_runs']}/{r['probe_runs']+r['probe_skips']} (skip {r['skip_rate_pct']:4.1f}%) | "
                f"L2_T={r['kept']['l2_task']} | Ans={r['answer']!r}",
                flush=True,
            )

    out_p = RESULTS_DIR / "phase0e_skip_gate_ab_m4pro.json"
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
