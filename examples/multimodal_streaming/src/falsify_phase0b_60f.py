"""Phase 0B 60-Frame Stress Test: Proving Orthogonal Roles of L2-Task vs L2-Salience.

Tests two brutal 60-frame streams with key events placed DEEP in the stream (Frame 18 & Frame 24)
to eliminate any early-frame bias:
  - Test A (Subtle Terminal Error — LOW Visual Salience, HIGH Task Relevance, key=18):
      Same dark IDE+terminal layout on all 60 frames; only 1 bottom terminal line changes at Frame 18
      to "$ CRITICAL: DB_TIMEOUT_9314 on shard-07".
  - Test B (Unrelated Slack Popup — HIGH Visual Salience, ZERO Task Relevance, key=24):
      Active-Goal is strictly Python pytest; Frame 24 flashes bright Slack popup
      ("Alice: Standup moved to Room 409 at 3:45 PM"); user switches topic at Frame 60.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import mlx.core as mx
from PIL import Image, ImageDraw
from mlx_vlm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from falsify_phase0 import SNAPSHOT, RESULTS_DIR, _font, draw_coding_frame, draw_slack_popup_frame
from mm_spillkv import MultimodalSpillKVEngine


def draw_subtle_terminal_error_frame(idx: int) -> Image.Image:
    """Identical dark IDE layout; ONLY the bottom terminal text line shows a DB error."""
    img = draw_coding_frame(idx, subtitle=" ")
    d = ImageDraw.Draw(img)
    # Overwrite bottom terminal pane with subtle red error line (same dark background!)
    d.rectangle([0, 207, 448, 280], fill=(16, 19, 24))
    d.text((14, 218), "$ ERROR: DB_TIMEOUT_9314 on shard-07", fill=(255, 110, 110), font=_font(14, mono=True))
    d.text((14, 244), f"[status] CPU {28 + (idx * 7) % 40}% | mem 1.4GB | step {idx}/60", fill=(140, 150, 165), font=_font(13, mono=True))
    return img


def run_60f_arm(model, processor, mode: str, goal: str, frames: List[Tuple[Image.Image, str]], question: str, expected: List[str], key_idx: int):
    mx.reset_peak_memory()
    gc.collect()
    engine = MultimodalSpillKVEngine(
        model, processor, mode=mode, l0_frames=3, l2_task_cap=2, l2_sal_cap=2
    )
    sys_prompt = "You are a real-time desktop assistant watching a live screen stream. Answer concisely and accurately based on what appeared on screen."
    t0 = time.perf_counter()
    engine.ingest_prefix(sys_prompt, goal)

    mem_curve = []
    all_scores = []
    frame_times = []
    for idx, (img, lbl) in enumerate(frames):
        tf0 = time.perf_counter()
        blk = engine.ingest_frame(img, timestamp_s=idx * 2, label=lbl)
        frame_times.append((time.perf_counter() - tf0) * 1000.0)
        all_scores.append((idx, round(blk.task_score, 3), round(blk.salience_score, 4)))
        if (idx + 1) in (10, 20, 30, 40, 50, 60):
            mem_curve.append({
                "frame": idx + 1,
                "kv_tokens": engine.active_kv_tokens(),
                "active_gib": round(mx.get_active_memory() / (2**30), 3),
                "peak_gib": round(mx.get_peak_memory() / (2**30), 3),
            })

    ans = engine.generate_answer(question, max_tokens=48)
    kept = engine.kept_frame_ids()
    hits = [tok for tok in expected if tok.lower() in ans.lower()]
    passed = len(hits) == len(expected)

    return {
        "mode": mode,
        "passed": passed,
        "hits": hits,
        "answer": ans,
        "key_frame_idx": key_idx,
        "key_in_l2_task": key_idx in kept["l2_task"],
        "key_in_l2_salience": key_idx in kept["l2_salience"],
        "kept_frames": kept,
        "active_kv_tokens": engine.active_kv_tokens(),
        "total_tokens_seen": engine.total_tokens_seen,
        "peak_mem_gib": round(mx.get_peak_memory() / (2**30), 3),
        "mean_frame_ms": round(sum(frame_times) / len(frame_times), 1),
        "total_s": round(time.perf_counter() - t0, 2),
        "mem_curve": mem_curve,
        "top5_task": sorted(all_scores, key=lambda x: x[1], reverse=True)[:5],
        "top5_sal": sorted(all_scores, key=lambda x: x[2], reverse=True)[:5],
    }


def main():
    print("Loading Qwen3.5-4B-4bit ...", flush=True)
    model, processor = load(SNAPSHOT)

    # Test A: Subtle terminal error at Frame 18 (out of 60 frames)
    goal_a = "Monitor my desktop terminal for any Database Timeout Error Code (DB_TIMEOUT) and failing shard."
    frames_a = [
        (draw_subtle_terminal_error_frame(t), "KEY_SUBTLE_DB_ERR") if t == 18 else (draw_coding_frame(t), f"d_{t}")
        for t in range(60)
    ]
    q_a = "What were the exact DB_TIMEOUT error code and shard shown in the terminal earlier? Reply briefly."
    exp_a = ["9314", "shard-07"]

    # Test B: Unrelated Slack popup at Frame 24 (out of 60 frames)
    goal_b = "Monitor my Python pytest unit test progress in the bottom terminal."
    frames_b = [
        (draw_slack_popup_frame(t), "KEY_SLACK_POPUP") if t == 24 else (draw_coding_frame(t), f"d_{t}")
        for t in range(60)
    ]
    q_b = "Wait, forget pytest for a second — what room number and time did Alice's Slack message say the standup moved to? Reply briefly."
    exp_b = ["409", "3:45"]

    modes = ["sliding_window_gdn", "task_only", "dual_track", "full_kv"]
    report = {}
    for name, key_idx, goal, frames, q, exp in [
        ("testA_60f_subtle_error_f18", 18, goal_a, frames_a, q_a, exp_a),
        ("testB_60f_unrelated_popup_f24", 24, goal_b, frames_b, q_b, exp_b),
    ]:
        print(f"\n================ {name} (60 frames, key={key_idx}) ================", flush=True)
        report[name] = []
        for mode in modes:
            res = run_60f_arm(model, processor, mode, goal, frames, q, exp, key_idx)
            report[name].append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"  [{mode:18s}] {status} | KV={res['active_kv_tokens']:4d}/{res['total_tokens_seen']} | "
                f"Peak={res['peak_mem_gib']:.3f} GiB | {res['mean_frame_ms']:5.1f} ms/f | "
                f"L2_T={res['kept_frames']['l2_task']} L2_S={res['kept_frames']['l2_salience']} | "
                f"Ans={res['answer']!r}",
                flush=True,
            )
            if mode == "dual_track":
                print(f"    top5_task={res['top5_task']}", flush=True)
                print(f"    top5_sal ={res['top5_sal']}", flush=True)

    out_path = RESULTS_DIR / "phase0b_60f_stress.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
