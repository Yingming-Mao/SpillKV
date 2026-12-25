"""Phase 0 Falsification Benchmark: Multimodal Dual-Track SpillKV vs Sliding Window on M4 Pro.

Tests two desktop-streaming scenarios (30 frames each, 448x280) on stock Qwen3.5-4B-4bit:
  - Test 1 (Same-Goal Long Distractor):
      Terminal flashes Build Error Code (ERR-7492) & Failing Port (8841) at Frame 3,
      followed by 26 distractor frames of coding/browsing/loading. Query asks for both.
  - Test 2 (Mid-Stream Topic Switch / Unrelated Popup):
      Active-Goal at t=0 is ONLY monitoring Python pytest. At Frame 6, an unrelated
      Slack toast pops up ("Alice: Standup moved to Room 409 at 3:45 PM"), followed by
      23 distractor frames. At Frame 30, user suddenly switches topic to ask about Alice's Slack.

Arms compared under identical model weights, identical frames, zero rg grep:
  1. full_kv               (Upper bound, O(T) memory)
  2. sliding_window_nogdn  (Pure sliding window, L0=3 frames, GDN reset)
  3. sliding_window_gdn    (Pinned-Goal GDN L1 + L0=3 frames, no L2)
  4. task_only             (Pinned-Goal GDN L1 + L2-Task[4] + L0[3])
  5. dual_track            (Pinned-Goal GDN L1 + L2-Task[2] + L2-Salience[2] + L0[3])
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import mlx.core as mx
from PIL import Image, ImageDraw, ImageFont
from mlx_vlm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_spillkv import MultimodalSpillKVEngine

SNAPSHOT = (
    "/Users/mikecat/Documents/deepseek-harness/default-workspace/personal-company/next/"
    ".hf/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/"
    "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
)
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _font(size: int, mono: bool = False):
    path = "/System/Library/Fonts/Menlo.ttc" if mono else "/System/Library/Fonts/Helvetica.ttc"
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def draw_coding_frame(idx: int, subtitle: str = "") -> Image.Image:
    """Realistic dark IDE + terminal desktop distractor frame."""
    img = Image.new("RGB", (448, 280), (24, 28, 36))
    d = ImageDraw.Draw(img)
    f_sm = _font(13, mono=True)
    f_hd = _font(14, mono=False)

    # Top window bar
    d.rectangle([0, 0, 448, 28], fill=(38, 43, 54))
    d.text((12, 7), f"VS Code — worker_{idx % 5}.py   [Branch: main]", fill=(210, 215, 225), font=f_hd)

    # Code lines (scroll slightly each frame)
    lines = [
        f"def process_batch_{idx}(items, limit={100 + idx * 3}):",
        f"    results = []  # tick {idx}",
        f"    for k, row in enumerate(items):",
        f"        val = row.get('metric_{idx % 4}', 0.0)",
        f"        if val > 0.{(idx * 17) % 90 + 10}:",
        f"            results.append((k, val))",
        f"    return results[:limit]",
    ]
    y = 40
    for ln in lines:
        d.text((16, y), ln, fill=(175, 205, 235), font=f_sm)
        y += 22

    # Bottom terminal pane
    d.rectangle([0, 205, 448, 280], fill=(16, 19, 24))
    d.line([0, 205, 448, 205], fill=(60, 68, 82), width=2)
    msg = subtitle or f"$ pytest tests/test_mod_{idx % 6}.py -> PASSED ({12 + idx}ms)"
    d.text((14, 220), msg, fill=(130, 220, 150), font=f_sm)
    d.text((14, 244), f"[status] CPU {28 + (idx * 7) % 40}% | mem 1.4GB | step {idx}/30", fill=(140, 150, 165), font=f_sm)
    return img


def draw_build_error_frame(idx: int) -> Image.Image:
    """Key Frame for Test 1: prominent terminal/modal build failure."""
    img = draw_coding_frame(idx)
    d = ImageDraw.Draw(img)
    f_title = _font(20, mono=False)
    f_body = _font(18, mono=True)

    d.rectangle([28, 42, 420, 226], fill=(252, 245, 245), outline=(210, 35, 35), width=5)
    d.rectangle([28, 42, 420, 82], fill=(210, 35, 35))
    d.text((44, 52), "BUILD FAILED — CRITICAL ERROR", fill=(255, 255, 255), font=f_title)
    d.text((48, 106), "Error Code:   ERR-7492", fill=(20, 20, 20), font=f_body)
    d.text((48, 144), "Failing Port: 8841", fill=(20, 20, 20), font=f_body)
    d.text((48, 182), "Service:      auth-gateway", fill=(80, 80, 80), font=_font(15, mono=True))
    return img


def draw_slack_popup_frame(idx: int) -> Image.Image:
    """Key Frame for Test 2: bright unrelated Slack notification toast over IDE."""
    img = draw_coding_frame(idx, subtitle="$ pytest tests/test_core.py -> 14 passed")
    d = ImageDraw.Draw(img)
    f_title = _font(18, mono=False)
    f_body = _font(16, mono=False)

    # Bright purple/white Slack notification card dominating right/center area
    d.rectangle([40, 36, 424, 194], fill=(255, 252, 240), outline=(120, 40, 180), width=5)
    d.rectangle([40, 36, 424, 74], fill=(100, 30, 160))
    d.text((54, 45), "SLACK MESSAGE — Alice Chen", fill=(255, 255, 255), font=f_title)
    d.text((56, 94), "Hey! Quick update:", fill=(40, 40, 40), font=f_body)
    d.text((56, 124), "Standup moved to Room 409", fill=(15, 15, 15), font=_font(18, mono=False))
    d.text((56, 154), "New time: 3:45 PM today", fill=(15, 15, 15), font=_font(18, mono=False))
    return img


def build_test1_stream(n_frames: int = 30) -> Tuple[str, List[Tuple[Image.Image, str]], str, List[str]]:
    goal = (
        "Monitor my desktop while I work. Watch for any Build Error Code and Failing Port "
        "in the terminal so you can report them to me later."
    )
    frames = []
    for t in range(n_frames):
        if t == 3:
            frames.append((draw_build_error_frame(t), "KEY_BUILD_ERROR"))
        else:
            frames.append((draw_coding_frame(t), f"distractor_{t}"))
    question = "What were the exact Build Error Code and Failing Port shown earlier? Reply briefly."
    expected = ["7492", "8841"]
    return goal, frames, question, expected


def build_test2_stream(n_frames: int = 30) -> Tuple[str, List[Tuple[Image.Image, str]], str, List[str]]:
    goal = (
        "Help me monitor my Python pytest unit test progress in the bottom terminal. "
        "Keep track of whether tests are passing."
    )
    frames = []
    for t in range(n_frames):
        if t == 6:
            frames.append((draw_slack_popup_frame(t), "KEY_SLACK_POPUP"))
        else:
            frames.append((draw_coding_frame(t), f"distractor_{t}"))
    question = (
        "Wait, forget pytest for a moment — what room number and time did Alice's Slack "
        "message say the standup moved to? Reply briefly."
    )
    expected = ["409", "3:45"]
    return goal, frames, question, expected


def run_arm(model, processor, mode: str, goal: str, frames: List[Tuple[Image.Image, str]], question: str, expected: List[str], key_idx: int):
    mx.reset_peak_memory()
    gc.collect()

    engine = MultimodalSpillKVEngine(
        model,
        processor,
        mode=mode,
        l0_frames=3,
        l2_task_cap=2,
        l2_sal_cap=2,
    )
    sys_prompt = "You are a real-time desktop assistant watching a live screen stream. Answer concisely and accurately based on what appeared on screen."

    t0 = time.perf_counter()
    engine.ingest_prefix(sys_prompt, goal)

    frame_times = []
    key_task_score = None
    key_sal_score = None
    all_scores = []
    for idx, (img, lbl) in enumerate(frames):
        tf0 = time.perf_counter()
        blk = engine.ingest_frame(img, timestamp_s=idx * 2, label=lbl)
        dt = (time.perf_counter() - tf0) * 1000.0
        frame_times.append(dt)
        all_scores.append((idx, round(blk.task_score, 3), round(blk.salience_score, 4)))
        if idx == key_idx:
            key_task_score = round(blk.task_score, 3)
            key_sal_score = round(blk.salience_score, 4)

    tq0 = time.perf_counter()
    ans = engine.generate_answer(question, max_tokens=48)
    q_ms = (time.perf_counter() - tq0) * 1000.0
    total_s = time.perf_counter() - t0

    peak_gib = mx.get_peak_memory() / (2**30)
    active_gib = mx.get_active_memory() / (2**30)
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
        "key_task_score": key_task_score,
        "key_sal_score": key_sal_score,
        "active_kv_tokens": engine.active_kv_tokens(),
        "total_tokens_seen": engine.total_tokens_seen,
        "peak_mem_gib": round(peak_gib, 3),
        "active_mem_gib": round(active_gib, 3),
        "mean_frame_ms": round(sum(frame_times) / len(frame_times), 1),
        "query_ms": round(q_ms, 1),
        "total_s": round(total_s, 2),
        "top5_task_frames": sorted(all_scores, key=lambda x: x[1], reverse=True)[:5],
        "top5_sal_frames": sorted(all_scores, key=lambda x: x[2], reverse=True)[:5],
    }


def main():
    print(f"Loading Qwen3.5-4B-4bit from {SNAPSHOT} ...", flush=True)
    t0 = time.perf_counter()
    model, processor = load(SNAPSHOT)
    print(f"Loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    modes = [
        "sliding_window_nogdn",
        "sliding_window_gdn",
        "task_only",
        "dual_track",
        "full_kv",
    ]

    scenarios = [
        ("test1_same_goal_long_distractor", 3, build_test1_stream(30)),
        ("test2_topic_switch_unrelated_popup", 6, build_test2_stream(30)),
    ]

    report = {}
    for name, key_idx, (goal, frames, question, expected) in scenarios:
        print(f"\n================ {name} (30 frames, key={key_idx}) ================", flush=True)
        report[name] = []
        for mode in modes:
            res = run_arm(model, processor, mode, goal, frames, question, expected, key_idx)
            report[name].append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"  [{mode:20s}] {status} | KV={res['active_kv_tokens']:4d}/{res['total_tokens_seen']} | "
                f"Peak={res['peak_mem_gib']:.3f} GiB | {res['mean_frame_ms']:5.1f} ms/f | "
                f"L2_T={res['kept_frames']['l2_task']} L2_S={res['kept_frames']['l2_salience']} | "
                f"Ans={res['answer']!r}",
                flush=True,
            )

    out_path = RESULTS_DIR / "phase0_falsification.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved full report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
