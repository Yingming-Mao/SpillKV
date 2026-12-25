"""Track 2 Stress Test: High-Motion Multi-App Stream (Every Frame Changes!).

In a high-motion stream (browsing different apps/webpages/charts every frame),
visual salience is high across MANY frames — so L2-Salience alone CANNOT reliably
keep the target frame. This tests whether our Zero-Copy Shadow Suffix L2-Task
(logit('Yes') - logit('No')) accurately nails the task-relevant frame at Frame 12
out of 30 diverse frames, AND whether pure delta_ema L2-Salience cleanly eliminates
recovery-frame waste on Test A & Test B!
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
from falsify_phase0b_60f import draw_subtle_terminal_error_frame
from mm_spillkv import MultimodalSpillKVEngine


def draw_diverse_app_frame(idx: int) -> Image.Image:
    """Every frame is a visually distinct desktop app (browser, dashboard, mail, docs, music, etc.)."""
    themes = [
        ((245, 248, 255), (30, 90, 200), "Chrome — Documentation & Wiki"),
        ((255, 248, 238), (210, 110, 20), "Notion — Q4 Roadmap Notes"),
        ((240, 252, 244), (25, 140, 75), "Grafana — Cluster Latency Dashboard"),
        ((250, 242, 255), (130, 50, 180), "Figma — Mobile UI Wireframes"),
        ((28, 32, 40), (70, 130, 210), "Terminal — git log & docker ps"),
        ((255, 244, 244), (190, 55, 55), "Calendar — Weekly Sync Schedule"),
    ]
    bg, bar, title = themes[idx % len(themes)]
    fg = (230, 235, 245) if sum(bg) < 300 else (30, 35, 45)
    img = Image.new("RGB", (448, 280), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 448, 34], fill=bar)
    d.text((14, 9), f"{title} [Tab #{idx}]", fill=(255, 255, 255), font=_font(14))

    # Draw distinct layout blocks per theme so visual embeddings vary widely every frame
    if idx % 3 == 0:
        d.rectangle([20, 52, 210, 150], fill=(220, 230, 248), outline=bar, width=2)
        d.rectangle([230, 52, 428, 150], fill=(235, 245, 235), outline=bar, width=2)
        d.text((30, 70), f"Metric A: {idx * 13}%", fill=(20, 20, 20), font=_font(16))
        d.text((240, 70), f"Latency: {40 + idx}ms", fill=(20, 20, 20), font=_font(16))
    elif idx % 3 == 1:
        for k in range(5):
            y = 52 + k * 38
            d.rectangle([20, y, 428, y + 28], outline=bar, width=1)
            d.text((30, y + 6), f"Item #{idx}.{k}: Routine operational update #{idx * 7 + k}", fill=fg, font=_font(13))
    else:
        for b in range(6):
            h = 30 + ((idx * 19 + b * 23) % 110)
            x0 = 36 + b * 64
            d.rectangle([x0, 220 - h, x0 + 44, 220], fill=bar)
        d.text((36, 236), f"Throughput chart — Window {idx}", fill=fg, font=_font(14))
    return img


def draw_invoice_target_frame(idx: int) -> Image.Image:
    """Target frame embedded in high-motion stream: Invoice #INV-8821 for $4,390."""
    img = Image.new("RGB", (448, 280), (252, 252, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 448, 36], fill=(35, 75, 130))
    d.text((14, 10), "Billing Portal — Cloud Compute Invoice", fill=(255, 255, 255), font=_font(15))
    d.text((28, 64), "Invoice Number:  INV-8821", fill=(20, 20, 20), font=_font(20, mono=True))
    d.text((28, 108), "Total Amount Due: $4,390", fill=(180, 30, 30), font=_font(20, mono=True))
    d.text((28, 154), "Vendor:          Nebula GPU Cloud", fill=(50, 50, 50), font=_font(15))
    d.text((28, 186), "Due Date:        Jan 15, 2027", fill=(50, 50, 50), font=_font(15))
    return img


def run_arm(model, processor, mode: str, goal: str, frames: List[Tuple[Image.Image, str]], q: str, exp: List[str], key_idx: int):
    mx.reset_peak_memory()
    gc.collect()
    engine = MultimodalSpillKVEngine(model, processor, mode=mode, l0_frames=3, l2_task_cap=2, l2_sal_cap=2)
    sys_prompt = "You are a real-time desktop assistant watching a live screen stream. Answer concisely and accurately."
    engine.ingest_prefix(sys_prompt, goal)

    scores = []
    times = []
    for idx, (img, lbl) in enumerate(frames):
        t0 = time.perf_counter()
        blk = engine.ingest_frame(img, timestamp_s=idx * 2, label=lbl)
        times.append((time.perf_counter() - t0) * 1000.0)
        scores.append((idx, round(blk.task_score, 2), round(blk.salience_score, 4)))

    ans = engine.generate_answer(q, max_tokens=48)
    kept = engine.kept_frame_ids()
    hits = [e for e in exp if e.lower() in ans.lower()]
    return {
        "mode": mode,
        "passed": len(hits) == len(exp),
        "answer": ans,
        "key_in_l2_task": key_idx in kept["l2_task"],
        "key_in_l2_salience": key_idx in kept["l2_salience"],
        "kept": kept,
        "kv_tokens": engine.active_kv_tokens(),
        "peak_gib": round(mx.get_peak_memory() / (2**30), 3),
        "ms_per_frame": round(sum(times) / len(times), 1),
        "top5_task": sorted(scores, key=lambda x: x[1], reverse=True)[:5],
        "top5_sal": sorted(scores, key=lambda x: x[2], reverse=True)[:5],
    }


def main():
    model, processor = load(SNAPSHOT)

    # 1. High-Motion Multi-App Stream (30 frames, key=12 Invoice)
    goal_hm = "Find the Cloud Compute Invoice Number and Total Amount Due while I browse my apps."
    frames_hm = [
        (draw_invoice_target_frame(t), "KEY_INVOICE") if t == 12 else (draw_diverse_app_frame(t), f"app_{t}")
        for t in range(30)
    ]
    q_hm = "What were the Invoice Number and Total Amount Due? Reply briefly."
    exp_hm = ["8821", "4,390"]

    # 2. Re-verify Test A (Subtle DB Error at Frame 12 / 30 frames) with upgraded Shadow L2-Task + pure delta_ema
    goal_a = "Monitor my desktop terminal for any Database Timeout Error Code (DB_TIMEOUT) and failing shard."
    frames_a = [
        (draw_subtle_terminal_error_frame(t), "KEY_DB_ERR") if t == 12 else (draw_coding_frame(t), f"d_{t}")
        for t in range(30)
    ]
    q_a = "What were the exact DB_TIMEOUT error code and shard shown earlier? Reply briefly."
    exp_a = ["9314", "shard-07"]

    report = {}
    for name, key_idx, goal, frames, q, exp in [
        ("high_motion_30f_invoice_f12", 12, goal_hm, frames_hm, q_hm, exp_hm),
        ("subtle_err_30f_f12_recheck", 12, goal_a, frames_a, q_a, exp_a),
    ]:
        print(f"\n================ {name} (key={key_idx}) ================", flush=True)
        report[name] = []
        for mode in ["sliding_window_gdn", "task_only", "dual_track"]:
            r = run_arm(model, processor, mode, goal, frames, q, exp, key_idx)
            report[name].append(r)
            st = "PASS" if r["passed"] else "FAIL"
            print(
                f"  [{mode:18s}] {st} | KV={r['kv_tokens']:4d} | Peak={r['peak_gib']:.3f} GiB | "
                f"{r['ms_per_frame']:5.1f} ms/f | L2_T={r['kept']['l2_task']} L2_S={r['kept']['l2_salience']} | "
                f"Ans={r['answer']!r}",
                flush=True,
            )
            if mode == "dual_track":
                print(f"    top5_task={r['top5_task']}", flush=True)
                print(f"    top5_sal ={r['top5_sal']}", flush=True)

    out = RESULTS_DIR / "phase0c_high_motion_l2task.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved {out}", flush=True)


if __name__ == "__main__":
    main()
