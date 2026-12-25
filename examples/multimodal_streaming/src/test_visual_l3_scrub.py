"""Verify Visual L3 Contact-Sheet Scrubbing (4x4 Grid -> Full-Res L0 Reload) on M4 Pro.

Tests the exact "eternal video retrieval problem":
  - 16 diverse desktop frames are archived in VisualL3Archive (host RAM, 0 GPU VRAM).
  - Target Frame #9 is a pure-visual orange Security Key / Backup Code card
    ("KEY-6194 / Zone: Tokyo-3") that was COMPLETELY EVICTED from GPU KV (L0 only has frames 13-15!).
  - Step 1: Model inspects ONE 4x4 Contact Sheet image (all 16 frames in 1 visual forward!)
            to locate the orange security card cell index.
  - Step 2: Engine loads ONLY that chosen full-res frame into L0 (zero prefix recomputation)
            and reads the exact fine-grained code ("KEY-6194", "Tokyo-3").
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image, ImageDraw
from mlx_vlm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from falsify_phase0 import SNAPSHOT, RESULTS_DIR, _font
from test_high_motion_l2task import draw_diverse_app_frame
from mm_spillkv import MultimodalSpillKVEngine
from visual_l3 import VisualL3Archive, parse_cell_index


def draw_orange_security_card(idx: int) -> Image.Image:
    """Visually distinct bright orange security backup card (fine-grained text unreadable in tiny thumb,
    so Step 1 must spot the orange card visually, and Step 2 must reload full-res frame to read text!)."""
    img = Image.new("RGB", (448, 280), (255, 140, 20))
    d = ImageDraw.Draw(img)
    d.rectangle([24, 24, 424, 256], fill=(255, 248, 235), outline=(220, 85, 0), width=6)
    d.rectangle([24, 24, 424, 72], fill=(230, 95, 0))
    d.text((40, 36), "SECURITY BACKUP KEY", fill=(255, 255, 255), font=_font(20))
    d.text((44, 102), "Recovery Token: KEY-6194", fill=(20, 20, 20), font=_font(18, mono=True))
    d.text((44, 144), "Backup Region:  Tokyo-3", fill=(20, 20, 20), font=_font(18, mono=True))
    d.text((44, 188), "Status:         ACTIVE", fill=(20, 130, 40), font=_font(16, mono=True))
    return img


def main():
    print("Loading Qwen3.5-4B-4bit ...", flush=True)
    model, processor = load(SNAPSHOT)

    # Build 16-frame diverse stream with target at Frame 9
    archive = VisualL3Archive(jpeg_quality=75)
    frames = []
    for i in range(16):
        img = draw_orange_security_card(i) if i == 9 else draw_diverse_app_frame(i)
        frames.append(img)
        archive.add(frame_id=i, timestamp_s=i * 5, image=img)

    print(
        f"Visual L3 Archive: {len(archive.frames)} frames = {archive.total_bytes / 1024:.1f} KB "
        f"({archive.total_bytes / len(archive.frames) / 1024:.1f} KB/frame)",
        flush=True,
    )

    # Stream into sliding_window_gdn (NO L2! Frame 9 is guaranteed evicted before Frame 15!)
    engine = MultimodalSpillKVEngine(model, processor, mode="sliding_window_gdn", l0_frames=3)
    engine.ingest_prefix(
        "You are Open-Skydive, a real-time desktop assistant.",
        "Monitor my general browsing.",
    )
    for i, img in enumerate(frames):
        engine.ingest_frame(img, timestamp_s=i * 5)

    # Baseline check: without Visual L3, model cannot know Frame 9
    q_final = "What were the exact Recovery Token and Backup Region shown on the orange Security Backup Key card? Reply briefly."
    ans_before = engine.generate_answer(q_final, max_tokens=40)
    print(f"[Before L3 Scrub] KV={engine.active_kv_tokens()} | Ans={ans_before!r}", flush=True)

    # Step 1: Build 4x4 Contact Sheet (16 frames -> 1 single image!)
    t1 = time.perf_counter()
    cands = archive.sample_candidates(max_cells=16)
    sheet = archive.build_contact_sheet(cands, cols=4, rows=4, cell_w=180, cell_h=112)
    sheet.save(RESULTS_DIR / "contact_sheet_4x4.jpg", quality=85)

    # Ask VLM on the single Contact Sheet image (uses a fresh lightweight scrub call or same engine)
    scrub_engine = MultimodalSpillKVEngine(model, processor, mode="full_kv")
    scrub_engine.ingest_prefix(
        "You inspect a 4x4 numbered contact sheet of desktop screenshots. Each cell has a yellow number 0 to 15 in its top-left corner.",
        "Locate the requested screen cell number.",
    )
    scrub_engine.ingest_frame(sheet, timestamp_s=999, label="contact_sheet")
    cell_ans = scrub_engine.generate_answer(
        "Which numbered cell (0 to 15) shows the bright orange 'SECURITY BACKUP KEY' card? Reply with ONLY the single cell number.",
        max_tokens=16,
    )
    step1_ms = (time.perf_counter() - t1) * 1000.0
    chosen_idx = parse_cell_index(cell_ans, len(cands))
    print(f"[Step 1: 4x4 Contact Sheet] {step1_ms:.0f} ms | Raw={cell_ans!r} -> cell={chosen_idx} (expected 9)", flush=True)

    # Step 2: Load ONLY the chosen full-res frame from Visual L3 into main engine's L0 (zero prefix recompute!)
    t2 = time.perf_counter()
    ans_after = ""
    if chosen_idx is not None:
        recalled_img = cands[chosen_idx].to_image()
        engine.ingest_frame(recalled_img, timestamp_s=cands[chosen_idx].timestamp_s, label=f"L3_recalled_f{cands[chosen_idx].frame_id}")
        ans_after = engine.generate_answer(q_final, max_tokens=48)
    step2_ms = (time.perf_counter() - t2) * 1000.0
    passed = ("6194" in ans_after) and ("tokyo-3" in ans_after.lower())
    print(f"[Step 2: L0 Full-Res Reload] {step2_ms:.0f} ms | PASS={passed} | Ans={ans_after!r}", flush=True)
    print(f"Peak Metal Mem: {mx.get_peak_memory()/2**30:.3f} GiB", flush=True)

    out = {
        "archive_kb": round(archive.total_bytes / 1024, 2),
        "kb_per_frame": round(archive.total_bytes / len(archive.frames) / 1024, 2),
        "ans_before_l3": ans_before,
        "step1_contact_sheet_ms": round(step1_ms, 1),
        "step1_raw": cell_ans,
        "step1_chosen_cell": chosen_idx,
        "step1_exact_hit": chosen_idx == 9,
        "step2_reload_answer_ms": round(step2_ms, 1),
        "ans_after_l3": ans_after,
        "passed": passed,
        "peak_mem_gib": round(mx.get_peak_memory() / (2**30), 3),
    }
    (RESULTS_DIR / "phase0d_visual_l3_scrub.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"Saved {RESULTS_DIR / 'phase0d_visual_l3_scrub.json'}", flush=True)


if __name__ == "__main__":
    main()
