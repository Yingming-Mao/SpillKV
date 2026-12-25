"""15-Minute Finale H200 Experiment Suite (Qwen3.5-9B, 1x NVIDIA H200):

Part 1 — Elastic-Backfill Medium/Long Video-MME (n=30, 64f/video, 4 LONG + 6 MEDIUM):
  Re-evaluates `mm_spillkv` (with Elastic L2-Task Backfill so unused score>0 slots are filled
  instead of wasted) + `clean_reprefill_same_frames` causal GDN L1 ablation on the exact same
  30 medium/long Video-MME questions.

Part 2 — 15-Episode Long-Stream GUI Action Control Benchmark (45 frames/ep):
  Evaluates memory-conditioned Accessibility Set-of-Mark (SoM) clicking + exact text typing:
    - 5 eps: Memory-Conditioned SoM Click (early instruction -> 30 distractors -> 6-button SoM panel)
    - 5 eps: Memory-Conditioned Exact Type (early terminal/invoice code -> 30 distractors -> input form)
    - 5 eps: High-Motion Cross-App SoM Click + Exact Type (diverse apps -> ticket dashboard)
  Compares: sliding_window | deltas | infinipot_v | mm_spillkv | full_kv.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_h200_suite import draw_coding_frame, draw_diverse_app_frame
from bench_videomme_h200 import find_video_files, parse_mcq_letter, sample_video_frames, select_videomme_items
from mm_spillkv_torch import TorchMultimodalSpillKV


def _font(size: int, mono: bool = False):
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
        if mono
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    )
    for p in cands:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_instruction_card(header: str, line1: str, line2: str, accent=(90, 40, 170)) -> Image.Image:
    img = Image.new("RGB", (448, 280), (24, 28, 36))
    d = ImageDraw.Draw(img)
    d.rectangle([28, 36, 420, 232], fill=(252, 250, 245), outline=accent, width=5)
    d.rectangle([28, 36, 420, 76], fill=accent)
    d.text((42, 46), header, fill=(255, 255, 255), font=_font(17))
    d.text((44, 104), line1, fill=(20, 20, 20), font=_font(17, mono=True))
    d.text((44, 150), line2, fill=(180, 25, 25), font=_font(17, mono=True))
    return img


def draw_som_panel(title: str, buttons: List[str], input_label: Optional[str] = None) -> Tuple[Image.Image, str]:
    """Render a realistic desktop dialog with numbered yellow Set-of-Mark badges [1]..[N]."""
    img = Image.new("RGB", (448, 280), (242, 245, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 448, 34], fill=(32, 62, 110))
    d.text((14, 8), title, fill=(255, 255, 255), font=_font(15))

    elem_lines = []
    y_cursor = 50
    if input_label:
        d.text((24, y_cursor), input_label, fill=(35, 35, 45), font=_font(14))
        d.rectangle([24, y_cursor + 22, 420, y_cursor + 52], fill=(255, 255, 255), outline=(90, 110, 140), width=2)
        d.text((34, y_cursor + 29), "| (focused text field)", fill=(130, 140, 155), font=_font(13, mono=True))
        y_cursor += 68

    # Draw 2 columns of 3 buttons with crisp red outlines + yellow [1]..[6] SoM badges
    for idx, label in enumerate(buttons, start=1):
        col = (idx - 1) % 2
        row = (idx - 1) // 2
        x0 = 24 + col * 206
        y0 = y_cursor + row * 50
        x1, y1 = x0 + 190, y0 + 36
        d.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(220, 45, 45), width=2)
        d.rectangle([x0, y0 - 12, x0 + 24, y0 + 6], fill=(255, 220, 0))
        d.text((x0 + 5, y0 - 11), str(idx), fill=(0, 0, 0), font=_font(13))
        d.text((x0 + 28, y0 + 9), label, fill=(20, 25, 35), font=_font(13))
        elem_lines.append(f"[{idx}] Button '{label}'")

    return img, "\n".join(elem_lines)


def build_gui_15_episodes(n_frames: int = 45) -> List[Dict]:
    eps = []
    # Group 1 (5 eps): Memory-Conditioned SoM Click
    click_specs = [
        ("Approve Staging", ["Approve Prod", "Approve Staging", "Rollback", "View Diff", "Pause CI", "Cancel"]),
        ("Export Parquet", ["Export CSV", "Export JSON", "Export Parquet", "Share Link", "Print", "Close"]),
        ("Restart Worker", ["Stop Cluster", "Restart Worker", "Drain Node", "Scale Up", "Logs", "Dismiss"]),
        ("Merge Squash", ["Rebase Merge", "Merge Commit", "Merge Squash", "Close PR", "Draft", "Cancel"]),
        ("Enable Canary", ["Full Rollout", "Enable Canary", "Abort Deploy", "Metrics", "Alerts", "Close"]),
    ]
    for s, (target_btn, btns) in enumerate(click_specs):
        rng = random.Random(100 + s)
        shuffled = list(btns)
        rng.shuffle(shuffled)
        target_id = shuffled.index(target_btn) + 1
        key_idx = min(10 + s * 2, n_frames - 3)
        frames = [draw_coding_frame(t, s) for t in range(n_frames - 1)]
        frames[key_idx] = draw_instruction_card(
            "TEAM OP INSTRUCTION",
            "When the action dialog opens:",
            f"Click ONLY: {target_btn}",
        )
        final_img, som_table = draw_som_panel("Operations Action Panel", shuffled)
        frames.append(final_img)
        eps.append({
            "id": f"som_click_{s}",
            "task_type": "som_click",
            "goal": "Watch for any team operation instruction telling me which button to click in the action panel.",
            "question": (
                f"Based on the instruction shown earlier and the current panel with numbered UI elements:\n{som_table}\n"
                'Output ONLY ONE JSON object: {"action": "click_som", "id": <number>}'
            ),
            "target_id": target_id,
            "target_text": None,
            "frames": frames,
        })

    # Group 2 (5 eps): Memory-Conditioned Exact Type
    type_specs = [
        ("REF-4829", "Ticket Reference Code"),
        ("AUTH-9104", "Verification Code"),
        ("SHARD-07B", "Failing Shard ID"),
        ("INV-6352", "Invoice Number"),
        ("KEY-2948", "Recovery Token"),
    ]
    for s, (code, field_name) in enumerate(type_specs):
        key_idx = min(11 + s * 2, n_frames - 3)
        frames = [draw_coding_frame(t, 20 + s) for t in range(n_frames - 1)]
        frames[key_idx] = draw_instruction_card(
            "SYSTEM RECORD",
            f"{field_name}:",
            f"VALUE = {code}",
            accent=(200, 45, 45),
        )
        final_img, _ = draw_som_panel("Support Form", ["Submit", "Cancel"], input_label=f"Enter {field_name}:")
        frames.append(final_img)
        eps.append({
            "id": f"exact_type_{s}",
            "task_type": "exact_type",
            "goal": f"Remember the exact {field_name} shown on screen so you can type it into the form later.",
            "question": (
                f"The cursor is in the '{field_name}' input field. Based on the exact value shown earlier, "
                'output ONLY ONE JSON object: {"action": "type", "text": "<exact value>"}'
            ),
            "target_id": None,
            "target_text": code,
            "frames": frames,
        })

    # Group 3 (5 eps): High-Motion Cross-App SoM Click + Exact Type
    joint_specs = [
        ("Escalate P1", "TKT-4920", ["Close Ticket", "Escalate P1", "Assign Bot", "Snooze", "Merge", "Archive"]),
        ("Refund Order", "ORD-7731", ["Hold Funds", "Refund Order", "Flag Fraud", "Contact", "Export", "Close"]),
        ("Rotate Secret", "SEC-3185", ["Delete Key", "Rotate Secret", "Audit Log", "Copy ID", "Pause", "Back"]),
        ("Approve Wire", "WIR-8402", ["Reject Wire", "Approve Wire", "Hold Review", "Receipt", "Print", "Exit"]),
        ("Trigger Backup", "BKP-5519", ["Drop Table", "Trigger Backup", "Vacuum", "Inspect", "Clone", "Close"]),
    ]
    for s, (target_btn, code, btns) in enumerate(joint_specs):
        rng = random.Random(200 + s)
        shuffled = list(btns)
        rng.shuffle(shuffled)
        target_id = shuffled.index(target_btn) + 1
        key_idx = min(12 + s * 2, n_frames - 3)
        frames = [draw_diverse_app_frame(t, 50 + s) for t in range(n_frames - 1)]
        frames[key_idx] = draw_instruction_card(
            "DISPATCH ALERT",
            f"Target Button: {target_btn}",
            f"Code to Type:  {code}",
            accent=(20, 120, 80),
        )
        final_img, som_table = draw_som_panel("Dispatch Console", shuffled, input_label="Dispatch Code:")
        frames.append(final_img)
        eps.append({
            "id": f"joint_hm_{s}",
            "task_type": "joint_som_and_type",
            "goal": "Find the Dispatch Alert specifying the Target Button and Code to Type while I browse apps.",
            "question": (
                f"Using the Dispatch Alert shown earlier and the current console UI elements:\n{som_table}\n"
                'Output ONLY ONE JSON object: {"action": "click_and_type", "id": <button number>, "text": "<exact code>"}'
            ),
            "target_id": target_id,
            "target_text": code,
            "frames": frames,
        })
    return eps


def parse_gui_json(raw: str) -> Dict:
    m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def run_part1_videomme_backfill(model, processor, device: torch.device, data_dir: Path) -> Dict:
    """Re-run mm_spillkv (with Elastic L2-Task Backfill) + Clean Re-prefill on exact 30 medium+long items."""
    mp4_dir = data_dir / "videos_ml"
    import bench_videomme_h200 as bv

    orig_find = bv.find_video_files
    bv.find_video_files = lambda _d: orig_find(mp4_dir)
    items = bv.select_videomme_items(data_dir, max_items=30)

    frame_cache: Dict[str, List[Tuple[int, Image.Image]]] = {}
    for it in items:
        vp = it["video_path"]
        if vp not in frame_cache:
            frame_cache[vp] = sample_video_frames(Path(vp), n_frames=64)

    sys_prompt = "You are a precise real-time video understanding assistant. Answer multiple-choice questions with ONLY the single letter A, B, C, or D."
    records = []
    print(f"\n================ PART 1: ELASTIC BACKFILL VIDEO-MME (n={len(items)}, 64f) ================", flush=True)
    for idx_it, it in enumerate(items):
        frames = frame_cache[it["video_path"]]
        opts_str = "\n".join(it["options"])
        q_prompt = f"Question: {it['question']}\nOptions:\n{opts_str}\nReply with ONLY the single best option letter (A, B, C, or D)."
        goal = f"Watch this video carefully to answer: {it['question']}"

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        gc.collect()
        eng = TorchMultimodalSpillKV(model, processor, device, mode="mm_spillkv", l0_frames=4, l2_task_cap=3, l2_sal_cap=3)
        eng.ingest_prefix(sys_prompt, goal)
        f_ms = []
        for ts, img in frames:
            tf0 = time.perf_counter()
            eng.ingest_frame(img, timestamp_s=ts)
            f_ms.append((time.perf_counter() - tf0) * 1000.0)

        raw_ans = eng.generate_answer(q_prompt, max_tokens=16)
        pred = parse_mcq_letter(raw_ans)
        correct = (pred == it["answer"])

        # Clean Re-prefill on exact same active frames (including elastic backfill!)
        active_frame_ids = sorted([b.block_id for b in eng._active_blocks() if b.kind == "frame"])
        clean_eng = TorchMultimodalSpillKV(model, processor, device, mode="full_kv")
        clean_eng.ingest_prefix(sys_prompt, goal)
        for fid in active_frame_ids:
            if 0 <= fid < len(frames):
                ts_k, img_k = frames[fid]
                clean_eng.ingest_frame(img_k, timestamp_s=ts_k, archive_it=False)
        raw_clean = clean_eng.generate_answer(q_prompt, max_tokens=16)
        clean_pred = parse_mcq_letter(raw_clean)
        clean_ok = (clean_pred == it["answer"])

        rec = {
            "question_id": it["question_id"],
            "video_id": it["video_id"],
            "duration": it["duration"],
            "gt": it["answer"],
            "pred": pred,
            "correct": correct,
            "clean_reprefill_pred": clean_pred,
            "clean_reprefill_correct": clean_ok,
            "active_kv_tokens": eng.active_kv_tokens(),
            "kept_frames_n": len(active_frame_ids),
            "peak_hbm_gib": round(torch.cuda.max_memory_allocated(device) / (2**30), 3),
            "mean_frame_ms": round(sum(f_ms) / len(f_ms), 1),
        }
        records.append(rec)
        print(
            f"  [{idx_it+1:2d}/{len(items)}] {it['duration']:6s} | mm_spillkv={'OK' if correct else 'NO'}({pred}) "
            f"| CleanReprefill={'OK' if clean_ok else 'NO'}({clean_pred}) | KV={rec['active_kv_tokens']:4d} ({rec['kept_frames_n']}f)",
            flush=True,
        )

    med = [r for r in records if r["duration"].lower() == "medium"]
    lng = [r for r in records if r["duration"].lower() == "long"]
    acc_all = round(100.0 * sum(r["correct"] for r in records) / len(records), 1)
    acc_clean = round(100.0 * sum(r["clean_reprefill_correct"] for r in records) / len(records), 1)
    summary = {
        "n": len(records),
        "mm_spillkv_backfill_acc_pct": acc_all,
        "medium_acc_pct": round(100.0 * sum(r["correct"] for r in med) / max(1, len(med)), 1),
        "long_acc_pct": round(100.0 * sum(r["correct"] for r in lng) / max(1, len(lng)), 1),
        "clean_reprefill_acc_pct": acc_clean,
        "gdn_l1_causal_delta_pp": round(acc_all - acc_clean, 1),
        "mean_kv_tokens": round(sum(r["active_kv_tokens"] for r in records) / len(records), 1),
        "mean_peak_hbm_gib": round(sum(r["peak_hbm_gib"] for r in records) / len(records), 3),
        "mean_frame_ms": round(sum(r["mean_frame_ms"] for r in records) / len(records), 1),
    }
    return {"summary": summary, "records": records}


def run_part2_gui_15(model, processor, device: torch.device) -> Dict:
    eps = build_gui_15_episodes(n_frames=45)
    modes = ["sliding_window", "deltas", "infinipot_v", "mm_spillkv", "full_kv"]
    sys_prompt = "You are Open-Skydive, a macOS GUI control agent. Output ONLY valid JSON matching the requested schema."
    records = []
    print(f"\n================ PART 2: 15-EPISODE LONG-STREAM GUI ACTION CONTROL (45f) ================", flush=True)

    for ep in eps:
        print(f"\n--- [{ep['id']} | {ep['task_type']} | target_id={ep['target_id']} text={ep['target_text']}] ---", flush=True)
        for mode in modes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            gc.collect()
            eng = TorchMultimodalSpillKV(model, processor, device, mode=mode, l0_frames=4, l2_task_cap=3, l2_sal_cap=3)
            eng.ingest_prefix(sys_prompt, ep["goal"])
            f_ms = []
            for idx, img in enumerate(ep["frames"]):
                tf0 = time.perf_counter()
                eng.ingest_frame(img, timestamp_s=idx * 2)
                f_ms.append((time.perf_counter() - tf0) * 1000.0)

            raw = eng.generate_answer(ep["question"], max_tokens=48)
            obj = parse_gui_json(raw)
            click_ok = (ep["target_id"] is None) or (str(obj.get("id", "")) == str(ep["target_id"]))
            type_ok = (ep["target_text"] is None) or (ep["target_text"].lower() in str(obj.get("text", "")).lower())
            exact_ok = click_ok and type_ok

            rec = {
                "id": ep["id"],
                "task_type": ep["task_type"],
                "mode": mode,
                "click_ok": click_ok if ep["target_id"] is not None else None,
                "type_ok": type_ok if ep["target_text"] is not None else None,
                "exact_ok": exact_ok,
                "kv_tokens": eng.active_kv_tokens(),
                "peak_hbm_gib": round(torch.cuda.max_memory_allocated(device) / (2**30), 3),
                "mean_frame_ms": round(sum(f_ms) / len(f_ms), 1),
                "raw": raw,
            }
            records.append(rec)
            print(
                f"  [{mode:14s}] {'PASS' if exact_ok else 'FAIL'} | click={rec['click_ok']} type={rec['type_ok']} | "
                f"KV={rec['kv_tokens']:4d} | {raw[:65]!r}",
                flush=True,
            )

    summary = {}
    for mode in modes:
        mr = [r for r in records if r["mode"] == mode]
        cl = [r for r in mr if r["click_ok"] is not None]
        ty = [r for r in mr if r["type_ok"] is not None]
        summary[mode] = {
            "n": len(mr),
            "exact_action_pct": round(100.0 * sum(r["exact_ok"] for r in mr) / len(mr), 1),
            "som_click_pct": round(100.0 * sum(r["click_ok"] for r in cl) / max(1, len(cl)), 1),
            "exact_type_pct": round(100.0 * sum(r["type_ok"] for r in ty) / max(1, len(ty)), 1),
            "mean_kv_tokens": round(sum(r["kv_tokens"] for r in mr) / len(mr), 1),
            "mean_peak_hbm_gib": round(sum(r["peak_hbm_gib"] for r in mr) / len(mr), 3),
            "mean_frame_ms": round(sum(r["mean_frame_ms"] for r in mr) / len(mr), 1),
        }
    return {"summary": summary, "records": records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="/workspace/models/Qwen3.5-9B")
    p.add_argument("--data-dir", type=str, default="/workspace/open-skydive/data/videomme")
    p.add_argument("--out", type=str, default="/workspace/open-skydive/results/h200_finale_9b.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        eps = build_gui_15_episodes(n_frames=16)
        assert len(eps) == 15
        assert parse_gui_json('{"action":"click_som","id":3}')["id"] == 3
        print(f"[bench_finale_h200 SELF-TEST PASS] Built {len(eps)} GUI SoM+Type episodes on CPU!")
        return

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    device = torch.device("cuda:0")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    print(f"Loaded Qwen3.5-9B VL in {time.perf_counter() - t0:.1f}s", flush=True)

    p1 = run_part1_videomme_backfill(model, processor, device, Path(args.data_dir))
    p2 = run_part2_gui_15(model, processor, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"videomme_backfill": p1, "gui_15_control": p2}, indent=2, ensure_ascii=False))
    print("\n================ FINALE SUMMARY ================", flush=True)
    print("PART 1 (Video-MME Elastic Backfill):", json.dumps(p1["summary"], indent=2), flush=True)
    print("PART 2 (15-Ep GUI Action Control):", json.dumps(p2["summary"], indent=2), flush=True)
    print(f"Saved {out_path}\n[FINALE H200 BENCH COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
