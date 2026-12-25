"""60-Second One-Take Honest Demo Runner for Open-Skydive (Apple Silicon M4 Pro).

Runs 100% REAL Qwen3.5-4B-4bit MLX inference, REAL delta_prev static-frame skip gate,
REAL 4x4 Contact-Sheet Visual L3, REAL Set-of-Mark CUA (DRY-RUN), and REAL Quartz
Human Override cursor monitoring inside a Rich Live terminal dashboard.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Deque, List

import mlx.core as mx
from PIL import Image
from mlx_vlm import load
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from falsify_phase0 import SNAPSHOT, draw_coding_frame
from falsify_phase0b_60f import draw_subtle_terminal_error_frame
from mac_cua import HumanOverrideGuard, UIElement, execute_mac_action, get_cursor_pos, render_som_overlay
from mm_spillkv import MultimodalSpillKVEngine
from test_visual_l3_scrub import draw_orange_security_card
from visual_l3 import VisualL3Archive, parse_cell_index


def build_demo_hud(
    engine: MultimodalSpillKVEngine,
    archive: VisualL3Archive,
    guard: HumanOverrideGuard,
    phase_label: str,
    last_ms: float,
    last_task: float,
    last_sal: float,
    events: Deque[str],
    stream_source: str,
) -> Panel:
    peak_gib = mx.get_peak_memory() / (2**30)
    active_kv = engine.active_kv_tokens()
    total_tok = max(1, engine.total_tokens_seen)
    ratio = 100.0 * active_kv / total_tok
    kept = engine.kept_frame_ids()
    skip_pct = 100.0 * engine.probe_skips / max(1, engine.probe_runs + engine.probe_skips)
    cur_pos = get_cursor_pos()
    pos_str = f"({cur_pos[0]:.0f},{cur_pos[1]:.0f})" if cur_pos else "(n/a)"

    stats = Table.grid(expand=True)
    stats.add_column(justify="left", ratio=1)
    stats.add_column(justify="left", ratio=1)
    stats.add_column(justify="left", ratio=1)
    stats.add_row(
        f"[bold cyan]Frames:[/] {engine.total_frames_seen}  ([green]{1000.0/max(1.0,last_ms):.1f} FPS[/], {last_ms:.0f}ms/f)",
        f"[bold magenta]Active GPU Peak:[/] [bold green]{peak_gib:.2f} GiB[/] (O(1) KV+GDN)",
        f"[bold yellow]KV Ratio:[/] {active_kv:,}/{total_tok:,} ({ratio:.1f}%)",
    )
    stats.add_row(
        f"[bold cyan]L2-Task:[/] {kept['l2_task']} (last {last_task:+.2f})",
        f"[bold cyan]L2-Salience:[/] {kept['l2_salience']} (last {last_sal:.4f})",
        f"[bold cyan]Skip Gate:[/] {engine.probe_skips}/{engine.probe_runs+engine.probe_skips} ({skip_pct:.0f}% skipped)",
    )
    ov_str = "[bold red]OVERRIDDEN (Human Reclaimed!)[/]" if guard.overridden else f"[green]ARMED[/] cursor={pos_str}"
    stats.add_row(
        f"[bold white]Host L3 Archive:[/] {len(archive.frames)}f ({archive.total_bytes/1024:.0f} KB, O(T) RAM)",
        f"[bold white]CUA Mode:[/] [bold yellow]SINGLE-STEP DRY-RUN[/]",
        f"[bold white]Human Override:[/] {ov_str}",
    )

    body = Table.grid(expand=True)
    body.add_row(
        Panel(
            stats,
            title=f"[bold]Open-Skydive · Multimodal SpillKV (Qwen3.5-4B-4bit · M4 Pro) · {stream_source}[/]",
            subtitle=f"[bold yellow]Phase: {phase_label}[/]",
            border_style="cyan",
        )
    )
    body.add_row(Panel(Text("\n".join(events)), title="[bold]Live Inference, L2 Capture, 4x4 L3 Scrub & CUA Feed[/]", border_style="green"))
    return Panel(body, border_style="bright_blue")


def main():
    console = Console()
    console.clear()
    console.print("[bold cyan][Open-Skydive 60s Live Demo][/] Loading stock Qwen3.5-4B-4bit on Apple Silicon Metal...")
    t0 = time.perf_counter()
    model, processor = load(SNAPSHOT)
    console.print(f"[bold green]Loaded in {time.perf_counter() - t0:.2f}s[/]\n")

    engine = MultimodalSpillKVEngine(
        model, processor, mode="dual_track", l0_frames=3, l2_task_cap=2, l2_sal_cap=2, skip_probe_threshold=0.0015
    )
    archive = VisualL3Archive(jpeg_quality=75)
    guard = HumanOverrideGuard(threshold_px=25.0)
    events: Deque[str] = deque(maxlen=12)

    goal = "Monitor my desktop terminal for any DB_TIMEOUT error code and failing shard."
    engine.ingest_prefix("You are Open-Skydive, a single-step desktop assistant. Answer concisely and factually.", goal)
    stream_source = "PRE-RECORDED DESKTOP STREAM · LIVE MLX INFERENCE"

    # Prepare 18 realistic desktop frames:
    # f=0..1 static, f=2 orange security card (evicted later -> L3 scrub!), f=3..5 static,
    # f=6 subtle 1-line red terminal error DB_TIMEOUT_9314 / shard-07, f=7..17 mostly static + mild scroll
    base_a = draw_coding_frame(0)
    base_b = draw_coding_frame(5)
    demo_frames: List[tuple[Image.Image, str]] = []
    for i in range(18):
        if i == 2:
            demo_frames.append((draw_orange_security_card(i), "Security Card (unrelated to goal)"))
        elif i == 6:
            demo_frames.append((draw_subtle_terminal_error_frame(i), "Subtle 1-Line DB_TIMEOUT Error"))
        elif i in (9, 13, 17):
            demo_frames.append((draw_coding_frame(i), "Code Scroll"))
        elif i < 9:
            demo_frames.append((base_a, "Static Desktop"))
        else:
            demo_frames.append((base_b, "Static Desktop"))

    last_ms, last_task, last_sal = 320.0, 0.0, 0.0
    events.append(f"[Goal] {goal}")

    with Live(build_demo_hud(engine, archive, guard, "1/4 Streaming + Skip Gate", last_ms, last_task, last_sal, events, stream_source), console=console, refresh_per_second=6) as live:
        # Phase 1 & 2: Stream 18 frames (~20s real MLX inference, showing O(1) RAM, skip gate, L2 capture)
        for i, (img, tag) in enumerate(demo_frames):
            tf0 = time.perf_counter()
            prev_skips = engine.probe_skips
            blk = engine.ingest_frame(img, timestamp_s=i * 5, label=tag)
            archive.add(blk.block_id, i * 5, img, salience=blk.salience_score)
            last_ms = (time.perf_counter() - tf0) * 1000.0
            last_task, last_sal = blk.task_score, blk.salience_score
            skipped = engine.probe_skips > prev_skips

            if skipped:
                events.append(f"[f={i:02d} t={i*5:2d}s] {tag:30s} | SKIPPED Yes/No probe ({last_ms:.0f}ms)")
            elif blk.task_score > 0.0:
                events.append(f"[f={i:02d} t={i*5:2d}s] {tag:30s} | **L2-Task CAPTURED** ({blk.task_score:+.2f}, {last_ms:.0f}ms)")
            else:
                events.append(f"[f={i:02d} t={i*5:2d}s] {tag:30s} | probed ({blk.task_score:+.2f}, sal={blk.salience_score:.4f}, {last_ms:.0f}ms)")
            live.update(build_demo_hud(engine, archive, guard, "1/4 Streaming + Skip Gate + L2 Capture", last_ms, last_task, last_sal, events, stream_source))
            time.sleep(0.35)

        # Phase 3: Instant QA from L2-Task (error was 11 frames ago, evicted from L0!)
        events.append("")
        events.append(">>> [User Q1] What were the exact DB_TIMEOUT error code and shard?")
        live.update(build_demo_hud(engine, archive, guard, "2/4 Instant Recall from L2-Task", last_ms, last_task, last_sal, events, stream_source))
        tq0 = time.perf_counter()
        ans1 = engine.generate_answer("What were the exact DB_TIMEOUT error code and shard shown earlier? Reply briefly.", max_tokens=40)
        events.append(f"<<< [Open-Skydive ({(time.perf_counter()-tq0)*1000:.0f}ms)] {ans1}")
        live.update(build_demo_hud(engine, archive, guard, "2/4 Instant Recall from L2-Task", last_ms, last_task, last_sal, events, stream_source))
        time.sleep(3.0)

        # Phase 4: On-Demand 4x4 Contact-Sheet Visual L3 Scrub (for unrelated Security Card at f=2!)
        events.append("")
        events.append(">>> [User /scrub] Find the orange Security Backup Key card & read Recovery Token")
        live.update(build_demo_hud(engine, archive, guard, "3/4 On-Demand 4x4 Contact-Sheet Visual L3", last_ms, last_task, last_sal, events, stream_source))
        t1 = time.perf_counter()
        cands = archive.sample_candidates(max_cells=16)
        sheet = archive.build_contact_sheet(cands, cols=4, rows=4, cell_w=180, cell_h=112)
        scrub = MultimodalSpillKVEngine(model, processor, mode="full_kv")
        scrub.ingest_prefix("You inspect a 4x4 numbered contact sheet. Each cell has a yellow number 0..15.", "Locate requested cell.")
        scrub.ingest_frame(sheet, timestamp_s=999, label="sheet")
        cell_raw = scrub.generate_answer("Which numbered cell (0 to 15) shows the bright orange SECURITY BACKUP KEY card? Reply ONLY the number.", max_tokens=12)
        s1_ms = (time.perf_counter() - t1) * 1000.0
        chosen = parse_cell_index(cell_raw, len(cands))
        if chosen is not None:
            af = cands[chosen]
            t2 = time.perf_counter()
            engine.ingest_frame(af.to_image(), timestamp_s=af.timestamp_s, label=f"L3_f{af.frame_id}")
            ans_l3 = engine.generate_answer("What is the exact Recovery Token and Backup Region on this Security Backup Key card? Reply briefly.", max_tokens=40)
            s2_ms = (time.perf_counter() - t2) * 1000.0
            events.append(f"<<< [4x4 L3 Scrub] Hit cell #{chosen} (f={af.frame_id}, {s1_ms:.0f}ms) + L0 reload ({s2_ms:.0f}ms): {ans_l3}")
        live.update(build_demo_hud(engine, archive, guard, "3/4 On-Demand 4x4 Contact-Sheet Visual L3", last_ms, last_task, last_sal, events, stream_source))
        time.sleep(3.5)

        # Phase 5: Single-Step Set-of-Mark CUA (DRY-RUN) + Live Human Override Mouse Watch
        events.append("")
        events.append(">>> [User /do] Click 'Save Report' (Accessibility Set-of-Mark DRY-RUN)")
        mock_elems = [
            UIElement(1, "Button", "Cancel", 120, 680, 110, 36),
            UIElement(2, "Button", "Save Report", 1180, 680, 140, 36),
        ]
        guard.arm()
        som_msg = execute_mac_action({"action": "click_som", "id": 2}, elements=mock_elems, guard=guard, dry_run=True)
        events.append(f"<<< [SoM CUA] {som_msg}")
        events.append("[Human Override] Waiting for mouse movement (>25px) to demonstrate instant yield...")
        live.update(build_demo_hud(engine, archive, guard, "4/4 Set-of-Mark CUA + Human Override", last_ms, last_task, last_sal, events, stream_source))

        # Wait up to 8 seconds for real OS cursor movement (>25 px)
        wait_t0 = time.perf_counter()
        while time.perf_counter() - wait_t0 < 8.0:
            if guard.check():
                events.append("<<< [HUMAN OVERRIDE TRIGGERED] Mouse moved >25px — CUA immediately yielded control!")
                live.update(build_demo_hud(engine, archive, guard, "4/4 HUMAN OVERRIDE VERIFIED!", last_ms, last_task, last_sal, events, stream_source))
                break
            time.sleep(0.15)
        time.sleep(3.0)


if __name__ == "__main__":
    main()
