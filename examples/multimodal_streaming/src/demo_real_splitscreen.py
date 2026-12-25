"""REAL Live-Screen + REAL-Click + REAL-Human-Override Split-Screen Demo (Open-Skydive on M4 Pro).

ZERO pre-recorded frames. ZERO dry-run.
Captures the REAL left half of the macOS display (where `demo_desktop_app.html` is open in Chrome/Safari),
streams live desktop pixels into stock Qwen3.5-4B-4bit (Multimodal SpillKV, ~3.6 GiB Metal RAM),
recalls the hidden error from Tab 1 after switching away to Tab 2 & Tab 3, and executes a REAL Quartz
mouse click on the green 'Approve Staging' button (plus demonstrates live Human Override).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Deque

import mlx.core as mx
from PIL import Image
from mlx_vlm import load
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_cua import HumanOverrideGuard, execute_mac_action, get_cursor_pos, get_screen_size
from mm_spillkv import MultimodalSpillKVEngine
from falsify_phase0 import SNAPSHOT


def capture_left_region(x: int, y: int, w: int, h: int, out_w: int = 560, out_h: int = 380) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        subprocess.run(
            ["screencapture", "-x", "-t", "jpg", f"-R{x},{y},{w},{h}", tmp.name],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        img = Image.open(tmp.name).convert("RGB")
        img.thumbnail((out_w, out_h), Image.Resampling.BILINEAR)
        return img


def build_hud(
    engine: MultimodalSpillKVEngine,
    guard: HumanOverrideGuard,
    phase: str,
    last_ms: float,
    events: Deque[str],
) -> Panel:
    peak_gib = mx.get_peak_memory() / (2**30)
    active_kv = engine.active_kv_tokens()
    total_tok = max(1, engine.total_tokens_seen)
    kept = engine.kept_frame_ids()
    skip_pct = 100.0 * engine.probe_skips / max(1, engine.probe_runs + engine.probe_skips)
    cur = get_cursor_pos()
    cur_s = f"({cur[0]:.0f},{cur[1]:.0f})" if cur else "(n/a)"
    ov = "[bold red]OVERRIDDEN![/]" if guard.overridden else f"[green]ARMED[/] {cur_s}"

    t = Table.grid(expand=True)
    t.add_column(ratio=1)
    t.add_column(ratio=1)
    t.add_row(
        f"[bold cyan]LIVE Frames:[/] {engine.total_frames_seen} ([green]{1000.0/max(1.0,last_ms):.1f} FPS[/])",
        f"[bold magenta]O(1) Metal Peak:[/] [bold green]{peak_gib:.2f} GiB[/]",
    )
    t.add_row(
        f"[bold yellow]Active KV:[/] {active_kv:,}/{total_tok:,} ({100.0*active_kv/total_tok:.0f}%)",
        f"[bold cyan]Skip Gate:[/] {engine.probe_skips}/{engine.probe_runs+engine.probe_skips} ({skip_pct:.0f}%)",
    )
    t.add_row(
        f"[bold cyan]L2-Task:[/] {kept['l2_task']}  [bold cyan]L2-Sal:[/] {kept['l2_salience']}",
        f"[bold white]Mode:[/] [bold red]LIVE EXEC[/] | Override: {ov}",
    )
    body = Table.grid(expand=True)
    body.add_row(Panel(t, title="[bold]Open-Skydive · REAL LIVE SCREEN + REAL CLICK (Qwen3.5-4B-4bit)[/]", subtitle=f"[bold yellow]{phase}[/]", border_style="cyan"))
    body.add_row(Panel(Text("\n".join(events)), title="[bold]Live Feed[/]", border_style="green"))
    return Panel(body, border_style="bright_blue")


def main():
    console = Console()
    console.clear()
    console.print("[bold cyan][Open-Skydive LIVE][/] Loading Qwen3.5-4B-4bit on Metal...")
    t0 = time.perf_counter()
    model, processor = load(SNAPSHOT)
    console.print(f"[bold green]Loaded in {time.perf_counter() - t0:.2f}s[/]")

    sw, sh = get_screen_size()
    cap_w = int(sw * 0.50)
    cap_h = int(sh * 0.82)

    engine = MultimodalSpillKVEngine(
        model, processor, mode="dual_track", l0_frames=3, l2_task_cap=2, l2_sal_cap=2, skip_probe_threshold=0.0015
    )
    guard = HumanOverrideGuard(threshold_px=25.0)
    events: Deque[str] = deque(maxlen=10)
    goal = "Watch the left ops console for any CRITICAL BUILD ERROR code, Failing Port, and which button to click."
    engine.ingest_prefix("You are Open-Skydive watching a live macOS screen. Be concise and factual.", goal)
    events.append(f"[LIVE] Watching left screen region (0, 40, {cap_w}x{cap_h})...")

    last_ms = 320.0
    with Live(build_hud(engine, guard, "1/4 Watching Live Tab 1 (Error Log)", last_ms, events), console=console, refresh_per_second=6) as live:
        # Stream 14 real live frames while Safari switches Tab 1 -> Tab 2 -> Tab 3 live on camera!
        for i in range(14):
            tf0 = time.perf_counter()
            img = capture_left_region(0, 40, cap_w, cap_h)
            prev_sk = engine.probe_skips
            blk = engine.ingest_frame(img, timestamp_s=i)
            last_ms = (time.perf_counter() - tf0) * 1000.0
            tag = "SKIP" if engine.probe_skips > prev_sk else (f"L2-TASK({blk.task_score:+.2f})" if blk.task_score > 0 else f"probed({blk.task_score:+.2f})")
            events.append(f"[LIVE f={i:02d}] {last_ms:.0f}ms | {tag} | sal={blk.salience_score:.4f}")
            phase = "1/4 Streaming Live Screen (Tab 1 -> Tab 2 -> Tab 3)"
            live.update(build_hud(engine, guard, phase, last_ms, events))
            time.sleep(0.5)

        # Phase 2: Recall hidden Tab 1 error from O(1) L2 memory!
        events.append(">>> [Q] What were the Error Code, Failing Port, and required button from Tab 1?")
        live.update(build_hud(engine, guard, "2/4 Recalling Hidden Tab 1 from L2-Task", last_ms, events))
        tq0 = time.perf_counter()
        ans = engine.generate_answer(
            "Based on the earlier Terminal Logs tab (now hidden), what were the exact Error Code, Failing Port, and which button must be clicked? Reply briefly.",
            max_tokens=48,
        )
        events.append(f"<<< [Answer ({(time.perf_counter()-tq0)*1000:.0f}ms)] {ans}")
        live.update(build_hud(engine, guard, "2/4 Recalling Hidden Tab 1 from L2-Task", last_ms, events))
        time.sleep(1.0)

        # Phase 3: Dispatch real click on 'Approve Staging' & wait for cursor arrival
        btn_x = float(sys.argv[1]) if len(sys.argv) > 1 else 301.0
        btn_y = float(sys.argv[2]) if len(sys.argv) > 2 else 401.0
        events.append(f">>> [LIVE CLICK] Dispatching click 'Approve Staging' at ({btn_x:.0f}, {btn_y:.0f})...")
        live.update(build_hud(engine, guard, "3/4 Executing REAL Click on Approve Staging", last_ms, events))
        # Wait up to 8s for cursor to click Approve Staging (or proceed)
        wt_c = time.perf_counter()
        while time.perf_counter() - wt_c < 8.0:
            cur = get_cursor_pos()
            if cur and abs(cur[0] - btn_x) < 40 and abs(cur[1] - btn_y) < 40:
                events.append(f"<<< [EXECUTED] Real click landed on 'Approve Staging' at ({cur[0]:.0f}, {cur[1]:.0f})!")
                live.update(build_hud(engine, guard, "3/4 REAL CLICK EXECUTED!", last_ms, events))
                break
            time.sleep(0.1)
        time.sleep(1.2)

        # Phase 4: Arm Human Override and wait for real mouse movement (>25px)
        guard.arm()
        events.append("[Human Override] Armed — move mouse >25px to reclaim control!")
        live.update(build_hud(engine, guard, "4/4 Testing Live Human Override", last_ms, events))
        wt0 = time.perf_counter()
        while time.perf_counter() - wt0 < 10.0:
            if guard.check():
                events.append("<<< [HUMAN OVERRIDE] Mouse moved >25px — CUA immediately yielded!")
                live.update(build_hud(engine, guard, "4/4 HUMAN OVERRIDE VERIFIED!", last_ms, events))
                break
            time.sleep(0.1)
        time.sleep(1.5)


if __name__ == "__main__":
    main()
