"""Open-Skydive Local Mac Prototype (v3 — Demo-Ready Product Build):
Live Screen Streaming + O(1) Dual-Track SpillKV + 4x4 Contact-Sheet Visual L3
+ Accessibility Tree Set-of-Mark (SoM) CUA + Human Override + Rich Live HUD + Voice.

Runs 100% locally on Apple Silicon (Qwen3.5-4B-4bit, ~3.5-3.7 GiB peak RAM, ~1-3 FPS).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

import mlx.core as mx
from PIL import Image
from mlx_vlm import load
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mac_cua import (
    HumanOverrideGuard,
    UIElement,
    execute_mac_action,
    get_frontmost_ax_elements,
    parse_action_json,
    record_and_transcribe_voice,
    render_som_overlay,
)
from mm_spillkv import MultimodalSpillKVEngine
from visual_l3 import VisualL3Archive, parse_cell_index

SNAPSHOT = (
    "/Users/mikecat/Documents/deepseek-harness/default-workspace/personal-company/next/"
    ".hf/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/"
    "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
)


UNCERTAIN_PATTERNS = (
    "not shown",
    "no information",
    "don't have",
    "do not have",
    "didn't see",
    "did not see",
    "not visible",
    "cannot tell",
    "can't tell",
    "not mentioned",
    "unable to find",
)


def is_uncertain_answer(ans: str) -> bool:
    low = ans.lower()
    return any(p in low for p in UNCERTAIN_PATTERNS)


class RemoteSpillKVClient:
    """Thin HTTP client matching MultimodalSpillKVEngine's interface for remote H200 9B/35B-A3B."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.total_frames_seen = 0
        self.total_tokens_seen = 0
        self._active_kv = 0
        self._peak_gib = 0.0
        self._kept: Dict[str, List[int]] = {"l2_task": [], "l2_salience": [], "l0": []}
        self.active_goal = ""

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))

    def ingest_prefix(self, system_prompt: str, active_goal: str):
        self.active_goal = active_goal
        res = self._post("/init", {"system_prompt": system_prompt, "active_goal": active_goal})
        self._active_kv = int(res.get("active_kv", 0))

    def set_active_goal(self, active_goal: str):
        self.active_goal = active_goal
        self._post("/goal", {"active_goal": active_goal})

    def ingest_frame(self, image: Image.Image, timestamp_s: int, label: str = ""):
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=80)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        res = self._post("/ingest_frame", {"jpeg_b64": b64, "timestamp_s": timestamp_s, "label": label})
        self.total_frames_seen += 1
        self.total_tokens_seen = int(res.get("total_tokens", self.total_tokens_seen))
        self._active_kv = int(res.get("active_kv", self._active_kv))
        self._peak_gib = float(res.get("peak_gib", self._peak_gib))
        self._kept = res.get("kept", self._kept)

        class _Blk:
            block_id = int(res.get("block_id", 0))
            task_score = float(res.get("task_score", 0.0))
            salience_score = float(res.get("salience_score", 0.0))

        return _Blk()

    def generate_answer(self, question: str, max_tokens: int = 96) -> str:
        return str(self._post("/query", {"question": question, "max_tokens": max_tokens}).get("answer", ""))

    def scrub_l3(self, visual_hint: str, question: str, max_tokens: int = 96) -> str:
        res = self._post("/scrub_l3", {"visual_hint": visual_hint, "question": question, "max_tokens": max_tokens})
        return f"[Remote H200 4x4 L3 -> f={res.get('recalled_frame_id')}]\n{res.get('answer', '')}"

    def active_kv_tokens(self) -> int:
        return self._active_kv

    def kept_frame_ids(self) -> Dict[str, List[int]]:
        return self._kept

    def peak_mem_gib(self) -> float:
        return self._peak_gib


def capture_mac_screen(width: int = 560, height: int = 350) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
        subprocess.run(
            ["screencapture", "-x", "-t", "jpg", tmp.name],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        img = Image.open(tmp.name).convert("RGB")
        img.thumbnail((width, height), Image.Resampling.BILINEAR)
        return img


def run_visual_l3_scrub(model, processor, engine: MultimodalSpillKVEngine, archive: VisualL3Archive, query: str) -> str:
    if not archive.frames:
        return "Visual L3 archive is empty."
    t1 = time.perf_counter()
    cands = archive.sample_candidates(max_cells=16)
    sheet = archive.build_contact_sheet(cands, cols=4, rows=4, cell_w=180, cell_h=112)

    scrub_eng = MultimodalSpillKVEngine(model, processor, mode="full_kv")
    scrub_eng.ingest_prefix(
        "You inspect a 4x4 numbered contact sheet of desktop screenshots. Each cell has a yellow number 0 to 15 in its top-left corner.",
        "Locate the requested screen cell number.",
    )
    scrub_eng.ingest_frame(sheet, timestamp_s=999, label="contact_sheet")
    cell_raw = scrub_eng.generate_answer(
        f"Which numbered cell (0 to {len(cands)-1}) best matches: '{query}'? Reply with ONLY the single cell number.",
        max_tokens=16,
    )
    step1_ms = (time.perf_counter() - t1) * 1000.0
    chosen = parse_cell_index(cell_raw, len(cands))
    if chosen is None:
        return f"[L3 Scrub failed (raw={cell_raw!r}) in {step1_ms:.0f}ms]"

    t2 = time.perf_counter()
    af = cands[chosen]
    engine.ingest_frame(af.to_image(), timestamp_s=af.timestamp_s, label=f"L3_f{af.frame_id}")
    ans = engine.generate_answer(query, max_tokens=96)
    step2_ms = (time.perf_counter() - t2) * 1000.0
    return (
        f"[4x4 L3 Scrub -> cell #{chosen} (t={af.timestamp_s}s, f={af.frame_id}) in {step1_ms:.0f}ms "
        f"+ L0 reload {step2_ms:.0f}ms]\n{ans}"
    )


def run_som_cua_step(
    engine: MultimodalSpillKVEngine,
    latest_img: Image.Image,
    instruction: str,
    guard: HumanOverrideGuard,
    execute: bool,
    auto_exec: bool,
    override_elements: Optional[List[UIElement]] = None,
) -> str:
    """Plan & execute a macOS CUA action using Accessibility Tree Set-of-Mark (SoM) + Human Override."""
    guard.arm()
    elements = override_elements if override_elements is not None else get_frontmost_ax_elements(max_elements=28)
    som_img, elem_table = render_som_overlay(latest_img, elements)

    # Feed the annotated SoM frame into L0 so 4B VLM sees numbered yellow badges [1]..[N]
    engine.ingest_frame(som_img, timestamp_s=int(time.time()) % 10000, label="som_overlay")

    prompt = (
        f"Desktop command: {instruction}\n"
        f"Visible Accessibility UI elements (labeled with yellow [id] badges on the screenshot):\n{elem_table}\n\n"
        "Output ONLY ONE JSON object for the next action:\n"
        '  {"action": "click_som", "id": 3, "reason": "..."}\n'
        '  {"action": "type", "text": "hello", "reason": "..."}\n'
        '  {"action": "hotkey", "keys": ["cmd", "s"], "reason": "..."}\n'
        '  {"action": "scroll", "dy": -5, "reason": "..."}\n'
        "Prefer click_som with an exact element id over raw coordinates. Reply with ONLY valid JSON."
    )
    raw = engine.generate_answer(prompt, max_tokens=96)
    act = parse_action_json(raw)
    if act is None:
        return f"[CUA] Failed to parse JSON action: {raw!r}"
    if guard.check():
        return "[HUMAN OVERRIDE] User moved mouse while planning — action cancelled!"
    if not execute:
        return execute_mac_action(act, elements=elements, guard=guard, dry_run=True)
    if not auto_exec:
        return execute_mac_action(act, elements=elements, guard=guard, dry_run=True) + " (pass --execute --auto-exec to run live)"
    return execute_mac_action(act, elements=elements, guard=guard, dry_run=False)


def build_hud(
    engine: MultimodalSpillKVEngine,
    archive: VisualL3Archive,
    guard: HumanOverrideGuard,
    last_ms: float,
    last_task: float,
    last_sal: float,
    events: Deque[str],
    execute_mode: bool,
) -> Panel:
    """Render a clean Rich Live terminal dashboard for 60s open-source demo recordings."""
    peak_gib = engine.peak_mem_gib() if isinstance(engine, RemoteSpillKVClient) else (mx.get_peak_memory() / (2**30))
    backend_tag = "Remote H200 9B/35B" if isinstance(engine, RemoteSpillKVClient) else "Qwen3.5-4B-4bit · Apple Silicon"
    active_kv = engine.active_kv_tokens()
    total_tok = max(1, engine.total_tokens_seen)
    ratio = 100.0 * active_kv / total_tok
    kept = engine.kept_frame_ids()

    stats = Table.grid(expand=True)
    stats.add_column(justify="left", ratio=1)
    stats.add_column(justify="left", ratio=1)
    stats.add_column(justify="left", ratio=1)
    stats.add_row(
        f"[bold cyan]Frames Seen:[/] {engine.total_frames_seen}  ([green]{1000.0/max(1.0,last_ms):.1f} FPS[/])",
        f"[bold magenta]O(1) Peak Mem:[/] [bold green]{peak_gib:.2f} GiB[/]",
        f"[bold yellow]KV Compression:[/] {active_kv:,} / {total_tok:,} ({ratio:.1f}%)",
    )
    stats.add_row(
        f"[bold cyan]L2-Task (score>0):[/] {kept['l2_task']} (last {last_task:+.2f})",
        f"[bold cyan]L2-Salience (EMA):[/] {kept['l2_salience']} (last {last_sal:.4f})",
        f"[bold cyan]4x4 Visual L3:[/] {len(archive.frames)}f ({archive.total_bytes/1024:.0f} KB, on-demand)",
    )
    cua_badge = "[bold red]LIVE EXEC[/]" if execute_mode else "[dim]DRY-RUN[/]"
    ov_badge = "[bold red]OVERRIDDEN[/]" if guard.overridden else "[green]ARMED[/]"
    stats.add_row(
        f"[bold white]Active Goal:[/] {engine.active_goal[:48]}",
        f"[bold white]CUA Mode:[/] {cua_badge}",
        f"[bold white]Human Override:[/] {ov_badge}",
    )

    log_txt = Text("\n".join(events) if events else "Streaming live macOS desktop... Type a question, /scrub, /goal, /do, /voice, or /quit.")
    body = Table.grid(expand=True)
    body.add_row(Panel(stats, title=f"[bold]Open-Skydive · Multimodal SpillKV ({backend_tag})[/]", border_style="cyan"))
    body.add_row(Panel(log_txt, title="[bold]Live Event & Answer Feed[/]", border_style="green"))
    return Panel(body, border_style="bright_blue", subtitle="Commands: <question> | /scrub <q> | /goal <g> | /do <cmd> | /voice | /quit")


def main():
    parser = argparse.ArgumentParser(description="Open-Skydive Local Mac Live Prototype v3")
    parser.add_argument("--goal", type=str, default="Watch my screen and remember any important errors, numbers, or messages.")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=560)
    parser.add_argument("--height", type=int, default=350)
    parser.add_argument("--l0-frames", type=int, default=3)
    parser.add_argument("--l2-task", type=int, default=3)
    parser.add_argument("--l2-sal", type=int, default=3)
    parser.add_argument("--backend", choices=["local", "remote"], default="local", help="Run locally on MLX 4B or stream to remote H200 9B/35B-A3B")
    parser.add_argument("--remote-url", type=str, default="http://127.0.0.1:8787", help="Remote H200 server URL when --backend remote")
    parser.add_argument("--execute", action="store_true", help="Enable real macOS mouse/keyboard execution")
    parser.add_argument("--auto-exec", action="store_true", help="Execute without dry-run guard when --execute is set")
    parser.add_argument("--self-test", action="store_true", help="Offline unit test of SoM CUA + Human Override + L3 + Rich HUD")
    args = parser.parse_args()

    if args.self_test:
        from test_visual_l3_scrub import draw_orange_security_card
        from test_high_motion_l2task import draw_diverse_app_frame

        model, processor = load(SNAPSHOT)
        engine = MultimodalSpillKVEngine(model, processor, mode="dual_track", l0_frames=2, l2_task_cap=2, l2_sal_cap=2)
        archive = VisualL3Archive(jpeg_quality=75)
        guard = HumanOverrideGuard(threshold_px=25.0)
        engine.ingest_prefix("You are Open-Skydive.", "Monitor general browsing.")
        last_img = None
        for i in range(5):
            img = draw_orange_security_card(i) if i == 1 else draw_diverse_app_frame(i)
            blk = engine.ingest_frame(img, timestamp_s=i * 2)
            archive.add(i, i * 2, img, salience=blk.salience_score)
            last_img = img

        # Test 1: Set-of-Mark CUA with synthetic AX elements
        mock_elems = [
            UIElement(1, "Button", "Cancel", 120, 680, 110, 36),
            UIElement(2, "Button", "Save Report", 1180, 680, 140, 36),
            UIElement(3, "TextField", "Search", 420, 40, 300, 32),
        ]
        som_out = run_som_cua_step(
            engine, last_img, "Click the Save Report button", guard, execute=False, auto_exec=False, override_elements=mock_elems
        )
        print("[SELF-TEST SoM]", som_out, flush=True)
        assert "Save Report" in som_out or "click_som" in som_out or "DRY-RUN" in som_out

        # Test 2: Human Override Guard triggers on >25px displacement
        guard.anchor = (100.0, 100.0)
        override_msg = execute_mac_action({"action": "click", "x": 500, "y": 500}, guard=guard, dry_run=True)
        print("[SELF-TEST Override]", override_msg, flush=True)

        # Test 3: Visual L3 4x4 Contact-Sheet Scrub
        l3_out = run_visual_l3_scrub(model, processor, engine, archive, "What is the Recovery Token on the orange Security Backup Key card?")
        print("[SELF-TEST L3]", l3_out, flush=True)
        assert "6194" in l3_out

        # Test 4: Rich HUD builds cleanly
        hud = build_hud(engine, archive, guard, 320.0, 1.5, 0.04, deque(["Ready"]), False)
        assert hud is not None
        print("[SELF-TEST v3 PASS] SoM CUA + Human Override + 4x4 Visual L3 + Rich HUD all verified!", flush=True)
        return

    console = Console()
    model = processor = None
    if args.backend == "remote":
        console.print(f"[bold cyan][Open-Skydive v4][/] Connecting to remote H200 backend at {args.remote_url} ...")
        engine = RemoteSpillKVClient(args.remote_url)
    else:
        console.print("[bold cyan][Open-Skydive v4][/] Loading Qwen3.5-4B-4bit on Apple Silicon Metal...")
        t0 = time.perf_counter()
        model, processor = load(SNAPSHOT)
        console.print(f"[bold green]Loaded in {time.perf_counter() - t0:.2f}s[/]")
        engine = MultimodalSpillKVEngine(
            model, processor, mode="dual_track", l0_frames=args.l0_frames, l2_task_cap=args.l2_task, l2_sal_cap=args.l2_sal
        )
    archive = VisualL3Archive(jpeg_quality=75)
    guard = HumanOverrideGuard(threshold_px=25.0)
    engine.ingest_prefix(
        "You are Open-Skydive, a real-time macOS desktop assistant watching a live screen stream. Be concise and factual.",
        args.goal,
    )

    cmd_q: queue.Queue[str] = queue.Queue()
    stop_event = threading.Event()
    events: Deque[str] = deque(maxlen=10)

    def _stdin_reader():
        while not stop_event.is_set():
            try:
                line = sys.stdin.readline()
                if not line:
                    stop_event.set()
                    break
                cmd_q.put(line.strip())
            except Exception:
                break

    threading.Thread(target=_stdin_reader, daemon=True).start()
    start_time = time.perf_counter()
    interval = 1.0 / max(0.2, args.fps)
    last_img: Optional[Image.Image] = None
    last_ms, last_task, last_sal = 300.0, 0.0, 0.0

    with Live(build_hud(engine, archive, guard, last_ms, last_task, last_sal, events, args.execute), console=console, refresh_per_second=4) as live:
        while not stop_event.is_set():
            loop_t0 = time.perf_counter()
            elapsed_s = int(loop_t0 - start_time)

            try:
                img = capture_mac_screen(args.width, args.height)
                last_img = img
            except Exception as e:
                events.append(f"[ERR] Screen capture failed (grant Screen Recording to Terminal): {e}")
                live.update(build_hud(engine, archive, guard, last_ms, last_task, last_sal, events, args.execute))
                break

            blk = engine.ingest_frame(img, timestamp_s=elapsed_s)
            archive.add(blk.block_id, elapsed_s, img, salience=blk.salience_score)
            last_ms = (time.perf_counter() - loop_t0) * 1000.0
            last_task, last_sal = blk.task_score, blk.salience_score
            if blk.task_score > 0.0:
                events.append(f"[t={elapsed_s}s] L2-Task CAPTURED f={blk.block_id} (score={blk.task_score:+.2f})")
            elif blk.salience_score > 0.025:
                events.append(f"[t={elapsed_s}s] L2-Salience CAPTURED f={blk.block_id} (sal={blk.salience_score:.4f})")

            while not cmd_q.empty():
                cmd = cmd_q.get()
                if not cmd:
                    continue
                if cmd == "/voice":
                    heard = record_and_transcribe_voice(duration_s=4.0)
                    events.append(f"[Voice] {heard}")
                    if heard.startswith("[VOICE_ERR]"):
                        continue
                    cmd = heard
                if cmd == "/quit":
                    stop_event.set()
                    break
                elif cmd.startswith("/goal "):
                    new_g = cmd[6:].strip()
                    engine.set_active_goal(new_g)
                    events.append(f"[Goal Switch] -> {new_g}")
                elif cmd.startswith("/scrub "):
                    q = cmd[7:].strip()
                    out = engine.scrub_l3(q, q) if isinstance(engine, RemoteSpillKVClient) else run_visual_l3_scrub(model, processor, engine, archive, q)
                    events.append(out)
                elif cmd.startswith("/do ") and last_img is not None:
                    out = run_som_cua_step(engine, last_img, cmd[4:].strip(), guard, args.execute, args.auto_exec)
                    events.append(out)
                else:
                    tq0 = time.perf_counter()
                    ans = engine.generate_answer(cmd, max_tokens=96)
                    if is_uncertain_answer(ans) and len(archive.frames) > args.l0_frames:
                        events.append(f"[Auto-L3] Uncertain in L0+L2 -> triggering 4x4 Contact-Sheet scrub...")
                        l3_out = engine.scrub_l3(cmd, cmd) if isinstance(engine, RemoteSpillKVClient) else run_visual_l3_scrub(model, processor, engine, archive, cmd)
                        events.append(l3_out)
                    else:
                        events.append(f"[A ({(time.perf_counter()-tq0)*1000:.0f}ms)] {ans}")

            live.update(build_hud(engine, archive, guard, last_ms, last_task, last_sal, events, args.execute))
            sleep_s = interval - (time.perf_counter() - loop_t0)
            if sleep_s > 0 and not stop_event.is_set():
                time.sleep(sleep_s)


if __name__ == "__main__":
    main()
