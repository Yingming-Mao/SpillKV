"""macOS CUA Action Executor with Accessibility Tree Set-of-Mark (SoM), Human Override, & Voice Input.

Features:
  1. Accessibility Tree Set-of-Mark (SoM):
     Reads clickable/editable UI elements (AXButton, AXTextField, AXLink, AXTab, AXMenuItem, AXCheckBox, etc.)
     from the frontmost macOS app via ApplicationServices AXUIElement API, draws crisp numbered badges
     [1], [2], ... onto the screenshot, and maps `{"action": "click_som", "id": k}` to exact center coords
     (so 4B VLM never blindly guesses pixels!).
  2. Human Override (Skydive-style Mouse Reclaim):
     Monitors cursor position via Quartz CGEventGetLocation before & during action execution. If the human
     moves the mouse by >25 px, CUA execution immediately aborts and yields control back to the user!
  3. Voice Input:
     Records mic audio via sounddevice and transcribes locally via mlx-audio Whisper (if cached).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


@dataclass
class UIElement:
    elem_id: int
    role: str
    title: str
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5


INTERACTIVE_ROLES = {
    "AXButton",
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXCheckBox",
    "AXRadioButton",
    "AXPopUpButton",
    "AXComboBox",
    "AXTab",
    "AXLink",
    "AXMenuItem",
    "AXMenuButton",
    "AXDisclosureTriangle",
}


def get_screen_size() -> Tuple[int, int]:
    try:
        import Quartz  # type: ignore

        main_id = Quartz.CGMainDisplayID()
        return int(Quartz.CGDisplayPixelsWide(main_id)), int(Quartz.CGDisplayPixelsHigh(main_id))
    except Exception:
        return 1440, 900


def get_cursor_pos() -> Optional[Tuple[float, float]]:
    """Return current global mouse cursor (x, y) via Quartz."""
    try:
        import Quartz  # type: ignore

        ev = Quartz.CGEventCreate(None)
        loc = Quartz.CGEventGetLocation(ev)
        return float(loc.x), float(loc.y)
    except Exception:
        return None


class HumanOverrideGuard:
    """Detects human mouse movement (> threshold_px) to instantly yield CUA control."""

    def __init__(self, threshold_px: float = 25.0):
        self.threshold_px = threshold_px
        self.anchor: Optional[Tuple[float, float]] = None
        self.overridden: bool = False

    def arm(self):
        self.anchor = get_cursor_pos()
        self.overridden = False

    def check(self) -> bool:
        """Returns True if human moved the mouse beyond threshold_px since arm()."""
        if self.anchor is None:
            return False
        cur = get_cursor_pos()
        if cur is None:
            return False
        dist = math.hypot(cur[0] - self.anchor[0], cur[1] - self.anchor[1])
        if dist > self.threshold_px:
            self.overridden = True
            return True
        return False


def _ax_attr(elem, attr: str):
    try:
        import ApplicationServices as AS  # type: ignore

        err, val = AS.AXUIElementCopyAttributeValue(elem, attr, None)
        if err == 0:
            return val
    except Exception:
        pass
    return None


def _ax_point_size(elem) -> Optional[Tuple[float, float, float, float]]:
    try:
        import ApplicationServices as AS  # type: ignore

        pos_val = _ax_attr(elem, "AXPosition")
        size_val = _ax_attr(elem, "AXSize")
        if pos_val is None or size_val is None:
            return None
        ok_p, pt = AS.AXValueGetValue(pos_val, AS.kAXValueCGPointType, None)
        ok_s, sz = AS.AXValueGetValue(size_val, AS.kAXValueCGSizeType, None)
        if ok_p and ok_s and sz.width >= 8 and sz.height >= 8:
            return float(pt.x), float(pt.y), float(sz.width), float(sz.height)
    except Exception:
        pass
    return None


def get_frontmost_ax_elements(max_elements: int = 32, max_depth: int = 6) -> List[UIElement]:
    """Traverse frontmost macOS app's Accessibility Tree and return numbered interactive UIElements."""
    sw, sh = get_screen_size()
    found: List[UIElement] = []
    try:
        import ApplicationServices as AS  # type: ignore
        from AppKit import NSWorkspace  # type: ignore

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is None:
            return []
        pid = int(app.processIdentifier())
        root = AS.AXUIElementCreateApplication(pid)
        win = _ax_attr(root, "AXFocusedWindow") or _ax_attr(root, "AXMainWindow")
        if win is None:
            return []

        stack = [(win, 0)]
        visited = 0
        while stack and len(found) < max_elements and visited < 500:
            node, depth = stack.pop()
            visited += 1
            role = str(_ax_attr(node, "AXRole") or "")
            if role in INTERACTIVE_ROLES:
                rect = _ax_point_size(node)
                if rect is not None:
                    x, y, w, h = rect
                    if 0 <= x < sw and 0 <= y < sh and w < sw * 0.95 and h < sh * 0.95:
                        title = (
                            str(_ax_attr(node, "AXTitle") or "")
                            or str(_ax_attr(node, "AXDescription") or "")
                            or str(_ax_attr(node, "AXValue") or "")
                        ).strip()[:36]
                        found.append(UIElement(len(found) + 1, role.replace("AX", ""), title, x, y, w, h))
            if depth < max_depth:
                children = _ax_attr(node, "AXChildren")
                if children:
                    for ch in reversed(list(children)[:40]):
                        stack.append((ch, depth + 1))
    except Exception:
        return []
    return found


def render_som_overlay(image: Image.Image, elements: List[UIElement]) -> Tuple[Image.Image, str]:
    """Draw numbered Set-of-Mark badges [1]..[N] onto the resized screenshot and return (overlay_img, text_table)."""
    if not elements:
        return image, "(No AX elements available — grant Accessibility permission to Terminal)"
    sw, sh = get_screen_size()
    iw, ih = image.size
    sx, sy = iw / float(sw), ih / float(sh)
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    except Exception:
        font = ImageFont.load_default()

    lines = []
    for el in elements:
        x0, y0 = int(el.x * sx), int(el.y * sy)
        x1, y1 = int((el.x + el.w) * sx), int((el.y + el.h) * sy)
        draw.rectangle([x0, y0, max(x0 + 4, x1), max(y0 + 4, y1)], outline=(235, 50, 50), width=2)
        badge = str(el.elem_id)
        bw = 10 + 7 * len(badge)
        draw.rectangle([x0, max(0, y0 - 14), x0 + bw, max(14, y0)], fill=(255, 220, 0))
        draw.text((x0 + 3, max(0, y0 - 13)), badge, fill=(0, 0, 0), font=font)
        label = f" '{el.title}'" if el.title else ""
        lines.append(f"[{el.elem_id}] {el.role}{label}")
    return overlay, "\n".join(lines)


def parse_action_json(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and "action" in obj:
            return obj
    except Exception:
        pass
    return None


def execute_mac_action(
    action_obj: Dict[str, Any],
    elements: Optional[List[UIElement]] = None,
    guard: Optional[HumanOverrideGuard] = None,
    dry_run: bool = True,
) -> str:
    """Execute a structured desktop action on macOS with Set-of-Mark ID resolution & Human Override check."""
    if guard is not None and guard.check():
        return "[HUMAN OVERRIDE] Mouse moved by user — CUA action aborted immediately!"

    act = str(action_obj.get("action", "")).lower()
    sw, sh = get_screen_size()

    # Resolve click_som -> exact pixel center of Accessibility Tree element
    resolved_px: Optional[Tuple[float, float]] = None
    if act in ("click_som", "double_click_som"):
        target_id = int(action_obj.get("id", -1))
        match = next((e for e in (elements or []) if e.elem_id == target_id), None)
        if match is None:
            return f"[ERROR] SoM element id={target_id} not found in current AX tree."
        resolved_px = (match.cx, match.cy)
        act_base = "double_click" if "double" in act else "click"
        if dry_run:
            return f"[DRY-RUN SoM] Would {act_base} [{match.elem_id}] {match.role} '{match.title}' at ({match.cx:.0f}, {match.cy:.0f})"
        act = act_base

    if dry_run:
        return f"[DRY-RUN] Would execute: {json.dumps(action_obj, ensure_ascii=False)} (screen={sw}x{sh})"

    if act in ("click", "double_click"):
        if resolved_px is not None:
            px, py = resolved_px
        else:
            nx = float(action_obj.get("x", 500))
            ny = float(action_obj.get("y", 500))
            px = max(0.0, min(float(sw - 1), nx / 1000.0 * sw))
            py = max(0.0, min(float(sh - 1), ny / 1000.0 * sh))
        try:
            import Quartz  # type: ignore

            # Final pre-click Human Override check
            if guard is not None and guard.check():
                return "[HUMAN OVERRIDE] Mouse moved by user — click cancelled!"
            pt = (px, py)
            clicks = 2 if act == "double_click" else 1
            for c in range(1, clicks + 1):
                down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft)
                up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft)
                Quartz.CGEventSetIntegerValueField(down, Quartz.kCGMouseEventClickState, c)
                Quartz.CGEventSetIntegerValueField(up, Quartz.kCGMouseEventClickState, c)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            # Re-arm guard at new cursor location so agent's own click doesn't self-trigger override
            if guard is not None:
                guard.anchor = (px, py)
            return f"[EXECUTED] {act} at ({px:.0f}, {py:.0f})"
        except Exception as e:
            return f"[ERROR] Quartz click failed: {e}"

    if act == "type":
        txt = str(action_obj.get("text", ""))
        escaped = txt.replace("\\", "\\\\").replace('"', '\\"')
        subprocess.run(["osascript", "-e", f'tell application "System Events" to keystroke "{escaped}"'], check=False)
        return f"[EXECUTED] type {txt!r}"

    if act == "hotkey":
        keys = action_obj.get("keys", [])
        if isinstance(keys, str):
            keys = [k.strip() for k in keys.split("+")]
        mods, key_char = [], ""
        for k in keys:
            kl = k.lower()
            if kl in ("cmd", "command"):
                mods.append("command down")
            elif kl in ("ctrl", "control"):
                mods.append("control down")
            elif kl in ("alt", "opt", "option"):
                mods.append("option down")
            elif kl == "shift":
                mods.append("shift down")
            else:
                key_char = kl
        if key_char:
            mod_str = f" using {{{', '.join(mods)}}}" if mods else ""
            subprocess.run(["osascript", "-e", f'tell application "System Events" to keystroke "{key_char}"{mod_str}'], check=False)
            return f"[EXECUTED] hotkey {keys}"
        return f"[SKIPPED] invalid hotkey {keys}"

    if act == "scroll":
        dy = int(action_obj.get("dy", -5))
        try:
            import Quartz  # type: ignore

            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, dy)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            return f"[EXECUTED] scroll dy={dy}"
        except Exception as e:
            return f"[ERROR] scroll failed: {e}"

    return f"[NOOP] {act}"


def record_and_transcribe_voice(duration_s: float = 4.0, sr: int = 16000) -> str:
    """Record a short voice command from Mac mic and transcribe locally via mlx-audio Whisper."""
    try:
        import numpy as np
        import sounddevice as sd  # type: ignore
    except Exception as e:
        return f"[VOICE_ERR] sounddevice unavailable: {e}"

    print(f"[Voice] Recording {duration_s:.1f}s — speak now...", flush=True)
    audio = sd.rec(int(duration_s * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio = np.squeeze(audio)

    try:
        import tempfile
        import wave
        from mlx_audio.stt.generate import generate_transcription  # type: ignore

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
            pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(f.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
            res = generate_transcription(model="mlx-community/whisper-tiny-asr-fp16", audio_path=f.name)
            return (res.text if hasattr(res, "text") else str(res)).strip()
    except Exception as e:
        return f"[VOICE_ERR] mlx-audio Whisper not cached ({e}). Type command or pre-download mlx-community/whisper-tiny-asr-fp16."
