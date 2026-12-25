"""Visual L3 Archive & Contact-Sheet Scrubbing (Coarse-to-Fine Pure-Visual Retrieval).

Solves the "no rg grep for video" problem without OCR, without external CLIP retrievers,
and without O(T) GPU KV offloading:
  - Stores compressed JPEG frames + optional OS metadata (timestamp, app/window title) in host RAM
    (~10-15 KB/frame -> ~35 MB/hour, 0 GPU VRAM).
  - Step 1 (peek_timeline): Packs up to 16 candidate frames into a single 4x4 numbered
    Contact Sheet image (~1 frame of visual tokens) so the VLM uses its own eyes to locate
    the target cell in ~300 ms.
  - Step 2 (load_frame): Fetches the full-res original frame for the chosen cell and appends
    it directly into MultimodalSpillKVEngine's L0 with zero prefix recomputation.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


@dataclass
class ArchivedFrame:
    frame_id: int
    timestamp_s: int
    jpeg_bytes: bytes
    app_title: str = ""
    salience: float = 0.0

    def to_image(self) -> Image.Image:
        return Image.open(io.BytesIO(self.jpeg_bytes)).convert("RGB")


class VisualL3Archive:
    """Host-RAM compressed frame archive supporting metadata filtering & 4x4 Contact-Sheet scrubbing."""

    def __init__(self, jpeg_quality: int = 75):
        self.jpeg_quality = jpeg_quality
        self.frames: List[ArchivedFrame] = []

    def add(self, frame_id: int, timestamp_s: int, image: Image.Image, app_title: str = "", salience: float = 0.0):
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=self.jpeg_quality)
        self.frames.append(
            ArchivedFrame(
                frame_id=frame_id,
                timestamp_s=timestamp_s,
                jpeg_bytes=buf.getvalue(),
                app_title=app_title,
                salience=salience,
            )
        )

    @property
    def total_bytes(self) -> int:
        return sum(len(f.jpeg_bytes) for f in self.frames)

    def sample_candidates(self, max_cells: int = 16, t_start: Optional[int] = None, t_end: Optional[int] = None) -> List[ArchivedFrame]:
        """Select up to 16 evenly spaced (or filtered) frames in [t_start, t_end]."""
        pool = [
            f for f in self.frames
            if (t_start is None or f.timestamp_s >= t_start)
            and (t_end is None or f.timestamp_s <= t_end)
        ]
        if len(pool) <= max_cells:
            return pool
        # Uniform stride covering the full range
        idxs = [int(round(i * (len(pool) - 1) / (max_cells - 1))) for i in range(max_cells)]
        seen = set()
        out = []
        for idx in idxs:
            if idx not in seen:
                seen.add(idx)
                out.append(pool[idx])
        return out

    @staticmethod
    def build_contact_sheet(
        candidates: List[ArchivedFrame],
        cols: int = 4,
        rows: int = 4,
        cell_w: int = 200,
        cell_h: int = 126,
    ) -> Image.Image:
        """Render up to cols*rows frames into a single numbered grid image."""
        pad = 4
        W = cols * (cell_w + pad) + pad
        H = rows * (cell_h + pad) + pad
        sheet = Image.new("RGB", (W, H), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)
        badge_font = _font(18)

        for idx, af in enumerate(candidates[: cols * rows]):
            r, c = divmod(idx, cols)
            x0 = pad + c * (cell_w + pad)
            y0 = pad + r * (cell_h + pad)
            thumb = af.to_image().resize((cell_w, cell_h), Image.Resampling.BILINEAR)
            sheet.paste(thumb, (x0, y0))
            # High-contrast cell number badge in top-left corner
            draw.rectangle([x0, y0, x0 + 34, y0 + 24], fill=(255, 220, 0))
            draw.text((x0 + 6, y0 + 2), f"{idx}", fill=(0, 0, 0), font=badge_font)
        return sheet


def parse_cell_index(text: str, max_idx: int) -> Optional[int]:
    """Extract the first valid integer cell index from model output."""
    for m in re.finditer(r"\b(\d{1,2})\b", text):
        val = int(m.group(1))
        if 0 <= val < max_idx:
            return val
    return None
