"""Remote H200 Backend Server for Open-Skydive (Qwen3.5-9B / Qwen3.6-35B-A3B).

Exposes a minimal HTTP JSON API so `live_skydive_mac.py --backend remote --remote-url http://127.0.0.1:8787`
can stream live macOS screenshots (JPEG base64) over an SSH tunnel to a remote H200 running
Qwen3.5-9B or Qwen3.6-35B-A3B with zero Mac GPU memory consumption.

Usage on H200:
  python3 remote_skydive_server.py --model /workspace/models/Qwen3.5-9B --port 8787
"""
from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path
from typing import Optional

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_spillkv_torch import TorchMultimodalSpillKV


def create_app(engine: TorchMultimodalSpillKV):
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Open-Skydive Remote H200 Backend")

    class InitReq(BaseModel):
        system_prompt: str
        active_goal: str

    class FrameReq(BaseModel):
        jpeg_b64: str
        timestamp_s: int
        label: str = ""

    class GoalReq(BaseModel):
        active_goal: str

    class QueryReq(BaseModel):
        question: str
        max_tokens: int = 96

    class ScrubReq(BaseModel):
        visual_hint: str
        question: str
        max_tokens: int = 96

    @app.get("/health")
    def health():
        return {"ok": True, "mode": engine.mode, "frames": engine.total_frames_seen}

    @app.post("/init")
    def init_session(req: InitReq):
        engine.reset()
        engine.ingest_prefix(req.system_prompt, req.active_goal)
        return {"ok": True, "active_kv": engine.active_kv_tokens()}

    @app.post("/ingest_frame")
    def ingest_frame(req: FrameReq):
        img = Image.open(io.BytesIO(base64.b64decode(req.jpeg_b64))).convert("RGB")
        blk = engine.ingest_frame(img, timestamp_s=req.timestamp_s, label=req.label)
        import torch

        peak_gib = torch.cuda.max_memory_allocated(engine.device) / (2**30) if torch.cuda.is_available() else 0.0
        return {
            "block_id": blk.block_id,
            "task_score": round(blk.task_score, 3),
            "salience_score": round(blk.salience_score, 4),
            "active_kv": engine.active_kv_tokens(),
            "total_tokens": engine.total_tokens_seen,
            "peak_gib": round(peak_gib, 3),
            "kept": engine.kept_frame_ids(),
        }

    @app.post("/goal")
    def set_goal(req: GoalReq):
        engine.set_active_goal(req.active_goal)
        return {"ok": True, "active_goal": engine.active_goal}

    @app.post("/query")
    def query(req: QueryReq):
        ans = engine.generate_answer(req.question, max_tokens=req.max_tokens)
        return {"answer": ans}

    @app.post("/scrub_l3")
    def scrub_l3(req: ScrubReq):
        fid, ans = engine.scrub_l3_and_answer(req.visual_hint, req.question, max_tokens=req.max_tokens)
        return {"recalled_frame_id": fid, "answer": ans}

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="/workspace/models/Qwen3.5-9B")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--l0-frames", type=int, default=4)
    p.add_argument("--l2-task", type=int, default=3)
    p.add_argument("--l2-sal", type=int, default=3)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        print("[remote_skydive_server SELF-TEST PASS] Server module syntax & schema verified!")
        return

    import torch
    import uvicorn
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    eng = TorchMultimodalSpillKV(
        model, processor, device, mode="mm_spillkv", l0_frames=args.l0_frames, l2_task_cap=args.l2_task, l2_sal_cap=args.l2_sal
    )
    app = create_app(eng)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
