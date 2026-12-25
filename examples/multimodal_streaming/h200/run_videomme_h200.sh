#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

export ROOT="/workspace/open-skydive"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$ROOT/results"

if [ -d "/workspace/wheels_fla" ]; then
  pip install --no-index --find-links=/workspace/wheels_fla flash-linear-attention fla-core einops accelerate --no-deps -q || true
fi

python3 -m py_compile "$ROOT/h200/mm_spillkv_torch.py" "$ROOT/h200/bench_videomme_h200.py" "$ROOT/h200/remote_skydive_server.py"
python3 "$ROOT/h200/mm_spillkv_torch.py" --self-test
python3 "$ROOT/h200/bench_videomme_h200.py" --self-test
python3 "$ROOT/h200/remote_skydive_server.py" --self-test

CUDA_VISIBLE_DEVICES=0 python3 -u "$ROOT/h200/bench_videomme_h200.py" \
  --model /workspace/models/Qwen3.5-9B \
  --data-dir "$ROOT/data/videomme" \
  --video-subdir videos_ml \
  --out "$ROOT/results/h200_videomme_medlong_9b.json" \
  --max-items 30 \
  --n-frames 64
