#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

export ROOT="/workspace/open-skydive"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$ROOT/results"

# Install offline FLA wheels if present
if [ -d "/workspace/wheels_fla" ]; then
  pip install --no-index --find-links=/workspace/wheels_fla flash-linear-attention fla-core einops accelerate --no-deps -q || true
fi

# Mandatory pre-flight CPU smoke tests inside container
python3 -m py_compile "$ROOT/h200/mm_spillkv_torch.py" "$ROOT/h200/bench_h200_suite.py"
python3 "$ROOT/h200/mm_spillkv_torch.py" --self-test
python3 "$ROOT/h200/bench_h200_suite.py" --self-test

# Launch 1x H200 Qwen3.5-9B Multimodal SpillKV benchmark suite
CUDA_VISIBLE_DEVICES=0 python3 -u "$ROOT/h200/bench_h200_suite.py" \
  --model /workspace/models/Qwen3.5-9B \
  --out "$ROOT/results/h200_9b_bench.json" \
  --n-frames 60 \
  --scale-max-frames 480

echo "[OPEN-SKYDIVE H200 BENCH COMPLETE]"
