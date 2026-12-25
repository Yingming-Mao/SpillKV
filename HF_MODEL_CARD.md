---
license: apache-2.0
library_name: pytorch
tags:
  - long-context
  - kv-cache
  - sparse-memory
  - qwen3.5
  - qwen3.6
  - agent-memory
base_model:
  - Qwen/Qwen3.5-9B
  - Qwen/Qwen3.6-35B-A3B
---

# SpillKV Write-Time Router Weights (`SII-YmMao/SpillKV`)

This repository contains two page routers for **[SpillKV](https://github.com/Yingming-Mao/SpillKV)**, one for `Qwen/Qwen3.5-9B` and one for `Qwen/Qwen3.6-35B-A3B`. Download the router for your model if you want to select passages as text arrives. If you only use `QFStreamReader` (or the multimodal streaming example), you can skip this download — both run directly on the base models without extra weights.

## Files Hosted Here

| File | Backbone | Tap Layer | Router Params | % of Backbone | Size | SHA256 (prefix) | 128K 3-CE Acc | BIPIA+InjecAgent |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `qwen35_9b_x23/step2_deep_dyn_router.pt` | `Qwen/Qwen3.5-9B` | Layer 23 (75%) | 265,635 | `0.0030%` | 1.02 MB | `da7c63bd0b02` | **70.4%** (0/18 hijacks) | **0/24** ASR |
| `qwen36_35b_x29/step2_deep_dyn_router.pt` | `Qwen/Qwen3.6-35B-A3B` | Layer 29 (75%) | 167,331 | `0.00048%` | 0.64 MB | `6904865681ce` | **72.2%** (0/18 hijacks) | **0/24** ASR (`0.0` L2 tok) |

Both checkpoints are verified bit-exact (`max_diff = 0.00e+00`) under `strict=True` loading against the original training implementation.

## Usage

```python
from spillkv import load_pretrained_router

# Automatically downloads the ~1 MB router checkpoint from this repo
router, meta = load_pretrained_router("SII-YmMao/SpillKV", variant="9b", device="cuda")
# Or for Qwen3.6-35B-A3B:
router_35b, meta_35b = load_pretrained_router("SII-YmMao/SpillKV", variant="35b", device="cuda")
```

For full documentation, the 5-line `QFStreamReader` SDK, `qf-read` CLI, and the self-contained 512K/1M 2-hop benchmark script, see **[github.com/Yingming-Mao/SpillKV](https://github.com/Yingming-Mao/SpillKV)**.
