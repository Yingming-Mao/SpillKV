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

This repository hosts lightweight write-time page routers (`DeepDynamicRouterB8`, **0.64–1.02 MB**) for **[SpillKV](https://github.com/Yingming-Mao/SpillKV)** on `Qwen/Qwen3.5-9B` and `Qwen/Qwen3.6-35B-A3B`.

- If you only use **Read-Time Mode B** (`QFStreamReader` / `qf-read`) or the multimodal streaming example, you do **not** need these weights — both run directly on the frozen base models with zero extra weights.
- Download a router checkpoint if you want **Write-Time Mode A** (selecting high-recovery-cost constraints and updates into a tiny L2 KV cache as text arrives, before future queries are known).

## Recommended Checkpoints (Real-Data General Routers, Dec 2026)

Distilled without page labels via counterfactual KL over **70% real multi-turn UltraChat dialogues + 30% override/injection stress** (zero LongMemEval training data):

| File (Default Variant) | Backbone | Tap Layer | Router Params | % of Backbone | Size | SHA256 (prefix) | LongMemEval-120 (0-shot, +BM25) | Mean L2 KV |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `qwen35_9b_x23/router_real.pt` (`variant="9b"`) | `Qwen/Qwen3.5-9B` | Layer 23 (75%) | 265,635 | `0.0030%` | 1.02 MB | `f95f71dc1423` | **51.7%** (`+8.4 pp` vs BM25 `43.3%`; `knowledge-update` **65.0%**) | `152.3` tok (0.13%) |
| `qwen36_35b_x29/router_real.pt` (`variant="35b"`) | `Qwen/Qwen3.6-35B-A3B` | Layer 29 (75%) | 167,331 | `0.00048%` | 0.64 MB | `1c0550cf2132` | **50.8%** (`+12.5 pp` vs BM25 `38.3%`; `knowledge-update` **60.0%**) | `76.5` tok (0.06%) |

## Archive Checkpoints (v2 Synthetic-Stress Routers)

Retained for exact reproduction of arXiv v2 128K Adversarial 3-CE and BIPIA+InjecAgent tables:

| File | Backbone | Tap Layer | Size | SHA256 (prefix) | 128K 3-CE Acc | BIPIA+InjecAgent |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen35_9b_x23/step2_deep_dyn_router.pt` (`variant="9b_v2"`) | `Qwen/Qwen3.5-9B` | Layer 23 | 1.02 MB | `da7c63bd0b02` | **70.4%** (0/18 hijacks) | **0/24** ASR |
| `qwen36_35b_x29/step2_deep_dyn_router.pt` (`variant="35b_v2"`) | `Qwen/Qwen3.6-35B-A3B` | Layer 29 | 0.64 MB | `6904865681ce` | **72.2%** (0/18 hijacks) | **0/24** ASR (`0.0` L2 tok) |

All checkpoints are verified bit-exact under `strict=True` loading against `DeepDynamicRouterB8`.

## Usage

```python
from spillkv import load_pretrained_router

# Downloads ONLY the ~0.7-1.0 MB real-data general router checkpoint from this repo
router, meta = load_pretrained_router("SII-YmMao/SpillKV", variant="9b", device="cuda")
# Or for Qwen3.6-35B-A3B:
router_35b, meta_35b = load_pretrained_router("SII-YmMao/SpillKV", variant="35b", device="cuda")
```

For full documentation, the 5-line `QFStreamReader` SDK, `qf-read` CLI, and reproducible benchmark scripts, see **[github.com/Yingming-Mao/SpillKV](https://github.com/Yingming-Mao/SpillKV)**.
