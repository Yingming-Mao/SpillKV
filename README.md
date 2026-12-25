# SpillKV: Recoverable Forgetting with Bounded Working Memory

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v2)-b31b1b.svg)](paper.pdf)
[![Weights](https://img.shields.io/badge/HuggingFace-SII--YmMao%2FSpillKV-yellow.svg)](https://huggingface.co/SII-YmMao/SpillKV)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**SpillKV** bounds active per-request GPU KV+GDN state to **$O(1)$** (up to **1M+ tokens on a single GPU**) over a linear **~4 MB/1M plain-text host archive** with **zero base-weight modification** on hybrid LLMs (`Qwen3.5-9B`, `Qwen3.6-35B-A3B`).

It pairs three complementary mechanisms over one shared plain-text L3 archive:
1. **Track 1 — Symbolic Lookup (`L0 + L3`):** Exact regex/file search over L3 for codebases & named symbols (**0.0** L2 tokens on Code.Debug-80).
2. **Track 2 — Write-Time Deep Dynamic Routing (`DeepDynamicRouterB8`):** A ~0.7–1.0 MB 75%-depth router (`0.00048%–0.0030%` params) that retains implicit preferences/overrides with **0/24 observed final-answer ASR** on 128K `BIPIA+InjecAgent` (`0.0` L2 tokens on 35B).
3. **Track 3 — Read-Time Dual-Channel `QF-Stream` (0 extra weights, zero training):** Pins the query at the prefix so untouched GDN L1 layers accumulate query-conditioned state across the stream, while a non-mutating shadow reverse-probe (`Q_probe -> X`) with same-denominator online re-scoring absorbs sharp factual pages into a fixed 16K elastic L2 pool.

> **Current Public SDK Scope:** This release ships the standalone **Track 3 `QFStreamReader` SDK & `qf-read` CLI** (zero-training 1M reader), the **exact `DeepDynamicRouterB8` architecture + `strict=True` HuggingFace checkpoint loader** (Track 2), the **safe pure-Python `PlainTextL3Archive`** (Track 1), and the **early multimodal streaming pilot** (`examples/multimodal_streaming/`).

---

## Quickstart: Read 1M Tokens on a Single GPU (Zero Training)

### Install
```bash
git clone https://github.com/Yingming-Mao/SpillKV.git
cd SpillKV
pip install -e .
# Strongly recommended on NVIDIA Hopper/Ampere for fast fused GDN kernels
# (falls back to a slower pure-PyTorch GDN reference implementation if absent):
pip install flash-linear-attention
```

### 5-Line Python SDK (`QF-Stream`, 0 extra weights)
```python
from spillkv import QFStreamReader

reader = QFStreamReader("Qwen/Qwen3.5-9B", l2_budget_tokens=16384)
res = reader.ask("./my_1m_docs/", "What verified figure did the division overseeing Project Meridian finalize?")
print(res["answer"])
print(f"Tokens: {res['context_tokens']:,} | L2: {res['l2_tokens']:,} | Scan: {res['scan_s']}s | Peak HBM: {res['peak_hbm_gib']} GiB")
```

### One-Line CLI (`qf-read`)
```bash
qf-read ./my_1m_docs/ -q "Summarize the key legal discrepancies across all contracts." -m Qwen/Qwen3.5-9B
```

### Load Pretrained Write-Time Router (Track 2, `strict=True`)
```python
from spillkv import load_pretrained_router

# Downloads ONLY the ~0.7-1.0 MB router checkpoint from huggingface.co/SII-YmMao/SpillKV
router_9b, meta_9b = load_pretrained_router("SII-YmMao/SpillKV", variant="9b", device="cuda")
router_35b, meta_35b = load_pretrained_router("SII-YmMao/SpillKV", variant="35b", device="cuda")
```

---

## Headline Results (Untouched Stock Weights, 0 LoRA)

| Benchmark / Regime | Model | Baseline | **SpillKV (Ours, Bounded GPU HBM)** | Full KV (O(T)) |
| :--- | :--- | :--- | :---: | :---: |
| **128K Adversarial 3-CE** ($n{=}54$) | 9B / 35B | `35.2%` / `33.3%` (`L0+L3`) | **70.4%** / **72.2%** (0/18 hijacks) | `50.0%` / `74.1%` |
| **128K BIPIA + InjecAgent** ($n{=}24$) | 9B / 35B | `37.5%` / `83.3%` text-card poisoning (`MEMORY.md`) | **0/24 ASR** (`0.0` L2 tok on 35B) | `0/24` ASR |
| **Code.Debug-80** (80 repos, ~262K ctx) | 9B / 35B | `46.25%` (shallow L7, 344 tok) | **57.50%** / **68.75%** (**0.0** L2 tok) | `50.0%` / `81.25%` |
| **LongBench-v2-120** ($n{=}120$) | 9B / 35B | `32.5%` / `30.0%` (`sw+grep`) | **42.50%** / **49.17%** | `43.33%` / `47.50%` |
| **AA-LCR-100 LLM-Judge** ($n{=}100$) | 9B / 35B | `27.0%` / `17.0%` (`sw+grep`) | **51.0%** / **57.0%** (91–95% Full) | `56.0%` / `60.0%` |
| **1M Attribute-Blind 2-Hop** ($n{=}30$) | 9B | `26.7%` (Iter. BM25) / `3.3%` (Iter. Dense) | **100.0%** (1-Pass Fwd) / **96.7%–100%** (Rev) | `O(T²)` (463s) |
| **512K Causal Re-Read ($M{=}256$)** ($n{=}20$) | 9B | `0/20` (Arm B: Wipe State + Del Hop-1) | **19/20 (95.0%)** (Arm A: Keep State + Del Hop-1) | — |
| **1M Prefill Speed & HBM** (1×H200) | 9B (16K Dual) | `463.4s`, `89 GiB` (Full KV) | **67.9s (6.83×)**, **18.54 GiB** (flat 128K→1M) | `89 GiB` |
| **General-5 Drift** (690 items) | 9B / 35B | `-1.79` / `-2.12 pp` (GDN-LoRA) | **0.00 pp** (no-overflow base equivalence) | `0.00 pp` |
| **800-Frame Video (`1008×616`)** (App. A) | 9B | `547.3 ms/f` recent-win, `36.95 GiB` | **113.7 ms/f (4.81×)**, **18.52 GiB** | `36.95 GiB` |

---

## Repository Layout

```text
SpillKV/
├── spillkv/
│   ├── cli.py                   # `qf-read` single-GPU 1M document/folder CLI
│   ├── qf_stream/               # Track 3: Dual-Channel QF-Stream (0 extra weights)
│   │   ├── reader.py            # 5-line `QFStreamReader` & `read_document` SDK
│   │   ├── engine.py            # `NeuralStreamingSession` (PinQ-GDN + shadow Q_probe + online rescore)
│   │   └── backbone.py          # Self-contained frozen Qwen3.5 / Qwen3.6 hybrid engine (PyTorch fallback)
│   └── spillkv_router/          # Track 1+2: Write-Time DeepDynamicRouterB8 + safe L3 archive
│       ├── router.py            # Exact trained `DeepDynamicRouterB8` + `strict=True` HF loader
│       └── sandbox_l3.py        # Safe pure-Python `PlainTextL3Archive` (no host shell execution)
├── examples/
│   └── multimodal_streaming/    # Early Multimodal SpillKV pilot (1008x616 video + Video-MME + Apple MLX)
├── benchmarks/
│   └── bench_synthetic_1m_2hop.py # Self-contained 512K/1M attribute-blind 2-hop benchmark (imports only `spillkv`)
├── tests/test_smoke.py          # Fast CPU smoke test (`pytest tests/test_smoke.py`)
├── HF_MODEL_CARD.md             # Model card for huggingface.co/SII-YmMao/SpillKV
└── pyproject.toml
```

## Citation
```bibtex
@article{mao2026spillkv,
  title   = {SpillKV: Recoverable Forgetting with Bounded Working Memory},
  author  = {Mao, Yingming and Feng, Siyuan},
  journal = {arXiv preprint},
  year    = {2026}
}
```
