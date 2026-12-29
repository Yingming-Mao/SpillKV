# SpillKV: Recoverable Forgetting with Bounded Working Memory

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v2)-b31b1b.svg)](paper.pdf)
[![Weights](https://img.shields.io/badge/HuggingFace-SII--YmMao%2FSpillKV-yellow.svg)](https://huggingface.co/SII-YmMao/SpillKV)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Update (Dec 2026):** Post-v2 public benchmark updates (**LongBench v2** 3-way matched comparison & **LongMemEval-120** zero-shot 9B/35B) and **real-data general write-time router weights** (`router_real.pt`, distilled from real multi-turn UltraChat dialogues) have been added; these results will be merged into arXiv v3.

SpillKV lets a hybrid language model forget most of its context while keeping GPU memory $O(1)$ bounded, because the plain-text archive stays intact on the host and can always be searched or reread.

- **When the question is known (Read-Time Mode B, 0 training):** `QFStreamReader` (`qf-read`) scans unbounded plain-text archives in chunks using frozen **GDN** recurrent layers (tracking what to look for) + **GQA** online-rescored evidence pages (retaining verbatim evidence within a fixed 16K KV budget).
- **When the question is unknown (Write-Time Mode A, ~1 MB router):** `DeepDynamicRouterB8` taps 75%-depth residual states to retain high-recovery-cost constraints/updates in a tiny L2 KV cache (**0.06%–0.13%** of 120K context) while letting easily locatable text spill to the host archive.

---

## Headline Public Benchmark Results (Frozen Backbones, 0 LoRA)

### 1. Read-Time Mode B (`QF-Stream`, 0 Training) on **LongBench v2** ($n{=}120$, Qwen3.6-35B-A3B, 100% Matched)

| Domain | $n$ | `SW-16K` (Same HBM) | **`SpillKV Mode B (O(1) 16K)`** | `Full KV` ($O(T)$) | Mode B vs `SW-16K` |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Long Structured Data | 9 | `11.1%` | **44.4%** | `55.6%` | **+33.3 pp** |
| Long In-Context Learning | 20 | `35.0%` | **60.0%** | `40.0%` | **+25.0 pp** |
| Long-Dialogue History | 20 | `30.0%` | **50.0%** | `60.0%` | **+20.0 pp** |
| Single-Document QA | 32 | `31.2%` | **46.9%** | `46.9%` | **+15.6 pp** |
| Multi-Document QA | 27 | `40.7%` | **51.9%** | `40.7%` | **+11.1 pp** |
| Code Repository Understanding | 12 | `33.3%` | `33.3%` | **50.0%** | `+0.0 pp` |
| **OVERALL ($n{=}120$)** | **120** | **`32.5%`** (39/120) | **49.2%** (59/120) | **`47.5%`** (57/120) | **+16.7 pp** ($p{=}0.00032$) |

- **Statistical parity with Full KV** (McNemar $+12/-10$, $p{=}0.8318$) while beating matched-memory `SW-16K` by **+16.7 pp** (McNemar $+25/-5$, $p{=}0.00032$). On longer `medium` items ($n{=}34$), Mode B reaches **44.1%** vs `35.3%` Full KV and `17.6%` `SW-16K`.

### 2. Write-Time Mode A (`router_real.pt`, Zero-Shot) on **LongMemEval-120** (~120K Multi-Session Chats)

| Category ($n{=}20$ each) | 9B `SW-16K` | 9B `Router` (0 Retr.) | 9B `SW+BM25` | **9B `Router+BM25`** | 35B `SW-16K` | 35B `SW+BM25` | **35B `Router+BM25`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`knowledge-update`** | `10.0%` | **35.0%** | `40.0%` | **65.0%** (+25) | `10.0%` | `30.0%` | **60.0%** (+30) |
| **`single-session-preference`** | `0.0%` | **15.0%** | `10.0%` | **30.0%** (3×) | `5.0%` | `5.0%` | **15.0%** (3×) |
| **`single-session-user`** | `25.0%` | **40.0%** | `70.0%` | **75.0%** (+5) | `10.0%` | `55.0%` | **75.0%** (+20) |
| **`multi-session`** | `10.0%` | `15.0%` | `25.0%` | **35.0%** (+10) | `0.0%` | `25.0%` | **35.0%** (+10) |
| `temporal-reasoning` | `10.0%` | `5.0%` | `25.0%` | `20.0%` | `5.0%` | `20.0%` | **35.0%** (+15) |
| `single-session-assistant` | `20.0%` | `20.0%` | **90.0%** | `85.0%` | `15.0%` | **95.0%** | `85.0%` |
| **OVERALL ($n{=}120$)** | **`12.5%`** | **21.7%** (+9.2) | **`43.3%`** | **51.7%** (**+8.4 pp**) | **`7.5%`** | **`38.3%`** | **50.8%** (**+12.5 pp**) |
| **Mean L2 KV Tokens** | `0` | **152.3** (0.13%) | `0` | **152.3** (0.13%) | `0` | `0` | **76.5** (0.06%) |

### 3. Additional Core Benchmarks (Scaling, Re-Reading & Multimodal)

| Benchmark / Regime | Model | Baseline | **SpillKV (Bounded GPU HBM)** | Full KV ($O(T)$) |
| :--- | :--- | :--- | :---: | :---: |
| **AA-LCR-100 LLM-Judge** ($n{=}100$) | 9B / 35B | `27.0%` / `17.0%` (`sw+grep`) | **51.0%** / **57.0%** (91–95% Full) | `56.0%` / `60.0%` |
| **Code.Debug-80** (80 repos, ~262K ctx) | 9B / 35B | `46.25%` (shallow L7, 344 tok) | **57.50%** / **68.75%** (**0.0** L2 tok) | `50.0%` / `81.25%` |
| **1M Attribute-Blind 2-Hop** ($n{=}30$) | 9B | `26.7%` (Iter. BM25) / `3.3%` (Iter. Dense) | **100.0%** (1-Pass Fwd) / **96.7%–100%** (Rev) | `O(T²)` (463s) |
| **512K Causal Re-Read ($M{=}256$)** ($n{=}20$) | 9B | `0/20` (Arm B: Wipe State + Del Hop-1) | **19/20 (95.0%)** (Arm A: Keep State + Del Hop-1) | — |
| **1M Scan Time & Peak HBM** (1×H200) | 9B (16K cache, 4K chunks) | `463.4s`, `89 GiB` (Full KV, 2K chunks) | **67.86s**, **18.54 GiB** (flat 128K→1M) | `89 GiB` |
| **800-Frame Video (`1008×616`)** (App. A) | 9B | `547.3 ms/f` recent-win, `36.95 GiB` | **113.7 ms/f (4.81×)**, **18.52 GiB** | `36.95 GiB` |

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

### Load Pretrained Write-Time Router (`router_real.pt`, `strict=True`)
```python
from spillkv import load_pretrained_router

# Downloads ONLY the ~0.7-1.0 MB real-data general router checkpoint from huggingface.co/SII-YmMao/SpillKV
router_9b, meta_9b = load_pretrained_router("SII-YmMao/SpillKV", variant="9b", device="cuda")
router_35b, meta_35b = load_pretrained_router("SII-YmMao/SpillKV", variant="35b", device="cuda")
```

---

## Repository Layout

```text
SpillKV/
├── spillkv/
│   ├── cli.py                   # `qf-read` single-GPU 1M document/folder CLI
│   ├── qf_stream/               # Mode B: Dual-Channel QF-Stream (0 extra weights)
│   │   ├── reader.py            # 5-line `QFStreamReader` & `read_document` SDK
│   │   ├── engine.py            # `NeuralStreamingSession` (PinQ-GDN + shadow Q_probe + online rescore)
│   │   └── backbone.py          # Self-contained frozen Qwen3.5 / Qwen3.6 hybrid engine (PyTorch fallback)
│   └── spillkv_router/          # Mode A: Write-Time DeepDynamicRouterB8 + safe L3 archive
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
