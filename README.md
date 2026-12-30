# SpillKV: Recoverable Forgetting with Bounded Working Memory

### *LLMs Can Forget, As Long As They Can Read Again.*

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v3)-b31b1b.svg)](paper.pdf)
[![Weights](https://img.shields.io/badge/HuggingFace-SII--YmMao%2FSpillKV-yellow.svg)](https://huggingface.co/SII-YmMao/SpillKV)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Update (v0.4.0 / arXiv v3):** Unified prefix-free `[Sink | L2 | L0]` cache layout (dropping `PinQ` by default), **Pure-Transformer flagship Qwen3-32B** LongBench v2 (`52.50%` vs `46.67%` Full KV, $p{=}0.0156$) + zero-YaRN 512K (`100%`) / 1M (`70%`) results, **Native Finch 3-upgrade ablations**, and **Hybrid vs. Pure-Transformer Mode A boundary** results added.

<p align="center">
  <img src="assets/spillkv_architecture.png" alt="SpillKV Architecture: Recoverable Forgetting with Bounded Working Memory" width="100%"/>
</p>

SpillKV explores **Recoverable Forgetting** as an alternative to scaling GPU KV-cache memory linearly with context length. Because the full plain-text history stays intact on the host, GPU eviction is no longer permanent loss — what matters is not a token's raw attention score, but the **counterfactual cost of forgetting and trying to recover it later**.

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

- **Statistical parity with Full KV on Hybrid 35B** (McNemar $+12/-10$, $p{=}0.8318$) while beating matched-memory `SW-16K` by **+16.7 pp** (McNemar $+25/-5$, $p{=}0.00032$). On longer `medium` items ($n{=}34$), Mode B reaches **44.1%** vs `35.3%` Full KV and `17.6%` `SW-16K`.
- **Cross-Architecture Pure-Transformer Flagship (`Qwen3-VL-32B-Instruct`, 64 full GQA layers, 0 GDN, 100% matched LBv2 $n{=}120$):** Unified prefix-free Mode B (16K) reaches **52.50%** (63/120, `79.9 GB` peak), significantly beating **Full KV `46.67%`** (56/120, `96.6 GB`; McNemar $+7/-0$, exact $p{=}0.0156$) with 16.7 GB less VRAM, and beating `SW-16K` (`45.00%`, 54/120) by **+7.50 pp**.
- **Zero-YaRN Beyond-Window Extrapolation & Native Finch 3-Upgrade Ablation (`Qwen3-32B`, native 256K, flat `68.3 GB` VRAM, unconfounded $M{=}256$ 2-Hop):**
  - **Compact RoPE** vs. Finch sparse position IDs at 512K (2× native): **100.0%** ($n{=}15$) vs. **0.0%** ($n{=}10$, H2 recall 30%); at 1M (4× native, $n{=}10$): **70.0%** (100% H1/H2 recall) vs. `0.0%` SW-16K.
  - **128-tok Page-Level** vs. Finch token-level (`page_size=1`): **100.0%** vs. `80.0%` (128K 2-Hop) and **27.02** vs. `24.66` (`AA-LCR-30`) at matched latency.
  - **Shadow GDN Restore** vs. unprotected GDN on Hybrid 9B (`AA-LCR-30`): **36.04** vs. `35.13`; wiping GDN mid-scan collapses H2 recall from `100%` → **13.3%** (`AA-LCR-30` `35.3` → **14.6**).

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

> **Hybrid vs. Pure-Transformer Write-Time Boundary:** Replicating the exact 70% UltraChat distillation on pure-Transformer `Qwen3-32B` (0 GDN layers) yields `0/397` zero-VOI episodes and flat zero-shot LongMemEval-120 (`50.0% / 50.8% / 49.2%` across `106–171` L2 tokens vs. `51.7%` `SW+BM25`). While Mode B is architecture-agnostic, ultra-sparse Mode A (`<0.15%` L2) specifically synergizes with hybrid GDN background recurrence.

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

## Honest Failure Modes & Multi-Turn Costs

SpillKV is an early research direction toward **Recoverable Forgetting**, not a claim that infinite context is solved. Please note four concrete boundaries before deploying:

1. **Mode B Rescan Cost in Multi-Turn Chats:** Mode B (`qf-read`) scans a 1M-token archive in **67.9 s** on 1×H200 at a flat **18.5 GiB** peak HBM. That is $6.8\times$ faster than Full KV for a single deep query over a static archive, **but Mode B is query-conditioned** — issuing 20 unrelated Mode B questions over the same 1M archive would pay $20\times$ the scan cost unless paired with Mode A (write-time retention) or lexical lookup (`rg`/BM25) for easy turns.
2. **Exact Code-Symbol Lookup Belongs to `rg/grep`:** On LongBench v2 *Code Repository Understanding* ($n{=}12$), Mode B (16K) scores `33.3%` vs Full KV `50.0%`. Exact symbol definitions have low recovery cost and should be fetched with `rg`/BM25 rather than streaming summarization.
3. **Autonomous Tool Switching on Frozen Backbones Is Still Noisy:** Exposing `qf-read` as a CLI inside `bash` raises autonomous holistic invocation on frozen Qwen3.5-9B from `10%` (custom XML tool) to `33.3%` (`3/9`), while `8/9` implicit constraints route directly to Mode A. However, frozen 9B still exhibits strong `rg` inertia (`5/9` holistic items stay on `rg`). Reliable metacognitive switching—knowing *when* to stop grepping and trigger a reread—remains an open problem.
4. **Over-Tight Adversarial Regularization Causes Format Shortcuts:** Pushing synthetic injection suppression too hard (`router_real_v2`) boosts synthetic 128K 3-CE to `74.1%`, but teaches a format shortcut that suppresses workspace-log notes on out-of-distribution benchmarks. We therefore ship `router_real.pt` (`v1`, 70% real multi-turn dialogues) as the default checkpoint.

---

## Repository Layout

```text
SpillKV/
├── assets/
│   ├── spillkv_architecture.png # High-res architecture overview (GDN + GQA + Host L3 + Reread)
│   └── make_hero_diagram.py
├── spillkv/
│   ├── cli.py                   # `qf-read` single-GPU 1M document/folder CLI
│   ├── qf_stream/               # Mode B: Dual-Channel QF-Stream (0 extra weights)
│   │   ├── reader.py            # 5-line `QFStreamReader` & `read_document` SDK
│   │   ├── engine.py            # `NeuralStreamingSession` (PinQ-GDN + shadow Q_probe + online rescore)
│   │   └── backbone.py          # Self-contained frozen Qwen3.5 / Qwen3.6 hybrid engine (PyTorch fallback)
│   └── spillkv_router/          # Mode A: Write-Time DeepDynamicRouterB8 + safe L3 archive
│       ├── router.py            # Exact trained `DeepDynamicRouterB8` + `strict=True` HF loader
│       └── sandbox_l3.py        # Safe pure-Python `PlainTextL3Archive` (no host shell execution)
├── benchmarks/
│   ├── bench_longbench_v2.py    # Reproduce LongBench v2 (Mode B 16K vs Full KV vs SW-16K)
│   ├── bench_longmemeval.py     # Reproduce LongMemEval Mode A (BM25 + official rubric + router)
│   └── bench_synthetic_1m_2hop.py # Self-contained 512K/1M attribute-blind 2-hop benchmark
├── examples/
│   └── multimodal_streaming/    # Early Multimodal SpillKV pilot (1008x616 video + Video-MME + Apple MLX)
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
