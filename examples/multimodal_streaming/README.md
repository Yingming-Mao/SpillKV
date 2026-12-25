# Open-Skydive: Experimental Multimodal SpillKV Branch (`examples/multimodal_streaming/`)

**Bounded `O(1)` active GPU KV+GDN cache for continuous 720p video & desktop streams on H200 (`Qwen3.5-9B`) and Apple Silicon (`Qwen3.5-4B-4bit`, ~3.5 GiB Metal peak) — zero weight fine-tuning.**

> **Scope & Honesty Note**:
> - This directory is the **experimental Write-Time multimodal streaming extension** of the unified `SpillKV` / `QF-Stream` architecture.
> - It currently runs in **Write-Time streaming mode** (single-pass GDN L1 + shadow suffix `L2-Task` probe + `delta_ema` `L2-Salience` + on-demand 4×4 Contact-Sheet Visual L3) and has **not yet integrated** the Read-Time Same-Denominator Online Re-Scoring mechanism from the text `QF-Stream` track.
> - `O(1)` applies strictly to active GPU KV + GDN state; the optional host-RAM JPEG Visual L3 archive grows linearly (~15 KB/frame).

## Architecture
- **L0 (Local Window)**: Keeps the most recent full-resolution frames for immediate grounding.
- **L1 (24/30-Layer Gated DeltaNet)**: Untouched `O(1)` recurrent state continuously digesting incoming visual frames.
- **L2-Task (Shadow Suffix Probe + Elastic Backfill + Static-Frame Skip Gate)**: Runs a suffix relevance forward (`logit("Yes") - logit("No")`) on changed frames (preferring `score > 0`, with elastic backfill of unused slots up to budget).
  - *Honest Overhead*: In PyTorch (`h200/mm_spillkv_torch.py`), each probed frame clones GDN & conv states, runs the suffix forward, syncs via `.item()`, and restores states via `copy_()`.
  - *Static-Frame Skip Gate (`delta_prev < 0.0015`)*: Skips redundant probes on static desktop frames. On Apple M4 Pro (`Qwen3.5-4B-4bit`, 20-frame A/B), it skips **65.0%** of probes on a mostly-static desktop (`378.9 → 324.3 ms/f`, **-14.4%**) and **0.0%** on high-motion streams (`388.0` vs `381.5 ms/f`); on the H200 720p 800-frame stream, it skips **63.0%** of probes.
- **L2-Salience (Pure `delta_ema` Visual Surprise)**: Retains unexpected popups/alerts unrelated to the current goal.
- **Compact Temporal M-RoPE**: Preserves exact 2D `(dh, dw)` spatial coordinates inside each kept frame while compacting temporal offsets across `[Prefix | L2 | L0]`.
- **On-Demand 4×4 Contact-Sheet Visual L3**: Host-RAM JPEG archive (~15 KB/frame, 0 GPU VRAM), triggered on `/scrub` or cold-frame recall (`100%` hit on cell #9, `KEY-6194 / Tokyo-3`, `3.71 GiB` Metal peak).
- **macOS Local Prototype (`src/live_skydive_mac.py`)**: Accessibility Tree Set-of-Mark (`AXUIElement`), `HumanOverrideGuard` (>25 px cursor displacement abort), local `mlx-audio` voice helper, and `--backend local | remote`.

## Quickstart (Apple Silicon Local OR Remote H200 Backend)

> Grant **Screen Recording** and **Accessibility** permissions to your Terminal app in *System Settings → Privacy & Security*.

```bash
# 1. Local 4B on Apple Silicon (dry-run CUA by default):
./run_demo.sh

# 2. Remote H200 9B backend (after ssh -L 8787:127.0.0.1:8787 ...):
./run_demo.sh --backend remote --remote-url http://127.0.0.1:8787
```

## Verified Benchmark Results (1× NVIDIA H200, Stock `Qwen3.5-9B`, BF16, Zero Weight Edits)

![Multimodal SpillKV Results](results/fig_main_open_skydive.png)

### 1. 720p HD Physical Wall (`1008×616`, ~618 tok/frame, `100 → 800` frames = **494,704 tokens**)

| Stream Length | Total Tokens | `Multimodal SpillKV` (32f Budget + Skip Gate) | `Full KV` (Uncompressed) | Measured Gain |
|---:|---:|---|---|---|
| 100 f | 61,804 | `18.38 GiB` · `132.6 ms/f` · KV `16.1K` (26.1%) | `20.11 GiB` · `174.6 ms/f` | **1.32× faster**, `-1.73 GiB` |
| 250 f | 154,504 | `18.45 GiB` · `118.2 ms/f` · KV `17.4K` (11.2%) | `23.72 GiB` · `241.0 ms/f` | **2.04× faster**, `-5.27 GiB` |
| 500 f | 309,004 | `18.51 GiB` · `88.1 ms/f` · KV `19.2K` (6.2%) | `29.73 GiB` · `378.6 ms/f` | **4.30× faster**, `-11.21 GiB` |
| **800 f** | **494,704** | **`18.52 GiB` (FLAT +0.13 GiB)** · **`113.7 ms/f`** · KV **`19.2K` (25.7× comp.)** · Skip `63.0%` | **`36.95 GiB` (OOM on 24/32GB)** · **`547.3 ms/f`** | **4.81× faster**, **`-18.44 GiB` HBM** |

*Honest 800-frame QA note*: Across 494.7K tokens, `mm_spillkv` recalled needle #1 (`INV-5501`, exact hit) and output `DB_TIMEOUT` instead of the exact suffix `DB_TIMEOUT_6608` (`1/2` exact needle match vs `2/2` for uncompressed `Full KV` at `36.95 GiB`).

### 2. Real Public `Video-MME` Pilot (20 Cached Med/Long Videos, `n=60` Official MCQs, 96 Frames/Video, 32-Frame Budget)

| Method | Overall (`n=60`) | Long Split (`n=42`, 30–60 min) | Mean Active KV | Peak HBM | Mean Latency |
|---|---:|---:|---:|---:|---:|
| Sliding Window (`L0=8`) | 35.0% | 38.1% | 1,057 | 18.01 GiB | 73.2 ms/f |
| DeltaS* *(simplified same-weight)* | 63.3% | 64.3% | 3,987 | 17.83 GiB | 80.1 ms/f |
| InfiniPot-V* *(simplified same-weight)* | 70.0% | 69.0% | 3,986 | 17.83 GiB | **70.2 ms/f** |
| **Multimodal SpillKV (Ours, 32f)** | **70.0%** | **69.0%** | **3,360 (3.5× less than Full)** | **17.81 GiB** | 124.2 ms/f |
| Full KV (96f Uncompressed) | 68.3% | 64.3% | 11,807 | 18.13 GiB | 95.3 ms/f |

### 3. Controlled Synthetic Diagnostics (Not Real OSWorld)

| Method | Synthetic Desktop QA (`n=12`, 60f) | Synthetic GUI SoM+Type (`n=15`, 45f) |
|---|---:|---:|
| Sliding Window | 0.0% | 0.0% |
| DeltaS* *(simplified)* | 66.7% | 13.3% |
| InfiniPot-V* *(simplified)* | 75.0% | 66.7% |
| **Multimodal SpillKV (Ours)** | **100.0%** | **100.0%** |
| Full KV (Upper Bound) | 100.0% | 100.0% |

> **Honest Limitations**:
> 1. On natural high-motion video (`Video-MME n=60`), `mm_spillkv` matches simplified `InfiniPot-V*` at `70.0%` using **15.7% fewer KV tokens** (`3,360` vs `3,986`), while incurring higher per-frame latency (`124.2` vs `70.2 ms/f`) due to the PyTorch suffix probe. Integrating the Read-Time Same-Denominator Online Re-Scoring from `QF-Stream` is the direct next step to remove this probe overhead.
> 2. `DeltaS*` and `InfiniPot-V*` are simplified same-weight re-implementations inside our harness (`h200/mm_spillkv_torch.py`), not the authors' standalone repositories.
> 3. Clean Re-prefill ablation on the earlier tight-budget Video-MME Med/Long split (`n=30`, 10f): `mm_spillkv` scored `56.7%` vs Clean Re-prefill `50.0%` (+2 Qs) at 991 KV, and tied at `60.0%` under elastic backfill (1,230 KV), showing GDN provides modest auxiliary context while L2 frame selection and realistic 32-frame budgets drive the primary accuracy jump (`60.0% → 70.0%`).
