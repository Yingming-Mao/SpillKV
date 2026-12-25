"""Generate the updated 4-panel honest benchmark figure for Open-Skydive / Multimodal SpillKV.

Includes the 720p 800-frame Physical Wall (494.7K tokens) and Real Video-MME n=60 (96f, 32f budget).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"

d_desk = json.loads((RESULTS / "h200_9b_bench.json").read_text())
d_vmme_ml = json.loads((RESULTS / "h200_videomme_medlong_9b.json").read_text())
d_fin = json.loads((RESULTS / "h200_finale_9b.json").read_text())
d_mega = json.loads((RESULTS / "h200_mega_9b.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.6,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))
fig.patch.set_facecolor("white")

C_SW = "#9AA5B1"
C_DS = "#E69F00"
C_IP = "#56B4E9"
C_OURS = "#0072B2"
C_FULL = "#2B3440"
C_CLEAN = "#009E73"
C_RED = "#D55E00"

methods = ["sliding_window", "deltas", "infinipot_v", "mm_spillkv", "full_kv"]
labels = ["Sliding\nWindow", "DeltaS*\n(Simplified)", "InfiniPot-V*\n(Simplified)", "Multimodal\nSpillKV (Ours)", "Full KV\n(Uncomp.)"]
colors = [C_SW, C_DS, C_IP, C_OURS, C_FULL]
x = np.arange(len(methods))
w = 0.36

# ---------------- Panel (a): 720p HD Physical Wall (494.7K Tokens) ----------------
ax = axes[0, 0]
w_ours = d_mega["wall_720p"]["mm_spillkv"]
w_full = d_mega["wall_720p"]["full_kv"]
fr = [p["frames"] for p in w_ours]
ms_ours = [p["recent_ms_per_frame"] for p in w_ours]
ms_full = [p["recent_ms_per_frame"] for p in w_full]
hbm_ours = [p["peak_hbm_gib"] for p in w_ours]
hbm_full = [p["peak_hbm_gib"] for p in w_full]

ax.plot(fr, ms_full, "o-", color=C_FULL, linewidth=2.3, label="Full KV Latency (547.3 ms/f @ 800f)")
ax.plot(fr, ms_ours, "s-", color=C_OURS, linewidth=2.5, label="SpillKV Latency (113.7 ms/f, 4.81x faster)")
ax.annotate(
    "800f (494.7K tok):\n113.7 ms/f · 18.52 GiB\n25.7x KV comp. · 63% skip\n(QA: 1/2 exact vs 2/2 Full)",
    xy=(800, 113.7), xytext=(390, 225),
    arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.4),
    fontsize=7.9, fontweight="bold", color=C_OURS,
    bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=C_OURS, alpha=0.92),
)
ax.set_xlabel("720p HD Stream Length (1008x616, ~618 tok/f -> 494.7K tok @ 800f)")
ax.set_ylabel("Recent 20-Frame Latency (ms/frame)")
ax.set_ylim(50, 620)
ax.set_title("(a) 720p HD Physical Wall: Latency & Peak HBM (H200)")
ax.grid(True, linestyle="--", alpha=0.3)

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(fr, hbm_full, "o:", color=C_RED, linewidth=2.0, label="Full KV Peak HBM (36.95 GiB, OOM on 24/32GB)")
ax2.plot(fr, hbm_ours, "s:", color=C_CLEAN, linewidth=2.2, label="SpillKV Peak HBM (18.52 GiB FLAT)")
ax2.axhline(24.0, color=C_RED, linestyle="-.", linewidth=1.0, alpha=0.55)
ax2.text(115, 24.6, "24 GB Consumer GPU Wall", fontsize=7.6, color=C_RED, fontweight="bold")
ax2.set_ylabel("Peak CUDA HBM (GiB)", color=C_RED)
ax2.set_ylim(16.0, 41.0)
l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, facecolor="white", framealpha=0.90, fontsize=7.3)

# ---------------- Panel (b): Real Video-MME n=60 (96 frames, 32f budget) ----------------
ax = axes[0, 1]
s60 = d_mega["videomme_32f_budget"]["summary"]
acc_all = [s60[m]["acc_pct"] for m in methods]
acc_long = [s60[m]["long_acc_pct"] for m in methods]
kv_k = [s60[m]["mean_kv_tokens"] / 1000.0 for m in methods]

b1 = ax.bar(x - w / 2, acc_all, width=w, color=colors, alpha=0.80, edgecolor="black", linewidth=0.7, label="Overall (n=60, 20 vids, 96f)")
b2 = ax.bar(x + w / 2, acc_long, width=w, color=colors, alpha=1.0, edgecolor="black", linewidth=0.9, hatch="..", label="Long Split Only (n=42, 30-60 min)")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
for i, kv in enumerate(kv_k):
    ax.text(i, 4.0, f"{kv:.1f}K KV", ha="center", va="bottom", fontsize=7.5, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#1A202C", edgecolor="none", alpha=0.75))
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.6)
ax.set_ylim(0, 92)
ax.set_ylabel("Official MCQ Accuracy (%)")
ax.set_title("(b) Real Video-MME (n=60, 96f/vid, 32f SpillKV Budget)")
ax.legend(loc="upper left", frameon=False, fontsize=8.2)
ax.grid(axis="y", linestyle="--", alpha=0.3)

# ---------------- Panel (c): Controlled Synthetic Diagnostics ----------------
ax = axes[1, 0]
desk_vals = [d_desk["desktop_stream_bench"]["summary"][m]["overall_pass_pct"] for m in methods]
gui_vals = [d_fin["gui_15_control"]["summary"][m]["exact_action_pct"] for m in methods]
b1 = ax.bar(x - w / 2, desk_vals, width=w, color=colors, alpha=0.72, edgecolor="black", linewidth=0.7, label="Synthetic Desktop QA (n=12, 60f)")
b2 = ax.bar(x + w / 2, gui_vals, width=w, color=colors, alpha=1.0, edgecolor="black", linewidth=0.9, hatch="//", label="Synthetic GUI SoM+Type (n=15, 45f)")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.6)
ax.set_ylim(0, 118)
ax.set_ylabel("Exact Success Rate (%)")
ax.set_title("(c) Controlled Synthetic Desktop & GUI Diagnostics (Not OSWorld)")
ax.legend(loc="upper left", frameon=False, fontsize=8.2)
ax.grid(axis="y", linestyle="--", alpha=0.3)

# ---------------- Panel (d): Budget Scaling Progression on Real Video-MME ----------------
ax = axes[1, 1]
prog_labels = [
    "Sliding\n(L0=8, 1.1K)",
    "SpillKV 10f\nTight (1.0K)",
    "SpillKV 10f\nBackfill (1.2K)",
    "SpillKV 32f\n(3.4K KV)",
    "Full KV\n96f (11.8K)",
]
prog_vals = [
    s60["sliding_window"]["acc_pct"],
    d_vmme_ml["summary"]["mm_spillkv"]["acc_pct"],
    d_fin["videomme_backfill"]["summary"]["mm_spillkv_backfill_acc_pct"],
    s60["mm_spillkv"]["acc_pct"],
    s60["full_kv"]["acc_pct"],
]
prog_cols = [C_SW, "#5B9BD5", "#2B7BBA", C_OURS, C_FULL]
x5 = np.arange(len(prog_labels))
bars = ax.bar(x5, prog_vals, width=0.52, color=prog_cols, edgecolor="black", linewidth=0.8)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
ax.annotate(
    "32f budget (~17.81 GiB HBM):\n+10.0 pts vs 10f, +1.7 pts vs Full KV\nat 3.5x KV compression!",
    xy=(3, 70.0), xytext=(1.1, 76.5),
    arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.3),
    fontsize=7.9, fontweight="bold", color=C_OURS,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF8FF", edgecolor=C_OURS),
)
ax.set_xticks(x5)
ax.set_xticklabels(prog_labels, fontsize=8.2)
ax.set_ylim(0, 92)
ax.set_ylabel("Real Video-MME Accuracy (%)")
ax.set_title("(d) Realistic L2 Budget Scaling (10f -> 32f, Zero Extra HBM)")
ax.grid(axis="y", linestyle="--", alpha=0.3)

fig.suptitle(
    "Open-Skydive / Multimodal SpillKV: 720p 800-Frame Physical Wall & Real Video-MME (Qwen3.5-9B, 1x H200)",
    fontsize=12.4, fontweight="bold", y=0.985,
)
fig.text(
    0.5, 0.012,
    "Zero weight edits on stock Qwen3.5-9B. DeltaS* & InfiniPot-V* are simplified same-weight re-implementations. "
    "Video-MME n=60 spans 20 cached med/long videos (96f/vid); 10f pilot bars in (d) are from the earlier n=30 (64f) split.",
    ha="center", fontsize=8.1, color="#4A5568", style="italic",
)

plt.tight_layout(rect=[0, 0.032, 1, 0.962])
out_png = RESULTS / "fig_main_open_skydive.png"
out_pdf = RESULTS / "fig_main_open_skydive.pdf"
fig.savefig(out_png, dpi=200)
fig.savefig(out_pdf)
print(f"Saved {out_png} and {out_pdf}")
