#!/usr/bin/env python3
"""Generate a crisp, high-recognition 300-DPI hero architecture diagram for GitHub README."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
})

OUT = Path(__file__).parent / "spillkv_architecture.png"


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Title banner
    ax.text(6.0, 5.95, "SpillKV: Recoverable Forgetting with Bounded Working Memory",
            ha="center", va="top", fontsize=14.5, fontweight="bold", color="#0F172A")
    ax.text(6.0, 5.56, "LLMs can forget most of the KV cache — as long as the plain-text archive stays intact on the host to look up or read again.",
            ha="center", va="top", fontsize=9.8, color="#475569")

    def rbox(x, y, w, h, fc, ec, lw=1.6, rad=0.14):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.04,rounding_size={rad}",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)

    # Top: Host Plain-Text L3 Archive
    rbox(0.35, 4.35, 11.30, 0.92, "#F8FAFC", "#64748B", lw=1.8)
    ax.text(6.0, 5.06, "HOST L3 ARCHIVE  —  Lossless Plain Text (Unbounded Length T: 128K → 1M+ Tokens, 0 GPU HBM)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.text(6.0, 4.65, "Full conversation history, documents, or codebase stays on CPU / disk.   GPU eviction is no longer permanent loss.",
            ha="center", va="center", fontsize=8.8, color="#334155")

    # Left Card: Mode A (Write-Time)
    rbox(0.35, 0.35, 5.35, 3.35, "#EFF6FF", "#2563EB", lw=1.8)
    ax.text(3.025, 3.45, "MODE A · Write-Time (Question Unknown)",
            ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1D4ED8")
    ax.text(3.025, 3.13, "What is worth keeping before future queries arrive?",
            ha="center", va="center", fontsize=8.6, style="italic", color="#1E40AF")

    # Sub-boxes inside Mode A
    rbox(0.58, 2.05, 4.89, 0.86, "#FFFFFF", "#93C5FD", lw=1.3, rad=0.10)
    ax.text(3.025, 2.68, "Lightweight Counterfactual Router (~1 MB, Frozen Backbone)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#1E3A8A")
    ax.text(3.025, 2.32, "Taps 75%-depth residual states + causal topic supersession\n(newer updates suppress stale facts; filler exerts 0 suppression)",
            ha="center", va="center", fontsize=7.8, color="#334155", linespacing=1.25)

    rbox(0.58, 0.58, 2.34, 1.24, "#DBEAFE", "#3B82F6", lw=1.3, rad=0.10)
    ax.text(1.75, 1.56, "RETAIN in L2 KV", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1D4ED8")
    ax.text(1.75, 1.05, "High recovery cost:\n• Implicit preferences\n• Multi-turn updates\n(0.06%–0.13% of 120K)",
            ha="center", va="center", fontsize=7.5, color="#1E293B", linespacing=1.22)

    rbox(3.13, 0.58, 2.34, 1.24, "#F1F5F9", "#94A3B8", lw=1.3, rad=0.10)
    ax.text(4.30, 1.56, "SPILL → LOOK UP", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#334155")
    ax.text(4.30, 1.05, "Low recovery cost:\n• Named code symbols\n• Verbatim references\n(Recover via rg / BM25)",
            ha="center", va="center", fontsize=7.5, color="#334155", linespacing=1.22)

    ax.annotate("", xy=(1.75, 1.84), xytext=(2.45, 2.04), arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.3))
    ax.annotate("", xy=(4.30, 1.84), xytext=(3.60, 2.04), arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.3))

    # Right Card: Mode B (Read-Time)
    rbox(6.30, 0.35, 5.35, 3.35, "#ECFDF5", "#059669", lw=1.8)
    ax.text(8.975, 3.45, "MODE B · Read-Time (Question Known, 0 Training)",
            ha="center", va="center", fontsize=10.8, fontweight="bold", color="#047857")
    ax.text(8.975, 3.13, "Pin the question, stream chunks, reread with carried state",
            ha="center", va="center", fontsize=8.6, style="italic", color="#065F46")

    # GDN & GQA division of labor
    rbox(6.53, 1.68, 2.36, 1.23, "#D1FAE5", "#10B981", lw=1.3, rad=0.10)
    ax.text(7.71, 2.66, "Frozen GDN Layers", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#065F46")
    ax.text(7.71, 2.40, "“What to look for”", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#047857")
    ax.text(7.71, 1.98, "Fixed O(1) recurrent state\ncarries query-conditioned\nclues across 1M tokens",
            ha="center", va="center", fontsize=7.5, color="#1E293B", linespacing=1.22)

    rbox(9.06, 1.68, 2.36, 1.23, "#FFFFFF", "#34D399", lw=1.3, rad=0.10)
    ax.text(10.24, 2.66, "Frozen GQA Layers", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#065F46")
    ax.text(10.24, 2.40, "“What was said” (≤16K)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#047857")
    ax.text(10.24, 1.98, "Shadow query probe +\nonline rescoring keeps top\nverbatim evidence pages",
            ha="center", va="center", fontsize=7.5, color="#1E293B", linespacing=1.22)

    rbox(6.53, 0.58, 4.89, 0.88, "#FEF3C7", "#D97706", lw=1.3, rad=0.10)
    ax.text(8.975, 1.22, "Optional Pass-2 Rereading with Carried State",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#92400E")
    ax.text(8.975, 0.84, "Knowledge formed on Pass 1 steers Pass 2 evidence selection\n(512K clue-deleted causal control: 19/20 kept state vs 0/20 wiped)",
            ha="center", va="center", fontsize=7.6, color="#78350F", linespacing=1.22)

    ax.annotate("", xy=(7.71, 1.48), xytext=(7.71, 1.67), arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.3))
    ax.annotate("", xy=(10.24, 1.48), xytext=(10.24, 1.67), arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.3))

    # Arrows between Host L3 Archive and Mode A / Mode B
    ax.annotate("", xy=(3.025, 4.33), xytext=(3.025, 3.72),
                arrowprops=dict(arrowstyle="<->", color="#2563EB", lw=1.8))
    ax.text(3.16, 4.02, "spill / BM25 / rg lookup", fontsize=8.2, fontweight="bold", color="#1D4ED8", va="center")

    ax.annotate("", xy=(8.975, 4.33), xytext=(8.975, 3.72),
                arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.8))
    ax.text(9.11, 4.02, "stream chunks / reread", fontsize=8.2, fontweight="bold", color="#047857", va="center")

    # Center bridge badge
    ax.text(6.0, 2.02, "O(1)\nGPU\nHBM", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#475569",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec="#CBD5E1", lw=1.2))

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
