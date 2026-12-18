#!/usr/bin/env python3
"""Generate publication-grade 3-panel showdown + dudect chart for 03-zen5-url-shield."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = Path("artifacts/url_shield_bench.json")
    if not p.exists():
        print("Missing artifacts/url_shield_bench.json")
        return
    d = json.loads(p.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "figure.facecolor": "#06090F",
        "axes.facecolor": "#0B111C",
        "axes.edgecolor": "#1E293B",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#E2E8F0",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#172133",
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=160)
    fig.patch.set_facecolor("#06090F")

    models = d["models"]
    names = [m["name"] for m in models]

    # Panel 1: Zero-Day Recall & Live OpenPhish Recall (%)
    ax = axes[0]
    y = np.arange(len(models))
    h = 0.36
    zd_rec = [m["zd_recall"] for m in models]
    lv_rec = [m["live_recall"] for m in models]
    b1 = ax.barh(y - h / 2, zd_rec, height=h, color="#38BDF8", label="Zero-Day Test (15k unseen)")
    b2 = ax.barh(y + h / 2, lv_rec, height=h, color="#34D399", label="Live OpenPhish (today)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("Phishing Detection Recall (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Zero-Day & Live OpenPhish Recall", fontsize=11, fontweight="bold", pad=10, color="#F8FAFC")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.8, facecolor="#06090F", edgecolor="#334155")
    for b, v in zip(b1, zd_rec):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.6, color="#BAE6FD", fontweight="bold")
    for b, v in zip(b2, lv_rec):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.6, color="#A7F3D0", fontweight="bold")

    # Panel 2: End-to-End Batch=1 Latency (us, raw ASCII string -> prediction)
    ax = axes[1]
    e2e = [m["lat_e2e_us"] for m in models]
    cols = ["#64748B", "#94A3B8", "#F59E0B", "#FB923C", "#34D399", "#2DD4BF", "#38BDF8"]
    bars = ax.barh(y, e2e, height=0.58, color=cols[:len(models)])
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(min(e2e) * 0.5, max(e2e) * 3.8)
    ax.set_xlabel("End-to-End Latency (us, log — raw string to verdict)", fontsize=9, fontweight="bold")
    ax.set_title("Batch=1 End-to-End Latency (1 Core)", fontsize=11, fontweight="bold", pad=10, color="#F8FAFC")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for b, v in zip(bars, e2e):
        ax.text(v * 1.14, b.get_y() + b.get_height() / 2, f"{v:.2f} us", va="center", fontsize=8.2, color="#F8FAFC", fontweight="bold")

    # Panel 3: dudect Welch's |t| Timing Side-Channel Audit
    ax = axes[2]
    du = d["dudect"]
    xs = [s / 1000.0 for s in du["samples"]]
    ax.plot(xs, du["gbdt_t"], "o-", color="#F43F5E", linewidth=2.6, markersize=6, label="Compiled C GBDT (64 trees)")
    ax.plot(xs, du["lut4_t"], "s-", color="#34D399", linewidth=2.4, markersize=6, label="Zen5 LUT-4 VPSHUFB (8KB)")
    ax.plot(xs, du["lut3_t"], "D-", color="#38BDF8", linewidth=2.4, markersize=6, label="Zen5 LUT-3 VPTERNLOGD JIT")
    ax.axhline(4.5, color="#F59E0B", linestyle="--", linewidth=1.6, label="dudect leak threshold (|t| = 4.5)")
    ax.set_xlabel("RDTSCP Timed Probes (thousands)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Welch's |t| Statistic (lower = constant-time)", fontsize=9.5, fontweight="bold")
    ax.set_title("dudect Constant-Time Side-Channel Audit", fontsize=11, fontweight="bold", pad=10, color="#F8FAFC")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.8, facecolor="#06090F", edgecolor="#334155")

    fig.suptitle(
        "03-ZEN5-URL-SHIELD — Zero-Day Protective DNS & Constant-Time Learned Bloom Filter (AMD Ryzen 7 9800X3D, 0% GPU)\n"
        f"120k Train / 30k Unseen Zero-Day Domains (0 Parent Overlap) + {d['n_live_openphish']} Live OpenPhish • Raw ASCII Hostname E2E",
        fontsize=12.0, fontweight="bold", color="#F8FAFC", y=0.99
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    out = Path("artifacts/url_shield_showdown.png")
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[chart] saved {out}")


if __name__ == "__main__":
    main()
