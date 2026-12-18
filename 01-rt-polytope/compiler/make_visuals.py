#!/usr/bin/env python3
"""
Generates publication-grade X/HN visuals from RT-Polytope benchmark results &
hardware-raytraced 3D crystal renders:
  1. Benchmark & hardware-proof summary chart (benchmark_chart.png)
  2. X Hero Showcase composite: 3D crystal city + single-crystal close-up +
     live MNIST digit + probability distribution + real telemetry (hero_showcase.png)
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def make_benchmark_chart(bench_json: Path, out_png: Path, disasm_summary: dict | None = None):
    data = json.loads(bench_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "figure.facecolor": "#0b0f19",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#2d3748",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#1e293b",
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=160)
    fig.patch.set_facecolor("#0b0f19")

    # Panel 1: Throughput (M samples/sec) — RT Core vs SW-BVH vs Direct Oblique Tree
    ax = axes[0]
    labels = ["Hardware RT Core\n(Pure Triangles)", "Software BVH\n(Same Mesh, ALU)", "Direct Oblique Tree\n(Honest ALU Baseline)"]
    vals = [data["rt_msamples_s"], data["sw_bvh_msamples_s"], data["sw_tree_msamples_s"]]
    colors = ["#22d3ee", "#f43f5e", "#a78bfa"]
    bars = ax.bar(labels, vals, color=colors, width=0.56, edgecolor="#0f172a", linewidth=1.2)
    ax.set_ylabel("Throughput (Million samples / sec)", fontsize=10, fontweight="bold")
    ax.set_title("Inference Throughput (Same GPU, Same Trees)", fontsize=11, fontweight="bold", pad=12, color="#f8fafc")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(vals) * 1.24)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.03,
                f"{v:.2f} M/s", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#f8fafc")
    ax.text(0.5, 0.92, f"RT vs SW-BVH (same rays): {data['speedup_rt_vs_sw_bvh']:.2f}x faster",
            transform=ax.transAxes, ha="center", fontsize=9.5, color="#38bdf8",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#22d3ee", alpha=0.9))

    # Panel 2: Ray Traversal Rate (GRays/s) & Exactness Audit
    ax = axes[1]
    r_labels = ["Hardware RT Core\n(Blackwell 4th-Gen TTU)", "Software BVH\n(FP32 Shader Cores)"]
    r_vals = [data["rt_grays_s"], data["sw_bvh_grays_s"]]
    r_bars = ax.bar(r_labels, r_vals, color=["#34d399", "#fb7185"], width=0.48)
    ax.set_ylabel("Billion Rays / sec (GRays/s)", fontsize=10, fontweight="bold")
    ax.set_title("Ray-Triangle Classification Rate", fontsize=11, fontweight="bold", pad=12, color="#f8fafc")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(r_vals) * 1.38)
    for bar, v in zip(r_bars, r_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(r_vals) * 0.03,
                f"{v:.2f} GRays/s", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#f8fafc")
    audit_txt = (
        f"Test Accuracy: {data['rt_core_acc']:.2f}% (CPU ref: {data['cpu_ref_acc']:.2f}%)\n"
        f"Pred Match: {data['rt_pred_match_pct']:.2f}%  |  Ray Match: {data['rt_ray_leaf_match_pct']:.3f}%\n"
        f"Mesh: {data['num_tris']:,} tris  |  BLAS: {data['blas_bytes']/(1024*1024):.2f} MB"
    )
    ax.text(0.50, 0.91, audit_txt, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.3, color="#e2e8f0",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#34d399", alpha=0.95))
    ax.set_ylim(0, max(r_vals) * 1.56)

    # Panel 3: Multi-Queue Co-Execution (RT Core + Concurrent FP32 FMA Compute)
    ax = axes[2]
    c_labels = ["RT Core\nAlone", "FP32 FMA\nAlone", "Serial\nSum", "Concurrent\n(Q0 + Async Q1)"]
    c_vals = [
        data["coexec_rt_alone_ms"],
        data["coexec_fma_alone_ms"],
        data["coexec_serial_ms"],
        data["coexec_concurrent_ms"],
    ]
    c_cols = ["#22d3ee", "#f59e0b", "#64748b", "#4ade80"]
    c_bars = ax.bar(c_labels, c_vals, color=c_cols, width=0.54)
    ax.set_ylabel("Wall-Clock Time (ms, lower = better)", fontsize=10, fontweight="bold")
    ax.set_title("Multi-Queue Co-Execution Overlap", fontsize=11, fontweight="bold", pad=12, color="#f8fafc")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(c_vals) * 1.25)
    for bar, v in zip(c_bars, c_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(c_vals) * 0.025,
                f"{v:.1f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#f8fafc")
    ax.text(0.5, 0.92, f"Overlap Speedup: {data['coexec_overlap_speedup']:.2f}x vs serial",
            transform=ax.transAxes, ha="center", fontsize=9.5, color="#4ade80",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#4ade80", alpha=0.9))

    title = (
        f"RT-POLYTOPE: {data['model'].upper()} Compiled to {data['num_tris']:,} 3D Triangles on {data['gpu']}\n"
        f"{data['num_trees']} Oblique Depth-{data['max_depth']} Trees • 0% Tensor Cores • 0 Classification ALU Ops • Pure VK_KHR_ray_query"
    )
    fig.suptitle(title, fontsize=13, fontweight="bold", color="#f8fafc", y=0.99)
    plt.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[chart] saved {out_png}")


def load_rtm_sample_info(rtm_path: Path, sample_idx: int):
    with open(rtm_path, "rb") as f:
        hdr = struct.unpack("<16I", f.read(64))
        num_trees, D, C, num_tris, num_leaves, num_nodes, num_test = hdr[1:8]
        # Skip vertices, wall_cells, wall_meta
        f.seek(num_tris * 36 + num_tris * 8 + num_tris * 8, 1)
        leaf_logits = np.frombuffer(f.read(num_leaves * C * 4), dtype=np.float32).reshape(num_leaves, C)
        # Skip tree_meta (32*T), feat_scale (8*D), nodes (32*N_node)
        f.seek(num_trees * 32 + D * 8 + num_nodes * 32, 1)
        base_logits = np.frombuffer(f.read(C * 4), dtype=np.float32)
        test_x = np.frombuffer(f.read(num_test * D * 4), dtype=np.float32).reshape(num_test, D)
        test_y = np.frombuffer(f.read(num_test * 4), dtype=np.uint32)
        ref_preds = np.frombuffer(f.read(num_test * 4), dtype=np.uint32)
        ref_leaves = np.frombuffer(f.read(num_test * num_trees * 4), dtype=np.uint32).reshape(num_test, num_trees)

    sid = sample_idx % num_test
    logits = base_logits.copy()
    for t in range(num_trees):
        logits += leaf_logits[ref_leaves[sid, t]]
    ex = np.exp(logits - logits.max())
    probs = ex / ex.sum()
    return test_x[sid], int(test_y[sid]), int(ref_preds[sid]), probs, D, C


def _load_font(size: int, bold: bool = False):
    candidates = (
        [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def compose_hero_showcase(
    city_png: Path,
    crystal_png: Path,
    rtm_path: Path,
    bench_json: Path,
    sample_idx: int,
    out_png: Path,
):
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    x_vec, true_y, pred_y, probs, D, C = load_rtm_sample_info(rtm_path, sample_idx)

    f_title = _load_font(18, bold=True)
    f_sub = _load_font(14, bold=False)
    f_mono = _load_font(13, bold=False)
    f_mono_b = _load_font(14, bold=True)

    city = Image.open(city_png).convert("RGBA")
    W, H = city.size

    # Inset 1 (bottom-right): Close-up single crystal frame with glowing border
    if crystal_png.exists():
        crys = Image.open(crystal_png).convert("RGBA")
        cw, ch = int(W * 0.32), int(H * 0.32)
        crys = crys.resize((cw, ch), Image.Resampling.LANCZOS)
        pad = 24
        bx0, by0 = W - cw - pad, H - ch - pad
        draw = ImageDraw.Draw(city)
        draw.rounded_rectangle([bx0 - 5, by0 - 34, bx0 + cw + 5, by0 + ch + 5], radius=10,
                               fill=(8, 12, 24, 232), outline=(56, 189, 248, 235), width=2)
        city.paste(crys, (bx0, by0))
        draw = ImageDraw.Draw(city)
        draw.text((bx0 + 10, by0 - 27), "SINGLE CRYSTAL (TREE #0) | INTERNAL OBLIQUE HYPERPLANES",
                  fill=(186, 230, 253, 255), font=f_mono_b)

    # Inset 2 (top-left): Live input image + 10-class probability bars + telemetry card
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    px0, py0, pw, ph = 24, 24, 488, 336
    od.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=12,
                         fill=(8, 12, 24, 228), outline=(34, 211, 238, 225), width=2)

    od.text((px0 + 18, py0 + 14), "RT-POLYTOPE  |  HARDWARE RT-CORE ML", fill=(34, 211, 238, 255), font=f_title)
    od.text((px0 + 18, py0 + 38), f"{data['gpu']}  |  {data['num_tris']:,} 3D Triangles", fill=(203, 213, 225, 255), font=f_sub)

    # Render 28x28 (or 8x8) digit thumbnail
    side = int(round(D ** 0.5))
    if side * side == D:
        img_arr = np.clip((x_vec.reshape(side, side) + 0.95) / 1.90 * 255.0, 0, 255).astype(np.uint8)
        dig = Image.fromarray(img_arr, mode="L").convert("RGBA").resize((152, 152), Image.Resampling.NEAREST)
        overlay.paste(dig, (px0 + 18, py0 + 68))
        od.rectangle([px0 + 17, py0 + 67, px0 + 171, py0 + 221], outline=(56, 189, 248, 230), width=2)

    # Probability bars (cleanly spaced so 0..9 never collide with footer!)
    bx = px0 + 190
    by = py0 + 66
    for c in range(min(C, 10)):
        p = float(probs[c])
        y = by + c * 17
        is_top = (c == pred_y)
        col = (52, 211, 153, 255) if is_top else (96, 165, 250, 195)
        od.text((bx, y), f"{c}", fill=(248, 250, 252, 255) if is_top else (148, 163, 184, 255),
                font=f_mono_b if is_top else f_mono)
        bar_w = int(p * 195)
        od.rectangle([bx + 20, y + 3, bx + 20 + 195, y + 13], fill=(30, 41, 59, 210))
        if bar_w > 0:
            od.rectangle([bx + 20, y + 3, bx + 20 + bar_w, y + 13], fill=col)
        od.text((bx + 224, y), f"{p*100:5.1f}%", fill=(248, 250, 252, 255) if is_top else (148, 163, 184, 255),
                font=f_mono_b if is_top else f_mono)

    od.line([(px0 + 18, py0 + 244), (px0 + pw - 18, py0 + 244)], fill=(51, 65, 85, 200), width=1)
    od.text((px0 + 18, py0 + 254), f"SAMPLE #{sample_idx}  ->  PRED: {pred_y} (TRUE: {true_y})", fill=(74, 222, 128, 255), font=f_mono_b)
    od.text(
        (px0 + 18, py0 + 278),
        f"Test Acc: {data['rt_core_acc']:.2f}%  |  Per-Ray Match: {data['rt_ray_leaf_match_pct']:.3f}%",
        fill=(226, 232, 240, 255),
        font=f_mono,
    )
    od.text(
        (px0 + 18, py0 + 302),
        f"{data['rt_grays_s']:.2f} GRays/s  |  {data['rt_msamples_s']:.2f}M img/s  |  0% Tensor Cores",
        fill=(250, 204, 21, 255),
        font=f_mono_b,
    )

    out = Image.alpha_composite(city, overlay).convert("RGB")
    out.save(out_png)
    print(f"[hero] saved {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True)
    p.add_argument("--rtm", required=True)
    p.add_argument("--city-png", default="")
    p.add_argument("--crystal-png", default="")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--out-dir", default="artifacts")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    stem = Path(args.rtm).stem
    make_benchmark_chart(Path(args.bench), out_dir / f"{stem}_benchmark.png")
    if args.city_png and Path(args.city_png).exists():
        compose_hero_showcase(
            Path(args.city_png),
            Path(args.crystal_png),
            Path(args.rtm),
            Path(args.bench),
            args.sample,
            out_dir / f"{stem}_hero.png",
        )


if __name__ == "__main__":
    main()
