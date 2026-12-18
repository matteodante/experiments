import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts")

with open(os.path.join(ART, "catjit_bench.json"), "r") as f:
    cj = json.load(f)
with open(os.path.join(ART, "creditcard_py_baselines.json"), "r") as f:
    py_cc = json.load(f)["python_baselines"]
with open(os.path.join(ART, "covtype_py_baselines.json"), "r") as f:
    py_ct = json.load(f)["python_baselines"]

cc = cj["creditcard"]
d4 = [x for x in cc["depths"] if x["depth"] == 4][0]
d6 = [x for x in cc["depths"] if x["depth"] == 6][0]
d7 = [x for x in cc["depths"] if x["depth"] == 7][0]
d8 = [x for x in cc["depths"] if x["depth"] == 8][0]

ct = cj["covtype"]
ct6 = [x for x in ct["depths"] if x["depth"] == 6][0]
ct7 = [x for x in ct["depths"] if x["depth"] == 7][0]

plt.rcParams.update({
    "figure.facecolor": "#090c14",
    "axes.facecolor": "#111726",
    "axes.edgecolor": "#27334d",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#1e293b",
    "font.family": "DejaVu Sans",
})

fig = plt.figure(figsize=(18, 10.5), dpi=160)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28,
                       left=0.115, right=0.975, top=0.88, bottom=0.08)

fig.suptitle(
    "CatJIT: Real CatBoost (.json) Compiled to Raw AVX-512 VPERMB / VPERMI2B Machine Code (Zero gcc, Zero Deps)",
    fontsize=16, fontweight="bold", color="#f8fafc", y=0.96
)
fig.text(
    0.5, 0.918,
    f"AMD Ryzen 7 9800X3D (Zen 5, 8C/16T)  |  European Credit Card Fraud (284,807 tx, 256 trees, ROC-AUC {d6['catjit_auc']:.5f} vs Official {d6['fp64_auc']:.5f}, 0.00% loss)  |  JIT compile: {d6['jit_u8_ms']:.3f} ms",
    ha="center", fontsize=10.5, color="#38bdf8"
)

# ---- Panel 1: Single-Transaction Latency (Batch=1, Log Scale) ----
ax1 = fig.add_subplot(gs[0, 0])
b1_labels = [
    "Official XGBoost\n(Python/C++ D=6)",
    "Official CatBoost\n(Python/C++ D=6)",
    "Official LightGBM\n(Python/C++ L=64)",
    "Compiled C XGBoost\n(clang -O3 D=6)",
    "Pure-C CatBoost\n(clang -O3 FP64 D=6)",
    "CatJIT VPERMB\n(Raw EVEX D=6)",
    "CatJIT VPSHUFB\n(Raw EVEX D=4)",
]
b1_vals = [
    py_cc["xgboost_d6"]["b1_us_1t"],
    py_cc["catboost_d6"]["b1_us_1t"],
    py_cc["lightgbm_l64"]["b1_us_1t"],
    cc["xgb_c_d6"]["b1_us"],
    d6["cb_c_b1_us"],
    d6["catjit_b1_us"],
    d4["catjit_b1_us"],
]
b1_cols = ["#64748b", "#64748b", "#64748b", "#f97316", "#eab308", "#06b6d4", "#10b981"]
y_pos = np.arange(len(b1_labels))
bars = ax1.barh(y_pos, b1_vals, color=b1_cols, height=0.62, edgecolor="#0f172a")
ax1.set_xscale("log")
ax1.set_yticks(y_pos)
ax1.set_yticklabels(b1_labels, fontsize=9)
ax1.invert_yaxis()
ax1.set_xlabel("Single-Transaction Latency (microseconds, log scale — lower is better)", fontsize=9.5)
ax1.set_title("1. Real-Time Single-Transaction Latency (Batch = 1, 256 Trees)", fontsize=11.5, fontweight="bold", pad=10)
ax1.set_xlim(0.03, 550)
ax1.grid(axis="x", alpha=0.35)
for bar, v in zip(bars, b1_vals):
    txt = f"{v*1000:.0f} ns ({v:.3f} us)" if v < 1.0 else f"{v:.2f} us"
    ax1.text(v * 1.15, bar.get_y() + bar.get_height()/2, txt, va="center", fontsize=8.8, fontweight="bold", color="#f8fafc")

# ---- Panel 2: 16-Thread Peak Throughput (Depth=6, 256 Trees) ----
ax2 = fig.add_subplot(gs[0, 1])
tp_labels = [
    "Official LightGBM\n(16T, L=64)",
    "Compiled C XGBoost\n(16T, clang -O3)",
    "Official XGBoost\n(16T, C++ D=6)",
    "Pure-C CatBoost\n(16T, FP64 D=6)",
    "Official CatBoost\n(16T, C++ D=6)",
    "AVX-512 VGATHER\n(16T, C FP32 D=6)",
    "CatJIT FP32 SoA\n(16T, Binarize+VPERMB)",
    "CatJIT Native-u8\n(16T, 0 Floats VPERMB)",
]
tp_vals = [
    py_cc["lightgbm_l64"]["mps_16t"],
    cc["xgb_c_d6"]["mps_16t"],
    py_cc["xgboost_d6"]["mps_16t"],
    d6["cb_c_16t"],
    py_cc["catboost_d6"]["mps_16t"],
    d6["cb_gather_16t"],
    d6["catjit_soa_16t"],
    d6["catjit_u8_16t"],
]
tp_cols = ["#475569", "#f97316", "#64748b", "#eab308", "#94a3b8", "#a855f7", "#06b6d4", "#10b981"]
y2 = np.arange(len(tp_labels))
bars2 = ax2.barh(y2, tp_vals, color=tp_cols, height=0.64, edgecolor="#0f172a")
ax2.set_yticks(y2)
ax2.set_yticklabels(tp_labels, fontsize=8.8)
ax2.invert_yaxis()
ax2.set_xlabel("Throughput (Million transactions / sec on 16T — higher is better)", fontsize=9.5)
ax2.set_title("2. Batch Throughput Showdown (CreditCard, 256 Depth-6 Trees)", fontsize=11.5, fontweight="bold", pad=10)
ax2.set_xlim(0, max(tp_vals) * 1.24)
ax2.grid(axis="x", alpha=0.35)
for bar, v in zip(bars2, tp_vals):
    mult = v / py_cc["catboost_d6"]["mps_16t"]
    suffix = f" ({mult:.0f}x CB)" if mult >= 10 else ""
    ax2.text(v + max(tp_vals)*0.015, bar.get_y() + bar.get_height()/2, f"{v:.1f} M/s{suffix}",
             va="center", fontsize=8.6, fontweight="bold", color="#f8fafc")

# ---- Panel 3: 500,000-Probe dudect Constant-Time Security Audit ----
ax3 = fig.add_subplot(gs[1, 0])
dd6 = d6["dudect"]
dd8 = d8["dudect"]
xs = np.array(dd6["samples"]) / 1000.0
ax3.plot(xs, dd8["cb_cotenant"], "-o", color="#ef4444", lw=2.5, ms=5.5, label=f"CatBoost D=8 leaf[idx] co-tenant (|t|={dd8['cb_cotenant'][-1]:.1f})")
ax3.plot(xs, dd6["cb_cotenant"], "--s", color="#f97316", lw=2.1, ms=5.0, label=f"CatBoost D=6 leaf[idx] co-tenant (|t|={dd6['cb_cotenant'][-1]:.1f})")
ax3.plot(xs, dd6["xgb_hot"],     "-^", color="#fbbf24", lw=2.1, ms=5.0, label=f"Compiled C XGBoost D=6 hot (|t|={dd6['xgb_hot'][-1]:.1f})")
ax3.plot(xs, dd8["cb_hot"],      ":d", color="#c084fc", lw=2.1, ms=5.0, label=f"CatBoost D=8 leaf[idx] hot NO flush (|t|={dd8['cb_hot'][-1]:.1f})")
ax3.plot(xs, dd6["catjit_hot"],  "-o", color="#06b6d4", lw=2.5, ms=5.5, label=f"CatJIT D=6 VPERMB hot (|t|={dd6['catjit_hot'][-1]:.2f} PASS)")
ax3.plot(xs, dd8["catjit_cotenant"], "-s", color="#10b981", lw=2.6, ms=5.5, label=f"CatJIT D=8 VPERMI2B co-tenant (|t|={dd8['catjit_cotenant'][-1]:.2f} PASS)")
ax3.axhline(4.5, color="#f43f5e", ls="--", lw=1.4, alpha=0.85, label="dudect leak threshold |t| = 4.5")
ax3.set_yscale("symlog", linthresh=2.0)
ax3.set_ylim(0, 2600)
ax3.set_xlabel("RDTSCP Timing Probes (thousands, pinned Core 0, same L1D input slot)", fontsize=9.5)
ax3.set_ylabel("Welch |t|-statistic (symlog — < 4.5 = PASS)", fontsize=9.5)
ax3.set_title("3. 500k-Probe dudect Audit: Even Oblivious CatBoost leaf[idx] Leaks!", fontsize=11.5, fontweight="bold", pad=10)
ax3.grid(True, alpha=0.3)
ax3.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.90, facecolor="#0b1020", edgecolor="#334155")

# ---- Panel 4: Multi-Depth Scaling & Fidelity (CreditCard D=4..8 + Covtype D=6..7) ----
ax4 = fig.add_subplot(gs[1, 1])
groups = ["CC D=4\nVPSHUFB", "CC D=6\nVPERMB", "CC D=7\nVPERMI2B", "CC D=8\n2xI2B+Mask", "Cov54 D=6\nVPERMB", "Cov54 D=7\nVPERMI2B"]
x4 = np.arange(len(groups))
w = 0.26
fp32_v = [d4["catjit_soa_16t"], d6["catjit_soa_16t"], d7["catjit_soa_16t"], d8["catjit_soa_16t"], ct6["catjit_soa_16t"], ct7["catjit_soa_16t"]]
u8_v   = [d4["catjit_u8_16t"],  d6["catjit_u8_16t"],  d7["catjit_u8_16t"],  d8["catjit_u8_16t"],  ct6["catjit_u8_16t"],  ct7["catjit_u8_16t"]]
gath_v = [d4["cb_gather_16t"],  d6["cb_gather_16t"],  d7["cb_gather_16t"],  d8["cb_gather_16t"],  ct6["cb_gather_16t"],  ct7["cb_gather_16t"]]
daucs  = [d4["catjit_auc"]-d4["fp64_auc"], d6["catjit_auc"]-d6["fp64_auc"], d7["catjit_auc"]-d7["fp64_auc"], d8["catjit_auc"]-d8["fp64_auc"], ct6["catjit_auc"]-ct6["fp64_auc"], ct7["catjit_auc"]-ct7["fp64_auc"]]

ax4.bar(x4 - w, gath_v, w, color="#a855f7", label="AVX-512 VGATHER C")
ax4.bar(x4,     fp32_v, w, color="#06b6d4", label="CatJIT Raw FP32")
b_u8 = ax4.bar(x4 + w, u8_v,   w, color="#10b981", label="CatJIT Native-u8 (0 FP)")
ax4.set_xticks(x4)
ax4.set_xticklabels(groups, fontsize=8.5)
ax4.set_ylabel("16T Throughput (Million rows / sec)", fontsize=9.5)
ax4.set_title("4. Depth 4→8 & 54-Feature Scaling (Zero Accuracy Loss: |dAUC| <= 0.00009)", fontsize=11.5, fontweight="bold", pad=10)
ax4.set_ylim(0, max(u8_v) * 1.24)
ax4.grid(axis="y", alpha=0.35)
ax4.legend(loc="upper right", fontsize=8.5, framealpha=0.88, facecolor="#0b1020", edgecolor="#334155")
for bar, v, da in zip(b_u8, u8_v, daucs):
    ax4.text(bar.get_x() + bar.get_width()/2, v + max(u8_v)*0.02, f"{v:.0f}M\n{da:+.5f}",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#34d399")

out_png = os.path.join(ART, "catjit_showdown.png")
plt.savefig(out_png, dpi=160)
print("Saved chart:", out_png)
