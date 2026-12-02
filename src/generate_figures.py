import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

RES_DIR = "results"
OUT = "paper/figs"
os.makedirs(OUT, exist_ok=True)
with open(f"{RES_DIR}/ieee_results.json") as f:
    R = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

NAVY = "#003B5C"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#475569"
PURPLE = "#6D28D9"

# ---------------------------------------------------------
# FIG 1: Closed-Loop Shift-Aware Embedded BMS Architecture
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 2.75))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.8)
ax.axis("off")

def box(x, y, w, h, title, body, fc="#F8FAFC", ec=NAVY, tc=NAVY, lw=1.2):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                                  facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.24, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=tc)
    ax.text(x + w/2, y + h/2 - 0.12, body, ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.25)

def arrow(x1, y1, x2, y2, color=SLATE, label="", lx=0, ly=0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color=color, lw=1.15))
    if label:
        ax.text((x1+x2)/2 + lx, (y1+y2)/2 + ly, label, fontsize=6.4, color=color, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

# Top row: Inference path on ESP32-S3
box(0.12, 2.25, 1.85, 1.32, "1. BMS Telemetry",
    "ADC (V_avg, V_min)\nINA219 (I_avg)\nDS18B20 (T_avg)\nDS3231 (dur, cyc)", fc="#EFF6FF", ec=NAVY)
box(2.35, 2.25, 2.15, 1.32, "2. Monotonic Tree Engine",
    "Flat C binary (45.9 KiB)\nDiscrete-time hazard:\nR(t,H)=1-prod(1-h_l)\n<1 ms in ESP32-S3 SRAM", fc="#F0FDFA", ec=TEAL, tc=TEAL)
box(4.88, 2.25, 2.20, 1.32, "3. Calibrator LUT",
    "Tier-1 isotonic/hist LUT\n(0.25 KiB in flash)\nECE & MCE verified\nParity <= 1.1e-6 vs Py", fc="#FFFBEB", ec=AMBER, tc="#92400E")
box(7.45, 2.25, 2.40, 1.32, "4. Dispatch & Safety Gate",
    "Commit iff P_fail(H) < tau\nAsymmetric cost (Cu:Cr)\nChampion-challenger:\n0.80 - SOH fallback", fc="#FEF2F2", ec=CRIMSON, tc=CRIMSON)

arrow(1.98, 2.91, 2.34, 2.91, NAVY)
arrow(4.51, 2.91, 4.87, 2.91, TEAL)
arrow(7.09, 2.91, 7.44, 2.91, AMBER)

# Bottom row: Closed-loop shift monitoring & OTA adaptation
box(0.12, 0.25, 2.75, 1.30, "5. Label-Free Shift Monitor",
    "Rolling window Wasserstein-1\ndrift on V_min & voltage window\nvs. training reference", fc="#F1F5F9", ec=SLATE, tc=SLATE)
box(3.35, 0.25, 3.15, 1.30, "6. 3-Zone Adaptation Policy",
    "Zone 1 (Safe): Hold frozen model\nZone 2 (Calib drift): Tier-1 LUT (0.25 KiB)\nZone 3 (Chem shift): Tier-2 Leaf Refit (7 KiB)", fc="#F5F3FF", ec=PURPLE, tc=PURPLE)
box(6.98, 0.25, 2.87, 1.30, "7. OTA / Field Update",
    "Collect n*(eps)=32-48 cycles\nPush delta over WiFi/REST\nZero firmware reflash\n85%-99% payload savings", fc="#ECFDF5", ec=TEAL, tc=TEAL)

arrow(1.05, 2.24, 1.05, 1.56, SLATE, "features", lx=0.38)
arrow(2.88, 0.90, 3.34, 0.90, PURPLE)
arrow(6.51, 0.90, 6.97, 0.90, TEAL)
# Feedback arrow from OTA up to Calibrator/Tree Engine
ax.annotate("", xy=(5.98, 2.24), xytext=(8.40, 1.56),
            arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color=TEAL, lw=1.1, ls="--",
                            connectionstyle="arc3,rad=0.12"))
ax.text(7.55, 1.88, "LUT / leaf delta", fontsize=6.5, color=TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))

plt.tight_layout(pad=0.2)
plt.savefig(f"{OUT}/fig1_architecture.pdf", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 2: Shift Degradation (with Clean S0) & Factorial Attribution
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
colors_h = {"10": NAVY, "20": TEAL, "30": AMBER, "50": CRIMSON}
x_sev = [0, 1, 2, 3, 4]
x_lbl = ["Clean", "S1", "S2", "S3", "S4"]

# Panel (a): ECE vs severity
for H in ["10", "20", "30", "50"]:
    sc = R["exp_a_operational_shift"]["shift_curves"][H]
    ys = [sc[str(s)]["ece_mean"] for s in x_sev]
    lo = [sc[str(s)]["ece_iqr"][0] for s in x_sev]
    hi = [sc[str(s)]["ece_iqr"][1] for s in x_sev]
    axes[0].plot(x_sev, ys, marker="o", ms=3.8, lw=1.5, color=colors_h[H], label=f"H={H}")
    axes[0].fill_between(x_sev, lo, hi, color=colors_h[H], alpha=0.10)
axes[0].set_xticks(x_sev); axes[0].set_xticklabels(x_lbl)
axes[0].set_ylabel("ECE (frozen calibrator)")
axes[0].set_xlabel("Shift severity")
axes[0].set_title("(a) Calibration degrades from S0")
axes[0].set_ylim(0.10, 0.45)
axes[0].legend(ncol=2, frameon=True, loc="upper left", fontsize=6.8)

# Panel (b): AUROC vs severity
for H in ["10", "20", "30", "50"]:
    sc = R["exp_a_operational_shift"]["shift_curves"][H]
    ys = [sc[str(s)]["auc_mean"] for s in x_sev]
    axes[1].plot(x_sev, ys, marker="s", ms=3.6, lw=1.5, color=colors_h[H], label=f"H={H}")
axes[1].set_xticks(x_sev); axes[1].set_xticklabels(x_lbl)
axes[1].set_ylabel("AUROC")
axes[1].set_xlabel("Shift severity")
axes[1].set_title("(b) Ranking remains stable")
axes[1].set_ylim(0.55, 0.92)

# Panel (c): 20-resplit Factorial Attribution (H=20, S4)
fac = R["exp_a_operational_shift"]["factorial_h20_s4"]
order = ["DoD", "Temp", "Rest", "DoD+Temp", "DoD+Rest", "Temp+Rest", "All"]
vals = [fac[k]["mean"] for k in order]
bar_cols = [CRIMSON if "DoD" in k or k == "All" else SLATE for k in order]
axes[2].bar(range(len(order)), vals, color=bar_cols, width=0.62, edgecolor="#1E293B", linewidth=0.5)
axes[2].axhline(0, color="black", lw=0.8)
axes[2].set_xticks(range(len(order)))
axes[2].set_xticklabels(order, rotation=32, ha="right", fontsize=6.8)
axes[2].set_ylabel(r"$\Delta$ECE vs. Clean (20 splits)")
axes[2].set_title("(c) Mechanism attribution (H=20, S4)")

plt.tight_layout(pad=0.6)
plt.savefig(f"{OUT}/fig2_shift_factorial.pdf", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 3: Sample-Complexity Acceptance Curves & Calibrator Comparison
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35))
N_vals = [8, 16, 24, 32, 48, 64, 81]

# Panel (a): Acceptance curves
for H in ["10", "20", "30", "50"]:
    p15 = [R["exp_a_operational_shift"]["sample_complexity"][H]["eps_0.15"]["probs"][str(n)] for n in N_vals]
    p10 = [R["exp_a_operational_shift"]["sample_complexity"][H]["eps_0.10"]["probs"][str(n)] for n in N_vals]
    axes[0].plot(N_vals, p15, marker="o", ms=3.5, lw=1.5, color=colors_h[H], label=f"H={H} ($\\epsilon$=0.15)")
    axes[0].plot(N_vals, p10, marker="^", ms=3.0, lw=1.1, ls="--", color=colors_h[H], alpha=0.65)
axes[0].axhline(0.90, color="black", ls=":", lw=1.1, label="0.90 target")
axes[0].set_xlabel("Labeled field cycles $N$")
axes[0].set_ylabel(r"$P(\mathrm{ECE} \leq \epsilon)$")
axes[0].set_title(r"(a) Acceptance curves (solid: $\epsilon$=0.15; dashed: 0.10)")
axes[0].set_ylim(0.0, 1.05)
axes[0].legend(ncol=2, loc="lower right", fontsize=6.6, frameon=True)

# Panel (b): Calibrator comparison at H=20
cal_c = R["exp_a_operational_shift"]["calibrator_curves_h20"]
cal_styles = {
    "isotonic": (NAVY, "o", "-", "Isotonic"),
    "histogram": (TEAL, "s", "-", "Histogram"),
    "platt": (AMBER, "^", "--", "Platt"),
    "beta": (PURPLE, "D", "-.", "Beta"),
    "temp": (CRIMSON, "v", ":", "Temperature"),
}
for cm, (col, mk, ls, lbl) in cal_styles.items():
    ys = [cal_c[cm][str(n)] for n in N_vals]
    axes[1].plot(N_vals, ys, marker=mk, ms=3.8, lw=1.5, ls=ls, color=col, label=lbl)
axes[1].axhline(0.15, color="black", ls=":", lw=1.0, label=r"$\epsilon=0.15$")
axes[1].set_xlabel("Labeled field cycles $N$")
axes[1].set_ylabel("Mean shifted ECE ($H=20$)")
axes[1].set_title("(b) Recalibrator efficiency across label budgets")
axes[1].set_ylim(0.04, 0.28)
axes[1].legend(ncol=2, loc="upper right", fontsize=6.8, frameon=True)

plt.tight_layout(pad=0.6)
plt.savefig(f"{OUT}/fig3_acceptance_calibrators.pdf", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 4: Calibration-Recovery Phase Map (H=20)
# ---------------------------------------------------------
pm = R["exp_a_operational_shift"]["phase_map_h20"]
sevs = ["1", "2", "3", "4"]
w_vals = [pm["sev_wasserstein"][s] for s in sevs]
mat = np.array([pm["prob_matrix"][s] for s in sevs]).T  # shape (len(N), 4)

fig, ax = plt.subplots(figsize=(3.65, 2.75))
im = ax.imshow(mat, origin="lower", aspect="auto", cmap="YlGn", vmin=0.35, vmax=1.0)
ax.set_xticks(range(4))
ax.set_xticklabels([f"S{s}\n(W={w:.2f})" for s, w in zip(sevs, w_vals)], fontsize=7.2)
ax.set_yticks(range(len(N_vals)))
ax.set_yticklabels([str(n) for n in N_vals], fontsize=7.5)
ax.set_xlabel("Measured shift severity (norm. Wasserstein-1)")
ax.set_ylabel("Field label budget $N$")
ax.set_title("Calibration-recovery phase map ($H=20, \\epsilon=0.15$)")

# Annotate cells
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        txt_col = "white" if val > 0.78 else "#0F172A"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.7, color=txt_col, fontweight="bold")

# Mark n*=32 acceptance line
idx_32 = N_vals.index(32)
ax.axhline(idx_32 - 0.5, color=CRIMSON, ls="--", lw=1.4)
ax.set_title("Calibration-recovery phase map ($H=20, \epsilon=0.15$; dashed: $n^*=32$)", fontsize=8.0)

cbar = plt.colorbar(im, ax=ax, pad=0.03)
cbar.set_label(r"$P(\mathrm{ECE} \leq 0.15)$", fontsize=7.5)
plt.tight_layout(pad=0.3)
plt.savefig(f"{OUT}/fig4_phase_map.pdf", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 5: Cross-Chemistry Shortcut-Free Adaptation (Tier-1 vs Tier-2 vs Full)
# ---------------------------------------------------------
exp_b = R["exp_b_cross_chemistry"]
cohorts = list(exp_b.keys())
n_ad = [0, 16, 32, 64, 128]

fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.85), sharex=True)
axes = axes.flatten()

for idx, cname in enumerate(cohorts):
    ax = axes[idx]
    cd = exp_b[cname]
    fr_auc = [cd["0"]["frozen"]["auc"]] * len(n_ad)
    t1_auc = [cd["0"]["frozen"]["auc"]] + [cd[str(n)]["tier1_recal"]["auc"] for n in n_ad[1:]]
    t2_auc = [cd["0"]["tier2_leaf"]["auc"]] + [cd[str(n)]["tier2_leaf"]["auc"] for n in n_ad[1:]]
    ft_auc = [cd[str(n)]["full_retrain"]["auc"] for n in n_ad[1:]]
    
    ax.plot(n_ad, fr_auc, ls=":", color=SLATE, lw=1.3, label="Frozen LCO ($N=0$)")
    ax.plot(n_ad, t1_auc, marker="s", ms=3.8, ls="--", color=AMBER, lw=1.4, label="Tier-1 LUT (0.25 KiB)")
    ax.plot(n_ad, t2_auc, marker="o", ms=4.2, ls="-", color=TEAL, lw=1.8, label="Tier-2 Leaf Refit (7.0 KiB)")
    ax.plot(n_ad[1:], ft_auc, marker="^", ms=3.8, ls="-.", color=CRIMSON, lw=1.3, label="Full Retrain (45.9 KiB)")
    
    # Secondary y-axis for Tier-2 ECE drop annotation
    ece0 = cd["0"]["frozen"]["ece"]
    ece64 = cd["64"]["tier2_leaf"]["ece"]
    ax.text(0.97, 0.06, f"ECE: {ece0:.2f} -> {ece64:.2f}\n(Tier-2 @ N=64)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec=TEAL, lw=0.6))
    ax.set_title(cname, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.45, 1.03)
    if idx % 2 == 0:
        ax.set_ylabel("AUROC (No-SOH)")
    if idx >= 2:
        ax.set_xlabel("Target-chemistry labeled cycles $N$")
    if idx == 0:
        ax.legend(loc="lower left", fontsize=6.4, frameon=True)

plt.tight_layout(pad=0.6)
plt.savefig(f"{OUT}/fig5_cross_chem_adaptation.pdf", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 6: Embedded ESP32-S3 Compression Pareto & OTA Payload Comparison
# ---------------------------------------------------------
pareto = R["exp_c_embedded_pareto"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35))

depth_cols = {2: TEAL, 3: NAVY, 4: CRIMSON}
depth_mks = {2: "o", 3: "s", 4: "^"}
for d in [2, 3, 4]:
    sub = [p for p in pareto if p["depth"] == d]
    xs = [p["binary_kb"] for p in sub]
    ys = [p["ece_32"] for p in sub]
    axes[0].plot(xs, ys, marker=depth_mks[d], ms=4.5, lw=1.5, color=depth_cols[d], label=f"max_depth={d}")
# Highlight sweet spot (depth=2, 100 trees -> 9.39 KiB, ECE=0.092)
sweet = [p for p in pareto if p["depth"] == 2 and p["n_trees"] == 100][0]
axes[0].annotate("BMS Sweet Spot\n(9.4 KiB, ECE=0.092)",
                 xy=(sweet["binary_kb"], sweet["ece_32"]),
                 xytext=(20, 0.084),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
                 fontsize=6.8, fontweight="bold", color=TEAL,
                 bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=TEAL, lw=0.6))
axes[0].set_xlabel("SRAM binary footprint (KiB)")
axes[0].set_ylabel("Recalibrated ECE ($N=32$, S4)")
axes[0].set_title("(a) Footprint vs. calibration Pareto")
axes[0].set_ylim(0.080, 0.146)
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7.0, frameon=True)

# Panel (b): Exact OTA Patch Sizes (log scale)
labels_ota = ["Full 3-Model\ntrees.bin", "Full XGBoost\nSwap", "Tier-2 Leaf\nDelta Patch", "Tier-1 Recal\nLUT (32-pt)"]
sizes_kb = [372378/1024.0, 47022/1024.0, 7144/1024.0, 256/1024.0]
bar_c = [SLATE, CRIMSON, NAVY, TEAL]
bars = axes[1].bar(range(len(labels_ota)), sizes_kb, color=bar_c, width=0.55, edgecolor="#1E293B", linewidth=0.6)
axes[1].set_yscale("log")
axes[1].set_ylim(0.1, 1200)
axes[1].set_xticks(range(len(labels_ota)))
axes[1].set_xticklabels(labels_ota, fontsize=7.2)
axes[1].set_ylabel("OTA payload size (KiB, log)")
axes[1].set_title("(b) Exact ESP32-S3 OTA update footprint")
for b, val in zip(bars, sizes_kb):
    axes[1].text(b.get_x() + b.get_width()/2, val * 1.25, f"{val:.2f} KiB",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")

plt.tight_layout(pad=0.6)
plt.savefig(f"{OUT}/fig6_embedded_pareto.pdf", bbox_inches="tight")
plt.close()

print("All 6 vector PDF figures generated successfully!")
