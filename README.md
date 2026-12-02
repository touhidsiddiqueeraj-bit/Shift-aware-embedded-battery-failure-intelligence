# Shift-Aware Embedded Battery Failure Intelligence

**Manuscript:** *Shift-Aware Embedded Battery Failure Intelligence: Sample-Efficient Recalibration, Lightweight Cross-Chemistry Adaptation, and Real-Time ESP32-S3 Deployment* (Prepared for **IEEE Access**, 15 pages, 66 verified references).

---

## Overview

Battery management systems (BMS) that commit cells to grid or electric-vehicle duty require calibrated failure probabilities, not just high laboratory ranking accuracy. This repository contains the complete manuscript, vector figures, reproducible experiment pipeline, verified JSON outputs, and ESP32-S3 embedded C/Arduino firmware for a unified, shift-aware battery reliability framework evaluated across **246 physically distinct cells**, **8 public cohorts**, and **4 cathode chemistries** (LCO, LFP, NMC, NCA; 234,597 cycle records).

### Key Technical Highlights

1. **Monotonic Discrete-Time Hazard Backbone:** Replaces independent fixed-horizon classifiers (which violate cumulative risk monotonicity on 32.3%–95.8% of records) with a discrete-time survival-product formulation guaranteeing **0.0% monotonicity violations**.
2. **Operational Shift Sample Complexity ($n^*(\epsilon)$):** Across 20 strict physical-battery resplits on NASA Ames LCO cells (33 distinct physical batteries), a seven-mechanism factorial ablation attributes operational calibration collapse to partial depth-of-discharge truncation ($\Delta\text{ECE}=+0.0279$ vs. $-0.0038$ for temperature and $-0.0024$ for rest). Target-domain isotonic recalibration reaches $\epsilon=0.15$ at 90% confidence in **32–48 labeled field cycles**, outperforms standalone domain-randomized retraining, and lowers high-consequence (20:1) dispatch cost from 1.276 under shift to **1.093** (below the 1.181 clean baseline).
3. **Firmware-Native Two-Tier Cross-Chemistry Adaptation (Shortcut-Free, No SOH):**
   - **Tier-1 Recalibration LUT (0.25 KiB OTA):** Repairs calibration drift when ranking survives (e.g., partial DoD or SNL NCA where AUROC remains 0.858 and ECE drops from 0.204 to 0.096 at $N=32$).
   - **Tier-2 Topology-Frozen Leaf-Weight Refit + Voltage-Window Alignment (6.98 KiB OTA):** When LCO $\to$ LFP transfer collapses zero-shot ranking on 141 Severson cells (AUROC 0.682, ECE 0.666), Tier-2 raises AUROC to **0.800** at $N=32$ and reaches **0.798 AUROC / 0.020 ECE / 0.204 dispatch cost** at $N=64$, whereas full target retraining collapses to 0.500 AUROC.
4. **Embedded ESP32-S3 Deployment & Compression Pareto:** A flat C binary (`trees.bin`, 372,378 B across three ensembles; 45.92 KiB for XGBoost) executes in **<1 ms** in internal SRAM with $\le 1.1\times 10^{-6}$ parity against Python `predict_proba()`. Tier-1 and Tier-2 reduce OTA payloads by **99.5%** and **84.8%**, respectively, and a shallow `depth=2, 100-tree` Pareto sweet spot occupies **9.39 KiB** with lower shifted ECE (0.092) than deeper 47.4 KiB ensembles (0.121).

---

## Repository Structure

```text
├── README.md                                        # Project overview and headline metrics
├── REPRODUCTION.md                                  # End-to-end reproduction & build guide
├── requirements.txt                                 # Python package dependencies
├── paper/
│   ├── ieee_access_bms_v2.tex                       # Audited 15-page IEEE Access LaTeX source
│   ├── IEEE_Access_Shift_Aware_Embedded_BMS.pdf     # Compiled 15-page manuscript PDF
│   └── figs/                                        # 6 publication-grade vector PDF figures
│       ├── fig1_architecture.pdf
│       ├── fig2_shift_factorial.pdf
│       ├── fig3_acceptance_calibrators.pdf
│       ├── fig4_phase_map.pdf
│       ├── fig5_cross_chem_adaptation.pdf
│       └── fig6_embedded_pareto.pdf
├── src/
│   ├── run_ieee_access_experiments.py               # Unified Exp A (shift), Exp B (cross-chem), Exp C (Pareto)
│   └── generate_figures.py                          # Reproduces all 6 figures from results/ieee_results.json
├── results/
│   └── ieee_results.json                            # Verified JSON results backing every table and figure
└── firmware/
    ├── esp32_firmware/                              # Production ESP-IDF C firmware + trees.bin
    └── arduino_firmware/                            # Single-sketch Arduino dashboard + bench.ino
```

---

## Quick Start

See [`REPRODUCTION.md`](./REPRODUCTION.md) for full instructions on reproducing experiments, regenerating figures, compiling the LaTeX manuscript, and flashing the ESP32-S3 firmware.

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Regenerate all 6 vector PDF figures from verified results
python3 src/generate_figures.py

# 3. Compile the 15-page IEEE Access manuscript
cd paper && pdflatex ieee_access_bms_v2.tex && pdflatex ieee_access_bms_v2.tex
```

---

## Companion & Precursor Repositories

- **Validity Precursor (Accepted at IEEE ICCIT 2026):** [`Multi-Horizon-Hazard-Models-for-Battery-Failure-Prediction`](https://github.com/touhidsiddiqueeraj-bit/Multi-Horizon-Hazard-Models-for-Battery-Failure-Prediction) (source of cleaned multi-chemistry CSVs, Battery Archive pre-registered logs, and ESP32-S3 firmware).
- **Operational Shift Precursor:** [`Robustness-of-Multihorizon-Battery-Failure-Intelligence`](https://github.com/touhidsiddiqueeraj-bit/Robustness-of-Multihorizon-Battery-Failure-Intelligence).
