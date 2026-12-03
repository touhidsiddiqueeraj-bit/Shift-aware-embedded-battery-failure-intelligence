# Shift-Aware Embedded Battery Failure Intelligence

[![Target Venue](https://img.shields.io/badge/Target-IEEE%20Access-003B5C.svg)](paper/IEEE_Access_Shift_Aware_Embedded_BMS.pdf)
[![Benchmark](https://img.shields.io/badge/Benchmark-246%20Cells%20%7C%204%20Chemistries-0F766E.svg)](#datasets-and-data-hygiene)
[![Hardware](https://img.shields.io/badge/MCU-ESP32--S3%20(%3C1%20ms)-B91C1C.svg)](#embedded-esp32-s3-implementation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

**Full Manuscript (15 pages, 66 verified references):** [`paper/IEEE_Access_Shift_Aware_Embedded_BMS.pdf`](paper/IEEE_Access_Shift_Aware_Embedded_BMS.pdf)  
**Plain-Language Presentation (13 slides):** [`docs/Shift_Aware_Embedded_BMS_Presentation.pptx`](docs/Shift_Aware_Embedded_BMS_Presentation.pptx)  
**Zero-Knowledge Beginner Primer (22 pages):** [`docs/Battery_Failure_Intelligence_Primer.pdf`](docs/Battery_Failure_Intelligence_Primer.pdf)

---

## Executive Summary

Battery management systems (BMS) that commit lithium-ion cells to grid ancillary services or electric-vehicle duty require **calibrated failure probabilities**, not merely high laboratory ranking accuracy. When field operation introduces partial depth of discharge (DoD), temperature noise, and irregular rest intervals, predicted probabilities lose decision-grade meaning even while risk ranking remains usable. Conversely, when a deployed model encounters a new cathode chemistry or laboratory protocol without state-of-health (SOH) shortcuts, ranking itself collapses and post-hoc recalibration alone becomes insufficient.

This repository provides the complete audited manuscript, reproducible Python pipeline, verified results JSON, vector figures, beginner primer, presentation deck, and production **ESP32-S3** C/Arduino firmware for a unified, shift-aware reliability framework built around a single monotonic discrete-time gradient-boosted hazard engine.

<p align="center">
  <img src="docs/images/fig1_architecture.png" alt="Closed-Loop Shift-Aware Embedded BMS Architecture" width="95%">
</p>

*Figure 1: Closed-loop shift-aware embedded BMS architecture. Standard telemetry feeds a monotonic flat-C tree engine (`<1 ms` in ESP32-S3 SRAM) and a Tier-1 calibrator lookup table (`0.25 KiB`). A label-free rolling Wasserstein-1 monitor triggers Tier-1 recalibration (`32–48` cycles), Tier-2 topology-frozen leaf-weight refitting (`6.98 KiB`), or deterministic `0.80 - SOH` safety fallback without reflashing base firmware.*

---

## Key Contributions & Headline Metrics

| Dimension | Verified Result | Engineering Impact |
| :--- | :--- | :--- |
| **Unified Multi-Chemistry Benchmark** | **246 physical cells**, 8 cohorts, 4 chemistries (LCO, LFP, NMC, NCA), **234,597 cycles** | Strict physical-battery grouping and shortcut-free (no-SOH) evaluation |
| **Monotonic Hazard Backbone** | **0.0%** cross-horizon violations (down from **32.3%–95.8%**) | Single discrete-time survival product $R(t,H)=1-\prod_{\ell=1}^H(1-\hat{h}_\ell(t))$ |
| **Operational Recalibration Budget** | **$n^*(0.15) = 32\text{--}48$ cycles** (90% confidence, 19/20 resplits) | Isotonic recalibration cuts shifted ECE to **0.084** and beats domain randomization |
| **Asymmetric Dispatch Value (20:1)** | Expected cost **1.276 $\to$ 1.093** (below 1.181 clean baseline) | Cuts unsafe commitments from 0.015 to **0.007** using 32 field labels |
| **Shortcut-Free LCO $\to$ LFP Transfer** | AUROC **0.682 $\to$ 0.800** ($N=32$); ECE **0.666 $\to$ 0.020** ($N=64$) | Tier-2 leaf-weight refit + voltage alignment beats full retraining (0.500 AUROC) |
| **ESP32-S3 Inference & Parity** | **$<1$ ms** SRAM (~200 $\mu$s PSRAM), **$\le 1.1\times 10^{-6}$** Python parity | Zero dynamic allocation via 14-byte packed `treenode_t` flat binary (`45.92 KiB`) |
| **Over-the-Air (OTA) Payload Savings** | **0.25 KiB** (Tier-1, **99.5%** smaller) / **6.98 KiB** (Tier-2, **84.8%** smaller) | Shallow `depth=2, 100-tree` Pareto sweet spot uses **9.39 KiB** (0.092 ECE) |

---

## Datasets and Data Hygiene

All experiments enforce three strict anti-leakage controls: (1) NASA Ames is grouped by its **33 physically distinct 18650 batteries** rather than 37 sub-campaign IDs, (2) Oxford Kokam 740 mAh pouch cells (3.66–3.75 V) are labeled **LCO-class** rather than LFP, and (3) 60 of 75 Battery Archive cells are admitted under pre-registered quality criteria.

| Cohort | Chemistry | Physical Cells | Cleaned Cycles | Role in Study |
| :--- | :---: | :---: | :---: | :--- |
| NASA Ames 18650 | LCO | 33 | 1,028 | Operational shift & LCO training source |
| CALCE CX2 | LCO | 7 | 8,733 | Pooled LCO training source |
| Oxford Degradation | LCO-class | 5 | 320 | Same-chemistry cross-laboratory control |
| MIT–Stanford Severson | LFP | 141 | 117,729 | Primary cross-chemistry transfer target |
| HNEI (Battery Archive) | NMC/LCO | 15 | 15,685 | Single-condition cross-chemistry target |
| SNL NCA (Battery Archive) | NCA | 18 | 11,812 | Cross-chemistry & leave-condition-out shift |
| SNL NMC (Battery Archive) | NMC | 6 | 2,997 | Cross-chemistry & leave-condition-out shift |
| SNL LFP (Battery Archive) | LFP | 21 | 76,293 | Censored cross-chemistry target |
| **Total** | **4 Chemistries** | **246** | **234,597** | **Unified leakage-free benchmark** |

### Per-Cycle BMS Telemetry Features

| Symbol | Feature Name | Physical Meaning | Included in No-SOH Transfer? |
| :--- | :--- | :--- | :---: |
| $t$ | `cycle` | Cumulative discharge cycle index | Yes |
| $\bar{V}_t$ | `avg_voltage` | Mean terminal discharge voltage (V) | Yes |
| $V_{\min,t}$ | `min_voltage` | Minimum discharge voltage (V) | Yes |
| $\bar{I}_t$ | `avg_current` | Mean discharge current (A) | Yes |
| $\bar{T}_t$ | `avg_temp` | Mean cell surface temperature ($^\circ$C) | Operational study only |
| $\text{dur}_t$ | `duration` | Discharge step duration (s) | Operational study only |
| $\text{SOH}_t$ | `SOH` | Normalized capacity ratio $Q_t / Q_0$ | Operational study only |

---

## Operational Shift & Recalibration Sample Complexity

Across 20 physical-battery 80/20 resplits on NASA Ames cells, a seven-mechanism factorial ablation at $H=20$ (severity S4) traces essentially all positive calibration degradation to **partial depth-of-discharge truncation** ($\Delta\text{ECE}=+0.0279$), whereas temperature noise ($-0.0038$) and rest irregularity ($-0.0024$) alone leave calibration intact.

<p align="center">
  <img src="docs/images/fig2_shift_factorial.png" alt="Operational Shift Degradation and Factorial Attribution" width="95%">
</p>

Defining sample complexity $n^*(\epsilon)$ as the smallest field-label budget reaching $\text{ECE} \le \epsilon$ with 90\% confidence, target-domain isotonic recalibration reaches $\epsilon=0.15$ within **32–48 cycles** across every horizon (`19/20` resplits) and remains invariant at 32 cycles across all five failure-cutoff variants.

<p align="center">
  <img src="docs/images/fig3_acceptance_calibrators.png" alt="Sample-Complexity Acceptance Curves and Calibrator Efficiency" width="95%">
</p>

Because an onboard BMS cannot compute ECE before ground-truth failure labels arrive, normalized **Wasserstein-1 feature distance** serves as a label-free trigger mapped directly onto field label budget $N$:

<p align="center">
  <img src="docs/images/fig4_phase_map.png" alt="Calibration-Recovery Phase Map" width="52%">
</p>

### Paired Domain Randomization & Multi-Ratio Dispatch Value ($H=20$, S4, 20 Resplits)

| Metric / Safety Ratio | Clean Baseline | Shifted (S4) | After $N=32$ Recalibration | Clean + Recal |
| :--- | :---: | :---: | :---: | :---: |
| Frozen Model ECE (OOF) | 0.252 | 0.265 | **0.084** | --- |
| Domain Randomization ECE (OOF) | --- | 0.238 | **0.077** | --- |
| 5:1 Dispatch Cost (Unsafe Rate) | 1.158 (0.050) | 1.052 (0.022) | **0.989** (0.011) | 0.921 |
| 10:1 Dispatch Cost (Unsafe Rate) | 1.164 (0.019) | 1.134 (0.017) | **1.029** (0.007) | 0.979 |
| 20:1 Dispatch Cost (Unsafe Rate) | 1.181 (0.010) | 1.276 (0.015) | **1.093** (0.007) | 1.044 |

---

## Shortcut-Free Cross-Chemistry Adaptation (Tier-1 vs. Tier-2)

When a model trained on LCO batteries (NASA + CALCE, **no SOH**) faces an unseen flat-plateau LFP fleet (141 Severson cells), frozen transfer suffers weak ranking (0.682 AUROC) and severe miscalibration (0.666 ECE), while full retraining from scratch collapses to chance (0.500 AUROC) due to sparse failure positives. Our firmware-native **Tier-2 adaptation** (percentile voltage-window alignment + $L_2$-shrunk leaf-weight refitting on frozen tree splits) boosts LFP AUROC to **0.800** at $N=32$ and reaches **0.798 AUROC / 0.020 ECE / 0.204 cost** at $N=64$.

<p align="center">
  <img src="docs/images/fig5_cross_chem_adaptation.png" alt="Shortcut-Free Cross-Chemistry Transfer" width="95%">
</p>

| Target Cohort (No-SOH, $H=20$) | Frozen ($N=0$) | Tier-1 LUT ($N=32$) | Tier-2 Leaf ($N=32$) | Tier-2 Leaf ($N=64$) | Full Retrain ($N=64$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Severson LFP (141 cells)** | 0.682 / 0.666 / 0.862 | 0.676 / 0.026 / 0.332 | **0.800** / 0.146 / 0.695 | **0.798 / 0.020 / 0.204** | 0.500 / 0.010 / 0.262 |
| **SNL NCA (18 cells)** | 0.858 / 0.204 / 0.874 | **0.855 / 0.096 / 0.712** | 0.788 / 0.217 / 0.824 | 0.800 / 0.151 / 0.813 | 0.916 / 0.149 / 0.964 |
| **SNL NMC (6 cells)** | 0.631 / 0.322 / 0.950 | 0.617 / 0.335 / 1.206 | 0.692 / 0.225 / 0.980 | **0.710** / 0.225 / 0.992 | 0.698 / 0.165 / 1.000 |
| **HNEI NMC/LCO (15 cells)** | 0.973 / 0.171 / 1.000 | 0.972 / **0.034** / 0.899 | 0.972 / 0.058 / 0.873 | **0.980** / 0.039 / **0.814** | 0.893 / 0.154 / 1.000 |

*(Cells report `AUROC / ECE / 10:1 Dispatch Cost`.)*

### Closed-Loop Three-Zone Operating Policy

| Zone | Label-Free Drift Trigger | On-Device / OTA Action | Target Labels $N$ | OTA Payload |
| :--- | :---: | :--- | :---: | :---: |
| **Zone 1 (Hold)** | $W_t < \delta_1$ | Run frozen model + shipped LUT; commit iff $\hat{p}_t < \tau^*$ | 0 | 0 KiB |
| **Zone 2 (Calib. Drift)** | $\delta_1 \le W_t < \delta_2$ | Fit Tier-1 isotonic LUT; verify ECE & MCE; push compact LUT | 32–48 | **0.25 KiB** |
| **Zone 3 (Chem. Shift)** | $W_t \ge \delta_2$ | Engage `0.80 - SOH` fallback; align voltage window & refit leaves | 32–64 | **6.98 KiB** |

---

## Embedded ESP32-S3 Implementation

Both the production ESP-IDF C firmware (`firmware/esp32_firmware/`) and the single-sketch Arduino dashboard (`firmware/arduino_firmware/`) execute the same hand-written zero-allocation C tree engine (`tree_engine.c`) using packed **14-byte `treenode_t`** records (`int16 feature_idx`, `float threshold`, `int16 left_child`, `int16 right_child`, `float leaf_value`).

<p align="center">
  <img src="docs/images/fig6_embedded_pareto.png" alt="Embedded ESP32-S3 Resource and OTA Characterization" width="95%">
</p>

### Hardware Wiring & Binary Footprint

| Peripheral / Component | Bus / Pin | Specification / Exact Footprint |
| :--- | :--- | :--- |
| **Controller** | Dual-core 240 MHz | ESP32-S3 (~$12 BOM), 8 MB octal PSRAM, 16 MB flash |
| **Voltage Divider** | ADC (`GPIO1`) | 3:1 divider for terminal discharge voltage |
| **Current Sensor** | I2C (`GPIO8/9`) | `INA219` bi-directional current monitor |
| **Temperature Probe** | RMT OneWire (`GPIO10`) | `DS18B20` driven via hardware RMT to avoid FreeRTOS jitter |
| **Real-Time Clock** | I2C (`GPIO8/9`) | `DS3231` cycle duration and timestamping |
| **Full `trees.bin`** | PSRAM (`<5%`) | `372,378 B` (`363.65 KiB`), 900 trees, 26,336 nodes |
| **XGBoost (300 trees)** | Internal SRAM | `47,022 B` (`45.92 KiB`), 3,272 nodes, 1,786 leaves; `<1 ms` SRAM (`<=1.1e-6` parity) |
| **Tier-2 Leaf Patch** | OTA Delta | `7,144 B` (**6.98 KiB**, **84.8%** smaller than XGBoost swap) |
| **Tier-1 Recal LUT** | OTA Delta | `256 B` (**0.25 KiB**, **99.5%** smaller than XGBoost swap) |
| **Pareto Sweet Spot** | Internal SRAM | `max_depth=2, 100 trees` = **9.39 KiB** (`1.48 KiB` leaf patch, **0.092 ECE**) |

---

## Repository Structure

```text
├── README.md                                          # Visual overview & full documentation
├── REPRODUCTION.md                                    # Step-by-step experiment & build guide
├── requirements.txt                                   # Python dependencies
├── paper/
│   ├── IEEE_Access_Shift_Aware_Embedded_BMS.pdf       # Audited 15-page IEEE Access PDF
│   ├── ieee_access_bms_v2.tex                         # Overleaf-ready LaTeX source (66 refs)
│   └── figs/                                          # 6 publication-grade vector PDF figures
├── docs/
│   ├── Battery_Failure_Intelligence_Primer.pdf        # 22-page zero-knowledge beginner primer
│   ├── Shift_Aware_Embedded_BMS_Presentation.pptx     # 13-slide plain-language presentation
│   └── images/                                        # 200-DPI PNG previews for GitHub README
├── src/
│   ├── run_ieee_access_experiments.py                 # Unified Exp A (shift), B (cross-chem), C (Pareto)
│   └── generate_figures.py                            # Regenerates all 6 vector PDF figures
├── results/
│   └── ieee_results.json                              # Verified JSON outputs backing every table/figure
└── firmware/
    ├── esp32_firmware/                                # ESP-IDF C firmware + trees.bin
    └── arduino_firmware/                              # Single-sketch Arduino dashboard + bench.ino
```

---

## Quick Reproduction

See [`REPRODUCTION.md`](REPRODUCTION.md) for complete dataset setup and firmware flashing instructions.

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Regenerate all 6 vector figures from results/ieee_results.json
python3 src/generate_figures.py

# 3. Compile the 15-page IEEE Access manuscript
cd paper && pdflatex ieee_access_bms_v2.tex && pdflatex ieee_access_bms_v2.tex
```

## Precursor & Companion Repositories

- **Validity Precursor (Accepted at IEEE ICCIT 2026):** [`Multi-Horizon-Hazard-Models-for-Battery-Failure-Prediction`](https://github.com/touhidsiddiqueeraj-bit/Multi-Horizon-Hazard-Models-for-Battery-Failure-Prediction)
- **Operational Shift Precursor:** [`Robustness-of-Multihorizon-Battery-Failure-Intelligence`](https://github.com/touhidsiddiqueeraj-bit/Robustness-of-Multihorizon-Battery-Failure-Intelligence)
