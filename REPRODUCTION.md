# Reproduction and Build Guide

This guide documents how to reproduce all experiments, figures, the compiled 15-page IEEE Access PDF, and the ESP32-S3 firmware benchmarks.

## 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Dataset Preparation

Download the cleaned cohort CSVs (`nasa_clean_filtered.csv`, `calce_clean.csv`, `severson_clean.csv`, `ba_clean.csv`) from the companion data repository:
- `https://github.com/touhidsiddiqueeraj-bit/Multi-Horizon-Hazard-Models-for-Battery-Failure-Prediction` (folder `data/`)

Place them in a local `data/` directory at the repository root.

## 3. Running All Experiments

```bash
python3 src/run_ieee_access_experiments.py --data-dir data --out-dir results
```

This script runs three self-contained experimental suites and writes `results/ieee_results.json`:
- **Experiment A (Operational Shift & Recalibration):** 20 physical-battery 80/20 resplits on NASA Ames (33 distinct physical batteries), clean baseline, S1–S4 coupled shift curves, 7-mechanism factorial ablation at $H=20$, sample-complexity sweep $N \in \{8,16,24,32,48,64,81\}$ across five calibrators, 5-endpoint robustness check, 6-arm paired Domain Randomization comparison, and 5:1 / 10:1 / 20:1 dispatch-cost simulation.
- **Experiment B (Shortcut-Free Cross-Chemistry Adaptation):** Pooled ALL-LCO (NASA + CALCE, 4 common sensor features without SOH) transferred to Severson LFP (141 cells), SNL NCA (18 cells), SNL NMC (6 cells), and HNEI NMC/LCO (15 cells), comparing Frozen ($N=0$), Tier-1 LUT, Tier-2 topology-frozen leaf-weight refit + voltage-window alignment, and Full Target Retraining.
- **Experiment C (Embedded Compression Pareto):** 15-configuration sweep across `max_depth` $\in \{2,3,4\}$ and `n_trees` $\in \{25,50,100,200,300\}$, computing exact `treenode_t` binary and leaf-patch footprints alongside shifted AUROC, ECE ($N=32$), and 10:1 dispatch cost.

## 4. Regenerating Vector Figures

```bash
python3 src/generate_figures.py
```

Outputs `paper/figs/fig1_architecture.pdf` through `paper/figs/fig6_embedded_pareto.pdf`.

## 5. Compiling the Manuscript

```bash
cd paper
pdflatex -interaction=nonstopmode ieee_access_bms_v2.tex
pdflatex -interaction=nonstopmode ieee_access_bms_v2.tex
```

The manuscript uses only standard TeX Live packages (`mathptmx`, `amsmath`, `amssymb`, `booktabs`, `tabularx`, `graphicx`, `hyperref`, `xcolor`, `microtype`, `caption`, `fancyhdr`, `cite`) and compiles cleanly on both local TeX Live and Overleaf with zero errors or overfull boxes.

## 6. ESP32-S3 Firmware

- **ESP-IDF C firmware:** `firmware/esp32_firmware/` (uses `trees.bin`, 372,378 bytes).
- **Arduino dashboard & latency benchmark:** `firmware/arduino_firmware/` (`src/battery_predictor.ino` and `bench/bench.ino`).
- See `firmware/arduino_firmware/README.md` for PlatformIO build and upload commands (`pio run -t upload`).
