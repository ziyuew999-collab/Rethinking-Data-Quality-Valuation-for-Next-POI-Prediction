# Rethinking Data Quality Valuation for Next-POI Prediction (AC-STIG)

Official implementation of **AC-STIG** (*Anchor-Conditioned and Spatiotemporal Information Gain*) and the four preprocessed real-world POI check-in datasets used in our paper:

> **Rethinking Data Quality Valuation for Next-POI Prediction**

## Overview

AC-STIG is a unified, training-free framework for evaluating the data quality of heterogeneous POI datasets prior to downstream model training. It combines:

1. **Anchor-Based Sequential Informativeness ($v^{\mathrm{seq}}$)**: Captures cross-trajectory recurring mobility regularities via the median user-level anchor coverage ($\eta_N = 3$, $\eta_T = 2$).
2. **Contextual Spatiotemporal Informativeness ($v^{\mathrm{ctx}}$)**: Discretizes heterogeneous POI attributes (category `C`, geography `G`, hourly visitation `H`, and coarse time-of-day interval `I`) into joint labels and combines feature-count-penalized static POI entropy reduction ($R_{\mathrm{poi}}$) with dynamic next-POI transition entropy reduction ($R_{\mathrm{next}}$):
   $$v = \lambda\, v^{\mathrm{seq}} + (1 - \lambda)\, R_{\mathrm{poi}}(D, F)\, R_{\mathrm{next}}(D, F), \quad \lambda = 0.65.$$

## Repository Structure

```text
.
├── ac_stig.py             # Core DataFrame-based AC-STIG implementation
├── evaluate_ac_stig.py    # End-to-end evaluation script across all four datasets & feature subsets
├── test_ac_stig.py        # Unit tests for AC-STIG components
├── requirements.txt       # Python dependencies
└── datasets/              # Preprocessed train/val/test/POI files for all four datasets
    ├── README.md
    ├── tokyo/             # Foursquare Tokyo (train.csv, val.csv, test.csv, poi.csv)
    ├── nyc/               # Foursquare New York City (train.csv, val.csv, test.csv, poi.csv)
    ├── moscow/            # Massive-STEPS Moscow (train.csv, val.csv, test.csv, poi.csv)
    └── california/        # Gowalla California (train.csv, val.csv, test.csv, poi.csv)
```

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing AC-STIG Scores

Run `evaluate_ac_stig.py` from the repository root to compute AC-STIG scores for the four primary heterogeneous datasets (Table 2 in the paper) as well as all 16 contextual feature subsets per dataset (64 configurations in total):

```bash
python evaluate_ac_stig.py
```

Expected primary heterogeneous dataset scores ($\lambda = 0.65$, $\eta_N = 3$, $\eta_T = 2$, KMeans clusters $k_G = 80, k_H = 64, k_I = 24$, seed $= 42$):

| Dataset | Retained Context (`F`) | $v^{\mathrm{seq}}$ | $v^{\mathrm{ctx}}$ | **AC-STIG ($v$)** |
| :--- | :--- | :---: | :---: | :---: |
| **New York City** | `C` | 0.7115 | 0.1827 | **0.5264** |
| **Tokyo** | $\varnothing$ | 0.6667 | 0.0000 | **0.4333** |
| **Moscow** | `G, H` | 0.3125 | 0.3480 | **0.3249** |
| **California** | `C, G, H, I` | 0.2500 | 0.3492 | **0.2847** |

All 64 feature-combination scores and clustering metadata are saved to `outputs/ac_stig_scores.csv` and `outputs/feature_bins.json`.

### Custom Parameters

```bash
python evaluate_ac_stig.py \
  --lambda-weight 0.65 \
  --min-anchor-checkins 3 \
  --min-anchor-trajectories 2 \
  --geo-clusters 80 \
  --hour-clusters 64 \
  --interval-clusters 24 \
  --seed 42
```

### Unit Tests

```bash
pytest test_ac_stig.py
```
