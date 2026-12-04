# Optimizing Unsecured Micro-Credit Default Risk Scoring for Uzbek Digital Lenders

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gulomovakramjon/uzbek-fintech-credit-risk-r/blob/main/notebooks/PS2_Credit_Risk_Uzbekistan_Colab.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/Benchmark%20Source-IBM%20Apache--2.0-blue.svg)](https://github.com/IBM/predict-credit-risk-with-jupyter-on-cloud-pak-for-data)
[![R](https://img.shields.io/badge/R-%E2%89%A5%204.4-276DC3.svg)](https://www.r-project.org/)

**Domain-Calibrated Transfer Learning, 1-SE Regularization, and Asymmetric UZS Payoff Inference in R**

- **Author:** Akramjon Gulomov
- **Course:** Econometrics & Machine Learning / Deep Learning — Problem Set 2
- **Instructor:** Prof. B. G. Choy (`bgchoy@tuit.uz`)
- **Repository:** [github.com/gulomovakramjon/uzbek-fintech-credit-risk-r](https://github.com/gulomovakramjon/uzbek-fintech-credit-risk-r)
- **Interactive R-Kernel Notebook:** [Open in Google Colab](https://colab.research.google.com/github/gulomovakramjon/uzbek-fintech-credit-risk-r/blob/main/notebooks/PS2_Credit_Risk_Uzbekistan_Colab.ipynb)

---

## Executive Summary

This repository implements an end-to-end, fully reproducible R econometric and machine learning credit-scoring pipeline transferring the open-source IBM Credit Risk benchmark (`IBM/predict-credit-risk-with-jupyter-on-cloud-pak-for-data`, Apache-2.0, $N = 5,000$) to **Uzbekistan's unsecured digital microlending ecosystem** (TBC Uzbekistan, Uzum Bank / Uzum Nasiya, Payme, Click) under **Central Bank of Uzbekistan (CBU)** macroprudential rules (50% DSTI cap, 100M UZS statutory ceiling, 14.0% policy rate, 36.0% fintech APR, 12,030 UZS/USD).

Replacing naive symmetric classification ($\tau = 0.50$) with **asymmetric UZS expected-payoff optimization** ($V_{\text{good}} = +2.05\text{M UZS}$ vs. $C_{\text{default}} = -7.95\text{M UZS} \implies \tau^*_{\text{Bayes}} = 0.205$) transforms underwriting profitability from value-destructive to **+5.55 billion UZS (+$461.0K USD) per 10,000 applicants**.

### Headline Out-of-Sample Model Performance & UZS Payoff (Holdout Test $n = 1,251$)

| Model | ROC-AUC | PR-AUC | Log-Loss | Brier | Empirical $\tau^*_{\text{emp}}$ | $E[\Pi(\tau^*_{\text{emp}})]$ / App | Portfolio / 10k Apps | Naive $\tau=0.50$ / App | Stress Profit Retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Penalized GLM (1-SE)** | 0.857 | 0.787 | 0.435 | 0.141 | 0.150 | **+0.555M UZS** ($46.10) | **+5.55B UZS** ($461.0K) | +0.098M UZS | 78.4% |
| **Tuned XGBoost (1-SE)** | 0.856 | 0.781 | 0.425 | 0.138 | 0.145 | **+0.551M UZS** ($45.80) | **+5.51B UZS** ($458.0K) | +0.165M UZS | **84.4%** |
| **Econometric Logit** | **0.864** | **0.799** | **0.417** | **0.136** | 0.140 | +0.534M UZS ($44.38) | +5.34B UZS ($443.8K) | +0.153M UZS | 79.1% |
| **Tuned Ranger RF (1-SE)** | 0.852 | 0.779 | 0.436 | 0.142 | 0.215 | +0.534M UZS ($44.43) | +5.34B UZS ($444.3K) | +0.111M UZS | 74.6% |
| **Untuned GitHub Baseline** | 0.841 | 0.757 | 0.457 | 0.149 | 0.220 | +0.538M UZS ($44.70) | +5.38B UZS ($447.0K) | **-0.089M UZS** | 67.1% |
| **Pruned CART (1-SE)** | 0.787 | 0.695 | 0.619 | 0.167 | 0.100 | +0.331M UZS ($27.48) | +3.31B UZS ($274.8K) | -0.056M UZS | 32.5% |

- **Paired DeLong ROC-AUC Tests:** `Tuned_XGBoost` ($p = 7.57 \times 10^{-4}$), `Econometric_Logit` ($p = 4.93 \times 10^{-4}$), and `Tuned_Ranger_RF` ($p = 5.66 \times 10^{-4}$) all significantly outperform the `Untuned_GitHub_Baseline` at $\alpha = 0.001$.
- **Economic Uplift:** Switching from the untuned GitHub baseline at naive $\tau = 0.50$ (`-0.089M UZS/app`) to `Penalized_GLM_1SE` at $\tau^*_{\text{emp}} = 0.150$ (`+0.555M UZS/app`) yields **+0.644M UZS (+$53.50) per applicant**, or **+6.44B UZS (+$535.0K) per 10,000 applicants**.
- **Macro Stress Resilience (+300 bps funding cost, LGD 75% → 85%, 12,800 UZS/USD):** `Tuned_XGBoost` is the stress champion, retaining **84.4%** of baseline profit (**4.30B UZS / 10k** at $\tau^*_{\text{stress}} = 0.164$) and gaining **+0.73B UZS** from dynamic threshold recalibration.

---

## Repository Structure

```text
uzbek-fintech-credit-risk-r/
├── PS2_Credit_Risk_Uzbekistan.Rproj          # RStudio project file
├── PS2_Credit_Risk_Uzbekistan.Rmd            # Dynamic academic report (zero static numbers)
├── PS2_Credit_Risk_Uzbekistan.html           # Knitted standalone HTML report
├── run_all.R                                 # Master reproducible runner (stages 00-05 + optional knit)
├── README.md
├── .gitignore
├── R/
│   ├── 00_setup.R                            # Global seed (20261204), Pandoc detection, UZ_PARAMS, theme
│   ├── 01_data_prep.R                        # Automated IBM CSV fetch, Uzbek calibration, MAR imputation, VIF, recipes
│   ├── 02_baselines_and_trees.R              # Model 0 (IBM Baseline), 1A (Logit), 1B (1-SE Glmnet + caret), 2 (1-SE CART)
│   ├── 03_ensembles_rf_xgb.R                 # Model 3A (Tuned Ranger RF) & 3B (Tuned XGBoost) with 1-SE CV
│   ├── 04_eval_and_interpretability.R        # Metrics, DeLong/McNemar tests, AMEs, VIP, SHAP, PDP, fig01-fig03
│   └── 05_payoff_and_governance.R            # UZS payoff sweeps, macro stress test, regional/DSTI audit, fig04-fig05
├── notebooks/
│   └── PS2_Credit_Risk_Uzbekistan_Colab.ipynb # Self-contained Google Colab R-kernel (ir) notebook
├── scripts/
│   └── install_toolchain_windows.ps1         # Zero-admin Windows user-space R + Pandoc + Git installer
├── data/
│   ├── raw_german_credit_ibm.csv             # Raw IBM Apache-2.0 benchmark (5,000 x 22)
│   └── uz_credit_calibrated.csv              # Uzbekistan domain-calibrated dataset
├── artifacts/                                # Frozen deterministic .rds artifacts
└── figures/                                  # 5 publication-grade 300 DPI ggplot2 figures (fig01-fig05)
```

---

## How to Reproduce

### Option 1: RStudio (Local Execution)
1. Clone this repository and open `PS2_Credit_Risk_Uzbekistan.Rproj` in RStudio.
2. Run the entire end-to-end pipeline and knit the standalone HTML report:
   ```r
   source("run_all.R")
   rmarkdown::render("PS2_Credit_Risk_Uzbekistan.Rmd")
   ```
   Or from the terminal:
   ```bash
   Rscript run_all.R --knit
   ```

### Option 2: Google Colab (Zero Local Setup, Native R Kernel)
1. Click the **"Open in Colab"** badge at the top of this README.
2. Select **Runtime → Run all**. Cell 1 automatically clones this repository, configures Posit Package Manager precompiled Linux binaries, installs/updates the R stack in ~20–40 seconds, and executes/displays all tables and figures inline.

---

## Attribution & Licensing

- **Benchmark Dataset & Baseline Structure:** Adapted from IBM's open-source Code Pattern [`IBM/predict-credit-risk-with-jupyter-on-cloud-pak-for-data`](https://github.com/IBM/predict-credit-risk-with-jupyter-on-cloud-pak-for-data), licensed under the **Apache License 2.0**.
- **Macroeconomic & Regulatory Sources:** Central Bank of Uzbekistan (`cbu.uz`), Agency of Statistics under the President of Uzbekistan (`stat.uz`), IMF 2025/2026 Article IV Consultations, World Bank Global Findex & FINGROW (Dec 2025), and TBC Bank Group / Uzum public financial disclosures (2024–2026).
