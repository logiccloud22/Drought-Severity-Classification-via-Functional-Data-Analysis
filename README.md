# Drought Severity Classification via Functional Data Analysis (FDA)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![R](https://img.shields.io/badge/R-EDA%20%26%20ggplot2-blueviolet)
![scikit-fda](https://img.shields.io/badge/scikit--fda-latest-brightgreen)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange)

## 📌 Project Overview
This project models and predicts the US Drought Monitor (USDM) severity classes (None, D0–D4) using a **multi-class scalar-on-function classification** framework. By treating 90-day meteorological trajectories as continuous functional objects rather than discrete time steps, the models can effectively capture the overarching climate trends and evaporative stress patterns.

## 📊 Data & Variable Selection
Drought is a consequence of water balance deficits. Our feature selection process (via Correlation Analysis and LASSO) isolated the optimal predictors based on this physical mechanism:
* **"Demand" (Evaporative Pull):** * Maximum Temperature (`T2M_MAX`) - *Functional Trajectory*
  * Wind Speed at 50m (`WS50M`) - *Functional Trajectory*
* **"Supply" (Moisture):** * Total Precipitation (`PRECTOT`) - *Functional Trajectory*
* **Baseline Vulnerability:** * Soil Quality PCA (`SQ_pca`) - *Static Scalar*

All 90-day meteorological time series were transformed into functional data objects using a **Cubic B-Spline basis expansion** with 15 basis functions.

## 🤖 Modeling Methodologies
We implemented and compared three distinct Functional Data Analysis (FDA) paradigms:
1. **FPCA (Filtering-based):** Unsupervised dimension reduction using the top 5 functional principal components.
2. **GFLM (Generalized Functional Linear Model):** Directly estimates smooth, class-specific weight functions, $\beta(t)$, applying an $L_2$ (Ridge) penalty to control roughness.
3. **FSIR (Functional Sliced Inverse Regression):** Supervised sufficient dimension reduction based on the 6 drought classes.

*Note: A `class_weight='balanced'` parameter was strictly applied to handle the extreme scarcity of D3 and D4 occurrences.*

## 🏆 Key Results & Ablation Study
The **GFLM** was selected as our definitive predictive framework due to its superior performance and physical interpretability. 

An ablation study was conducted to quantify the impact of moisture tracking (`PRECTOT`). The results confirmed that integrating precipitation trajectories elevated the baseline accuracy by ~6.5%, highlighting its indispensable role.

| Model Framework | Baseline Accuracy (Excl. PRECTOT) | Final Accuracy (Incl. PRECTOT) |
| :--- | :---: | :---: |
| FPCA | 48.52% | 55.31% |
| **GFLM** | **49.15%** | **55.67%** |
| FSIR | 41.20% | 45.85% |

## 📂 Repository Structure
```text
.
├── 01_load_data.py          # Data ingestion and initialization
├── 02_preview_data.py       # Initial data exploration
├── 03_prep_data.py          # Data cleaning and merging pipelines
├── 04_EDA.R                 # Exploratory Data Analysis & visualization (R/ggplot2)
├── 05_feature_selection.py  # LASSO and Correlation diagnostics
├── 06_reshape_data_fda.py   # B-spline basis expansion and functional prep (skfda)
├── 07_fda_modeling.py       # Training FPCA, GFLM, and FSIR models
├── 08_coeff.py              # Extracting empirical GFLM equations and coefficients
├── fda_*.csv                # Processed functional datasets (train/val/test)
├── EDA_data/                # Subsets used specifically for R visualizations
├── soil_data/               # Raw static soil and meteorological timeseries
├── report/                  # LaTeX source code, BibTeX, and compiled PDF report
│   └── plot/                # Output figures (Confusion Matrices, EDA plots, etc.)
└── saved_models/            # Serialized models (.pkl files via joblib)
