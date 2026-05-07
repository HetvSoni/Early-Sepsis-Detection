<p align="center">
  <img src="assets/hero.png" alt="Early Sepsis Detection banner" width="100%" />
</p>

<h1 align="center">Early Sepsis Detection</h1>

<p align="center">
  <b>PhysioNet/CinC Challenge 2019</b> · <b>6-hour early warning</b> · <b>false-alarm reduction</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-38BDF8?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Model-LightGBM-A855F7?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Data-ICU_Time--Series-22D3EE?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Research_Prototype-F472B6?style=for-the-badge" />
</p>

---

## Overview

This project builds a three-phase machine learning pipeline to predict sepsis from hourly ICU time-series data. The main goal is to raise useful alerts before clinical onset while controlling false alarms at the patient level.

The pipeline uses the PhysioNet/CinC Challenge 2019 training data, engineers temporal clinical features, trains a leakage-safe LightGBM model, and evaluates multiple threshold policies on a patient-independent test split.

---

## Project Phases

<p align="center">
  <img src="assets/workflow.png" alt="Project workflow" width="100%" />
</p>

| Phase | Purpose | Main Output |
|---|---|---|
| **Phase 1 — Data Engineering** | Load PSV files, audit missingness, engineer vitals/labs/SOFA-style features, create stratified splits | `processed/train.parquet`, `processed/val.parquet`, `processed/test.parquet` |
| **Phase 2 — Model Training** | Select leakage-safe features, run feature ablation, tune LightGBM, freeze model and policy artifacts | `phase2_artifacts/final_model.pkl`, feature lists, threshold policy |
| **Phase 3 — Evaluation** | Score untouched test set, compare alert policies, analyze lead time, false alarms, calibration, utility | `phase3_artifacts/` reports and scored outputs |

---

## Key Results

<p align="center">
  <img src="assets/results.png" alt="Key results dashboard" width="100%" />
</p>

### Model Performance

| Split | AUROC | AUPRC | Brier Score |
|---|---:|---:|---:|
| Validation | **0.852** | **0.155** | — |
| Test | **0.856** | **0.171** | **0.017** |

### Test-Set Alert Policies

| Policy | Threshold | Consecutive Hours | Patient Sensitivity | False-Alert Rate | Median Lead Time |
|---|---:|---:|---:|---:|---:|
| Saved Phase-2 Policy | 0.05 | 2 | **85.5%** | 29.1% | 23 h |
| Row-F2 Validation Policy | 0.11 | 1 | 72.5% | **14.8%** | 23 h |
| Clinical Balanced Policy | 0.10 | 1 | 75.5% | 16.8% | **23 h** |

The clinical balanced policy detected **68.6%** of septic patients before estimated clinical onset and detected **54.5%** more than 6 hours early.

---

## Repository Structure

```text
CODE/
├── training_setA/                         # Raw PhysioNet Set A PSV files
├── training_setB/                         # Raw PhysioNet Set B PSV files
├── processed/                             # Engineered parquet datasets
│   ├── train.parquet
│   ├── val.parquet
│   └── test.parquet
├── phase2_artifacts/                      # Trained model, feature lists, threshold policy
├── phase3_artifacts/                      # Test scoring, policy comparison, evaluation outputs
├── data/                                  # Optional local data workspace
├── utils.py                               # Reusable helper functions
├── phase1_sepsis_data_engineering (1).ipynb
├── phase2_final_modified_ready_for_phase3.ipynb
├── phase_3.ipynb
└── README.md
```

> Recommended: keep `training_setA/`, `training_setB/`, `processed/`, `.venv/`, and `__pycache__/` out of Git if the files are large or environment-specific.

---

## Tech Stack

| Category | Tools |
|---|---|
| Data processing | `pandas`, `numpy`, `pyarrow`, `joblib` |
| Modeling | `lightgbm`, `scikit-learn` |
| Evaluation | AUROC, AUPRC, F2, patient-level sensitivity, false-alert rate, lead-time analysis |
| Visualization | `matplotlib`, `seaborn` |
| Workflow | Jupyter notebooks, HTML/PDF reports |

---

## Quick Start

### 1. Create environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add the dataset

Download the PhysioNet/CinC Challenge 2019 training files and place them as:

```text
training_setA/
training_setB/
```

### 3. Run the phases

```bash
jupyter notebook "phase1_sepsis_data_engineering (1).ipynb"
jupyter notebook "phase2_final_modified_ready_for_phase3.ipynb"
jupyter notebook "phase_3.ipynb"
```

---

## Main Artifacts

| Artifact | Description |
|---|---|
| `processed/*.parquet` | Cleaned and feature-engineered hourly patient data |
| `phase2_artifacts/final_model.pkl` | Frozen LightGBM model |
| `phase2_artifacts/final_feature_cols.json` | Final model feature list |
| `phase2_artifacts/final_threshold_policy.json` | Saved validation-derived alert policy |
| `phase3_artifacts/test_policy_comparison.csv` | Test policy comparison table |
| `phase3_artifacts/test_scored_probabilities.parquet` | Test-set predicted probabilities |

---

## Notes

This is a research prototype for early sepsis prediction and alert-policy analysis. It is not intended for direct clinical deployment without external validation, calibration review, clinical safety testing, and regulatory evaluation.

---

## Dataset

PhysioNet/CinC Challenge 2019: Early Prediction of Sepsis from Clinical Data  
https://physionet.org/content/challenge-2019/1.0.0/

