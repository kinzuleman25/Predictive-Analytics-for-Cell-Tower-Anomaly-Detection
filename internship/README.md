# Predictive Analytics for Cell Tower Anomaly & Signal Degradation in Rugged Terrains

BS Artificial Intelligence — 4th Semester Internship Project
Domain: Telecom Networks & Infrastructure

## Overview

This project predicts cell tower anomalies (signal degradation / hardware
failure risk) in high-altitude, rugged terrain using environmental data
(elevation, temperature, snowfall) and network telemetry (user load, SNR,
packet loss). Since live production telecom data is restricted, a
physically-grounded synthetic dataset is generated deterministically.

## Project Structure

```
telecom_project/
├── data_generator.py     # Synthetic dataset generation
├── train_model.py        # Trains & evaluates RF / Decision Tree / Logistic Regression
├── app.py                # Streamlit interface (predict, explore, evaluate)
├── requirements.txt      # Python dependencies
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate the dataset (optional — auto-generated on first run)

```bash
python data_generator.py
```

Produces `telecom_rugged_terrain_metrics.csv` (1200 records).

### 2. Train the models

```bash
python train_model.py
```

Trains a Random Forest Classifier, Decision Tree Classifier, and Logistic
Regression, evaluates each on Precision, Recall, F1-Score, and ROC-AUC, then
saves the best-performing pipeline to `anomaly_model.joblib`. Also writes
`model_comparison.csv`, `confusion_matrix.csv`, and `feature_importance.csv`.

### 3. Launch the interface

```bash
streamlit run app.py
```

Opens a browser tab with three tabs:

- **Predict** — adjust sliders for elevation, temperature, snow depth, user
  load, SNR, and packet loss, then get a live anomaly prediction with a risk
  score.
- **Dataset Explorer** — browse, filter, and download the dataset; view
  feature distributions and anomaly rates by feature bin.
- **Model Performance** — compare all three models' metrics, inspect the
  confusion matrix, and view Random Forest feature importances.

You can also regenerate the dataset or retrain the model directly from the
sidebar without leaving the app.

## Modeling Notes

- **Baseline model**: Random Forest Classifier — handles the non-linear
  interaction between elevation, temperature, and snowfall well without
  heavy overfitting.
- **Secondary models**: Decision Tree Classifier and Logistic Regression, for
  comparison.
- **Class imbalance**: anomalies make up roughly 11–12% of records, so all
  models use `class_weight="balanced"`.
- **Evaluation metrics**: Precision (avoids wasted field dispatches),
  Recall (avoids missed blackouts), F1-Score (overall balance), and
  ROC-AUC.
- The app automatically selects the model with the highest F1-Score as the
  "best model" for the Predict tab.

## Extending the Project

- Swap in real telemetry data by replacing `telecom_rugged_terrain_metrics.csv`
  with the same column schema (`Elevation_m`, `Temperature_C`, `Snow_Depth_mm`,
  `User_Load`, `SNR_dB`, `Packet_Loss_Rate`, `Anomaly_Logged`).
- Add hyperparameter tuning (e.g. `GridSearchCV`) inside `train_model.py`.
- Add a time-series component (e.g. rolling SNR trends) if sequential
  per-tower logs become available.
