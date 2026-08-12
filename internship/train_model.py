"""
train_model.py
---------------
Trains and evaluates predictive models for cell tower anomaly detection.

Baseline model  : Random Forest Classifier
Secondary models: Decision Tree Classifier, Logistic Regression

Usage:
    python train_model.py

Outputs:
    - telecom_rugged_terrain_metrics.csv  (generated once via ensure_dataset)
    - telecom_rugged_terrain_metrics.csv.hash  (SHA-256 integrity sidecar)
    - anomaly_model.joblib                (best-performing trained pipeline)
    - rf_model.joblib                     (Random Forest pipeline)
    - dt_model.joblib                     (Decision Tree pipeline)
    - lr_model.joblib                     (Logistic Regression pipeline)
    - model_comparison.csv                (metric table for all models)
    - confusion_matrix.csv                (confusion matrix of best model)
    - feature_importance.csv              (Random Forest feature importances)

KEY GUARANTEE
-------------
This script calls `ensure_dataset()` from data_generator.py — NOT its own
inline generation logic.  That function uses a SHA-256 sidecar to verify the
CSV on disk matches what was originally generated.  Running this script
multiple times will never regenerate the dataset, ensuring all training runs
are comparable and reproducible.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Use the single canonical dataset entry-point
from data_generator import ensure_dataset

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
DATA_PATH       = "telecom_rugged_terrain_metrics.csv"
MODEL_PATH      = "anomaly_model.joblib"
RF_MODEL_PATH   = "rf_model.joblib"
DT_MODEL_PATH   = "dt_model.joblib"
LR_MODEL_PATH   = "lr_model.joblib"

FEATURE_COLUMNS = [
    "Elevation_m",
    "Temperature_C",
    "Snow_Depth_mm",
    "User_Load",
    "SNR_dB",
    "Packet_Loss_Rate",
]
TARGET_COLUMN = "Anomaly_Logged"

# Map model names to their individual save paths
_MODEL_SAVE_PATHS = {
    "Random Forest":      RF_MODEL_PATH,
    "Decision Tree":      DT_MODEL_PATH,
    "Logistic Regression": LR_MODEL_PATH,
}


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def build_models() -> dict:
    """Define the candidate models wrapped in scaling pipelines.

    StandardScaler is harmless for tree-based models but necessary for
    Logistic Regression.  Using it for all models ensures fair comparison
    and consistent preprocessing across the board.
    """
    return {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            )),
        ]),
    }


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Return a metrics dict for a trained pipeline."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "Model":     name,
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC-AUC":   round(roc_auc_score(y_test, y_proba), 4),
    }


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def main():
    # ------------------------------------------------------------------
    # 1. Load dataset (generated once, reused on every subsequent run)
    # ------------------------------------------------------------------
    print("=" * 60)
    print("SCO Cell Tower Anomaly Predictor - Training Pipeline")
    print("=" * 60)
    df = ensure_dataset(DATA_PATH, verbose=True)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    print(f"\nDataset  : {len(df):,} records  |  "
          f"Anomaly rate: {y.mean():.2%}  |  "
          f"Features: {len(FEATURE_COLUMNS)}")

    # ------------------------------------------------------------------
    # 2. Train / test split (stratified, reproducible)
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Split    : {len(X_train):,} train / {len(X_test):,} test (80-20 stratified)")

    # ------------------------------------------------------------------
    # 3. Train all candidate models on the SAME split
    # ------------------------------------------------------------------
    models        = build_models()
    results       = []
    trained_models = {}

    for name, pipeline in models.items():
        print(f"\n[Training] {name} ...")
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

        metrics = evaluate_model(name, pipeline, X_test, y_test)
        results.append(metrics)

        print(f"  Precision : {metrics['Precision']:.4f}")
        print(f"  Recall    : {metrics['Recall']:.4f}")
        print(f"  F1-Score  : {metrics['F1-Score']:.4f}")
        print(f"  ROC-AUC   : {metrics['ROC-AUC']:.4f}")

        # Save individual model file
        individual_path = _MODEL_SAVE_PATHS[name]
        joblib.dump({"model": pipeline, "model_name": name,
                     "feature_columns": FEATURE_COLUMNS}, individual_path)
        print(f"  Saved     : {individual_path}")

    # ------------------------------------------------------------------
    # 4. Persist comparison table
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
    results_df.to_csv("model_comparison.csv", index=False)

    print("\n=== Model Comparison (sorted by F1-Score) ===")
    print(results_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 5. Select best model
    # ------------------------------------------------------------------
    best_name  = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name}")

    # Detailed classification report
    print("\nDetailed classification report (best model):")
    print(classification_report(y_test, best_model.predict(X_test), zero_division=0))

    # ------------------------------------------------------------------
    # 6. Confusion matrix (best model)
    # ------------------------------------------------------------------
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    pd.DataFrame(
        cm,
        index=["Actual: No Anomaly", "Actual: Anomaly"],
        columns=["Predicted: No Anomaly", "Predicted: Anomaly"],
    ).to_csv("confusion_matrix.csv")

    # ------------------------------------------------------------------
    # 7. Feature importance (Random Forest)
    # ------------------------------------------------------------------
    rf_pipeline = trained_models["Random Forest"]
    importances = rf_pipeline.named_steps["clf"].feature_importances_
    fi_df = pd.DataFrame(
        {"Feature": FEATURE_COLUMNS, "Importance": importances}
    ).sort_values("Importance", ascending=False)
    fi_df.to_csv("feature_importance.csv", index=False)

    print("\nFeature importances (Random Forest):")
    print(fi_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 8. Save the best-model bundle (used by the Streamlit app)
    # ------------------------------------------------------------------
    joblib.dump(
        {
            "model":           best_model,
            "model_name":      best_name,
            "feature_columns": FEATURE_COLUMNS,
            "metrics":         results_df.to_dict(orient="records"),
        },
        MODEL_PATH,
    )
    print(f"\nBest model bundle saved -> {MODEL_PATH}")
    print("Done. (ok)")


if __name__ == "__main__":
    main()
