"""
Train and save the deployed model.

This script repeats the pipeline from Applied_Machine_Learning_Project.ipynb step by step
(same preprocessing, same 80/20 split with random_state=42, same StandardScaler,
same ANOVA feature ordering, same Logistic Regression hyper-parameters) and saves
everything the Streamlit app needs into model/heart_disease_lr.joblib.

Usage:
    python train_model.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "heart_disease.csv"
MODEL_DIR = HERE / "model"
MODEL_PATH = MODEL_DIR / "heart_disease_lr.joblib"

NUMERICAL_COLS = ["age", "st_depression", "resting_bp", "max_heart_rate",
                  "hrv_score", "bmi", "cholesterol"]


def main():
    # ---- Load data (notebook cells 3 and 8) --------------------------------------------
    df_raw = pd.read_csv(DATA_PATH)
    df_h = df_raw.drop(columns=["region", "income_level"])

    # ---- One-hot encoding (notebook cell 13) --------------------------------------------
    df_h = pd.get_dummies(df_h, drop_first=True, dtype=int)

    # ---- Outlier capping with the IQR rule (notebook cell 17) ---------------------------
    outlier_cols = ["st_depression", "sleep_hours", "bmi", "avg_resting_hr",
                    "cholesterol", "max_heart_rate"]
    clip_bounds = {}
    for col in outlier_cols:
        q1, q3 = df_h[col].quantile(0.25), df_h[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound, upper_bound = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df_h[col] = df_h[col].clip(lower=lower_bound, upper=upper_bound)
        clip_bounds[col] = (float(lower_bound), float(upper_bound))

    # ---- Features / target and split (notebook cells 21-24) -----------------------------
    x = df_h[["age", "hypertension", "st_depression", "resting_bp", "max_heart_rate",
              "exercise_angina", "hrv_score", "diabetes", "st_slope_Upsloping", "bmi",
              "cholesterol", "resting_ecg_Normal"]]
    y = df_h["heart_disease"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    x_test_unscaled = x_test.copy()
    x_train, x_test = x_train.copy(), x_test.copy()

    # ---- Standardisation (notebook cell 26) ---------------------------------------------
    scaler = StandardScaler()
    x_train[NUMERICAL_COLS] = scaler.fit_transform(x_train[NUMERICAL_COLS])
    x_test[NUMERICAL_COLS] = scaler.transform(x_test[NUMERICAL_COLS])

    # ---- ANOVA feature selection (notebook cells 28-30) ---------------------------------
    anova = SelectKBest(score_func=f_classif, k="all").fit(x_train, y_train)
    anova_results = (pd.DataFrame({"Feature": x_train.columns, "F_Score": anova.scores_,
                                   "P_Value": anova.pvalues_})
                     .sort_values(by="F_Score", ascending=False))
    selected_features = anova_results[anova_results["P_Value"] < 0.05]["Feature"].tolist()
    x_train_selected = x_train[selected_features]
    x_test_selected = x_test[selected_features]

    # ---- Logistic Regression, the best model (notebook cell 37) -------------------------
    log_model = LogisticRegression(solver="saga", C=0.1, max_iter=50000, random_state=42)
    log_model.fit(x_train_selected, y_train)

    y_pred = log_model.predict(x_test_selected)
    y_prob = log_model.predict_proba(x_test_selected)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }

    # ---- Things the app needs besides the model -----------------------------------------
    # Input ranges and typical (median / most common) values from the original data.
    ranges = {c: (df_raw[c].min().item(), df_raw[c].max().item()) for c in NUMERICAL_COLS}
    defaults = {c: df_raw[c].median().item() for c in NUMERICAL_COLS}
    defaults.update({"hypertension": 0, "exercise_angina": 0, "diabetes": 0,
                     "st_slope": df_raw["st_slope"].mode()[0],
                     "resting_ecg": df_raw["resting_ecg"].mode()[0]})

    # Real patients from the held-out TEST set (never seen in training), with their true
    # diagnosis, so the app can demonstrate predictions against known answers. Values are
    # the original (uncapped) ones a user would type; the app applies the capping itself.
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(x_test_unscaled.index.to_numpy(), size=300, replace=False)
    samples = df_raw.loc[sample_idx, ["age", "hypertension", "st_depression", "resting_bp",
                                      "max_heart_rate", "exercise_angina", "hrv_score",
                                      "diabetes", "bmi", "cholesterol", "st_slope",
                                      "resting_ecg"]].copy()
    samples["heart_disease"] = y_test.loc[sample_idx]
    samples = samples.reset_index(drop=True)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({
        "model": log_model,
        "scaler": scaler,
        "numerical_cols": NUMERICAL_COLS,
        # The app applies the same caps to user input before scaling. Only the capped
        # columns that are model inputs are needed (not sleep_hours or avg_resting_hr).
        "clip_bounds": {c: b for c, b in clip_bounds.items() if c in x.columns},
        "feature_order": selected_features,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(x_train),
        "n_test": len(x_test),
        "ranges": ranges,
        "defaults": defaults,
        "samples": samples,
        "sklearn_version": sklearn.__version__,
    }, MODEL_PATH)

    print("Feature order:", selected_features)
    print("Test-set metrics (Logistic Regression):")
    for name, value in metrics.items():
        print(f"  {name:<10} {value:.4f}")
    print(f"Saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
