"""
Phase 2 — Champion model.

Intentionally simple logistic regression representing "the model deployed in
production today": grade (FICO/loan-grade proxy — see docs/model_governance.md
§2 for why FICO itself is unavailable), dti_bucket, revol_util_raw. This is
the baseline the Phase 3 challenger is contrasted against, not a model to
optimize.

Also defines the canonical out-of-time vintage split (train: issue_year <=
2015, holdout: issue_year >= 2016), written to outputs/metrics/oot_split.json
so the Phase 3 challenger reuses the exact same boundary.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "e:/credit_risk/data/processed/lendingclub_features"
METRICS_DIR = "e:/credit_risk/outputs/metrics"
FIGURES_DIR = "e:/credit_risk/outputs/figures"

FEATURES = ["grade", "dti_bucket", "revol_util_raw"]
CAT_FEATURES = ["grade", "dti_bucket"]
NUM_FEATURES = ["revol_util_raw"]

TRAIN_YEARS = list(range(2007, 2016))  # issue_year <= 2015
HOLDOUT_YEARS = list(range(2016, 2019))  # issue_year >= 2016

df = pd.read_parquet(DATA_PATH, columns=["target"] + FEATURES + ["issue_year"])
df["issue_year"] = df["issue_year"].astype(int)

train = df[df["issue_year"].isin(TRAIN_YEARS)].copy()
holdout = df[df["issue_year"].isin(HOLDOUT_YEARS)].copy()

X_train, y_train = train[FEATURES], train["target"]
X_holdout, y_holdout = holdout[FEATURES], holdout["target"]

preprocessor = ColumnTransformer(
    [
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATURES),
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
    ]
)

model = Pipeline(
    [
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(penalty=None, max_iter=1000)),
    ]
)
model.fit(X_train, y_train)

revol_util_median = model.named_steps["preprocess"].named_transformers_["num"].statistics_[0]

y_prob = model.predict_proba(X_holdout)[:, 1]

auc = roc_auc_score(y_holdout, y_prob)
ks_stat, _ = ks_2samp(y_prob[y_holdout == 1], y_prob[y_holdout == 0])

# --- Predicted vs. actual by holdout issue_year (drift-pattern check,
# reused verbatim by challenger.py for a direct champion-vs-challenger
# comparison of whether calibration drift is model-specific or vintage-wide) ---
drift_df = pd.DataFrame({"issue_year": holdout["issue_year"].values, "y_true": y_holdout.values, "y_prob": y_prob})
drift_by_year = (
    drift_df.groupby("issue_year")
    .agg(n=("y_true", "size"), avg_predicted=("y_prob", "mean"), actual_default_rate=("y_true", "mean"))
    .reset_index()
)
drift_by_year["gap"] = drift_by_year["actual_default_rate"] - drift_by_year["avg_predicted"]

# --- Calibration by decile (predicted vs. actual default rate) ---
calib_df = pd.DataFrame({"y_true": y_holdout.values, "y_prob": y_prob})
calib_df["decile"] = pd.qcut(calib_df["y_prob"], 10, labels=False, duplicates="drop") + 1
calibration = (
    calib_df.groupby("decile")
    .agg(n=("y_true", "size"), avg_predicted=("y_prob", "mean"), actual_default_rate=("y_true", "mean"))
    .reset_index()
)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(calibration["decile"], calibration["avg_predicted"], marker="o", label="Predicted")
ax.plot(calibration["decile"], calibration["actual_default_rate"], marker="s", label="Actual")
ax.set_xlabel("Predicted-probability decile (1 = lowest risk)")
ax.set_ylabel("Default rate")
ax.set_title("Champion model calibration — holdout (2016-2018 vintages)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/champion_calibration.png", dpi=150)

# --- Save artifacts ---
joblib.dump(model, f"{METRICS_DIR}/champion_model.joblib")

oot_split = {
    "split_rule": "issue_year <= 2015 -> train; issue_year >= 2016 -> holdout",
    "train_years": TRAIN_YEARS,
    "holdout_years": HOLDOUT_YEARS,
}
with open(f"{METRICS_DIR}/oot_split.json", "w") as f:
    json.dump(oot_split, f, indent=2)

metrics = {
    "model": "champion_logistic_regression",
    "features": FEATURES,
    "revol_util_raw_median_impute_value": float(revol_util_median),
    "n_train": int(len(train)),
    "n_holdout": int(len(holdout)),
    "train_default_rate": float(y_train.mean()),
    "holdout_default_rate": float(y_holdout.mean()),
    "auc": float(auc),
    "ks_statistic": float(ks_stat),
    "calibration_by_decile": calibration.to_dict(orient="records"),
    "drift_by_holdout_year": drift_by_year.to_dict(orient="records"),
}
with open(f"{METRICS_DIR}/champion_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
calibration.to_csv(f"{METRICS_DIR}/champion_calibration.csv", index=False)

# --- Summary ---
print("=" * 80)
print("CHAMPION MODEL - logistic regression (grade, dti_bucket, revol_util_raw)")
print("=" * 80)
print(f"Train:   issue_year {TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}   n={len(train):,}   default_rate={y_train.mean():.4f}")
print(f"Holdout: issue_year {HOLDOUT_YEARS[0]}-{HOLDOUT_YEARS[-1]}   n={len(holdout):,}   default_rate={y_holdout.mean():.4f}")
print(f"revol_util_raw median imputation value (computed on train only): {revol_util_median}")
print()
print(f"AUC: {auc:.4f}")
print(f"KS:  {ks_stat:.4f}")
print()
print("Calibration by decile (holdout, 1 = lowest predicted risk):")
print(calibration.to_string(index=False))
print()
print("Predicted vs. actual by holdout issue_year (drift-pattern check):")
print(drift_by_year.to_string(index=False))
print()
print(f"Saved: {METRICS_DIR}/champion_model.joblib")
print(f"Saved: {METRICS_DIR}/champion_metrics.json")
print(f"Saved: {METRICS_DIR}/champion_calibration.csv")
print(f"Saved: {METRICS_DIR}/oot_split.json")
print(f"Saved: {FIGURES_DIR}/champion_calibration.png")
