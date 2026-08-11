"""
Phase 3 — Challenger model.

Gradient boosting (LightGBM) on the full Phase 1 engineered feature pool,
minus: loan_amnt (collinear with funded_amnt, see docs/model_governance.md
§8), mort_acc/mort_acc_missing (vintage-confounded, §4), and anything
vintage/calendar-derived (issue_d/issue_date/issue_year/issue_yq,
earliest_cr_line_date) — the challenger is purely borrower-level, same
constraint as the champion, so it can't learn "which calendar period is
this" as a shortcut to predicting default.

Why LightGBM over XGBoost: the full feature pool includes several
high-cardinality categoricals (zip3 alone has 945 distinct values, addr_state
51, sub_grade 35). LightGBM's native categorical split-finding handles these
directly; one-hot encoding zip3 alone would add ~945 sparse columns for
comparatively little benefit.

Reuses outputs/metrics/oot_split.json verbatim (train: issue_year <= 2015,
holdout: issue_year >= 2016) — same boundary as the champion, not re-derived.
Null handling reuses Phase 1's existing conventions as-is (LightGBM natively
handles NaN in numeric features; the missing/invalid/capped flags Phase 1
already produced are passed through as additional features rather than
being re-imputed).
"""
import json

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

DATA_PATH = "e:/credit_risk/data/processed/lendingclub_features"
METRICS_DIR = "e:/credit_risk/outputs/metrics"
FIGURES_DIR = "e:/credit_risk/outputs/figures"

CAT_FEATURES = [
    "grade",
    "sub_grade",
    "purpose",
    "application_type",
    "disbursement_method",
    "home_ownership",
    "verification_status",
    "addr_state",
    "zip3",
    "dti_bucket",
    "delinq_recency_bucket",
]
BOOL_FLAGS = [
    "annual_inc_nonpositive_flag",
    "dti_missing_flag",
    "dti_invalid_flag",
    "dti_capped_flag",
    "emp_length_missing",
    "credit_hist_negative_flag",
    "revol_util_missing",
    "pub_rec_bankruptcies_missing",
]
NUM_FEATURES = [
    "funded_amnt",
    "term_months",
    "int_rate",
    "installment",
    "annual_inc",
    "loan_to_income",
    "dti_clean",
    "emp_length_years",
    "credit_hist_months",
    "open_acc",
    "total_acc",
    "revol_bal",
    "revol_util_raw",
    "delinq_2yrs",
    "inq_last_6mths",
    "pub_rec",
    "pub_rec_bankruptcies",
    "mths_since_last_delinq",
]
FEATURES = CAT_FEATURES + BOOL_FLAGS + NUM_FEATURES

# --- Confirm no vintage/calendar leakage before training ---
VINTAGE_COLS = {"issue_d", "issue_date", "issue_year", "issue_yq", "earliest_cr_line_date"}
LEAKAGE_COLS = {
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "out_prncp", "out_prncp_inv",
    "recoveries", "collection_recovery_fee", "last_credit_pull_d", "acc_now_delinq",
    "chargeoff_within_12_mths", "hardship_flag", "debt_settlement_flag",
}
overlap_vintage = VINTAGE_COLS & set(FEATURES)
overlap_leakage = LEAKAGE_COLS & set(FEATURES)
assert not overlap_vintage, f"Vintage leakage in feature list: {overlap_vintage}"
assert not overlap_leakage, f"Leakage-list column in feature list: {overlap_leakage}"
assert "loan_amnt" not in FEATURES and "mort_acc" not in FEATURES and "mort_acc_missing" not in FEATURES
VINTAGE_CHECK_MSG = (
    f"CONFIRMED: no vintage/calendar column ({sorted(VINTAGE_COLS)}) and no "
    f"leakage-list column present in the {len(FEATURES)}-feature challenger set."
)

# --- Load canonical OOT split (reused verbatim, not re-derived) ---
with open(f"{METRICS_DIR}/oot_split.json") as f:
    oot_split = json.load(f)
TRAIN_YEARS = oot_split["train_years"]
HOLDOUT_YEARS = oot_split["holdout_years"]

df = pd.read_parquet(DATA_PATH, columns=["target", "issue_year"] + FEATURES)
df["issue_year"] = df["issue_year"].astype(int)

# Fit categorical codes on the full frame before splitting so train/holdout share codes
for c in CAT_FEATURES:
    df[c] = df[c].astype("category")
for c in BOOL_FLAGS:
    df[c] = df[c].astype(int)

train = df[df["issue_year"].isin(TRAIN_YEARS)].copy()
holdout = df[df["issue_year"].isin(HOLDOUT_YEARS)].copy()

X_train, y_train = train[FEATURES], train["target"]
X_holdout, y_holdout = holdout[FEATURES], holdout["target"]

# --- Two-stage fit: pick n_estimators via early stopping on the last
# training vintage (2015), then refit on the full training window at that
# fixed round count. Avoids hand-tuning while staying vintage-aware. ---
last_train_year = max(TRAIN_YEARS)
fit_years = [y for y in TRAIN_YEARS if y != last_train_year]
X_fit, y_fit = train[train["issue_year"].isin(fit_years)][FEATURES], train[train["issue_year"].isin(fit_years)]["target"]
X_val, y_val = train[train["issue_year"] == last_train_year][FEATURES], train[train["issue_year"] == last_train_year]["target"]

probe = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    importance_type="gain",
    verbosity=-1,
)
probe.fit(
    X_fit, y_fit,
    eval_set=[(X_val, y_val)],
    eval_metric="auc",
    categorical_feature=CAT_FEATURES,
    callbacks=[lgb.early_stopping(50, verbose=False)],
)
best_n = probe.best_iteration_

model = lgb.LGBMClassifier(
    n_estimators=best_n,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    importance_type="gain",
    verbosity=-1,
)
model.fit(X_train, y_train, categorical_feature=CAT_FEATURES)

y_prob = model.predict_proba(X_holdout)[:, 1]

auc = roc_auc_score(y_holdout, y_prob)
ks_stat, _ = ks_2samp(y_prob[y_holdout == 1], y_prob[y_holdout == 0])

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
ax.set_title("Challenger model calibration — holdout (2016-2018 vintages)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/challenger_calibration.png", dpi=150)

# --- Same-drift-pattern check: predicted vs. actual by holdout issue_year ---
drift_df = pd.DataFrame({"issue_year": holdout["issue_year"].values, "y_true": y_holdout.values, "y_prob": y_prob})
drift_by_year = (
    drift_df.groupby("issue_year")
    .agg(n=("y_true", "size"), avg_predicted=("y_prob", "mean"), actual_default_rate=("y_true", "mean"))
    .reset_index()
)
drift_by_year["gap"] = drift_by_year["actual_default_rate"] - drift_by_year["avg_predicted"]

# --- Feature importance (top 15, gain-based) ---
importance = (
    pd.DataFrame({"feature": FEATURES, "gain_importance": model.feature_importances_})
    .sort_values("gain_importance", ascending=False)
    .reset_index(drop=True)
)
top_importance = importance.head(15)

# --- Save artifacts ---
joblib.dump(model, f"{METRICS_DIR}/challenger_model.joblib")
calibration.to_csv(f"{METRICS_DIR}/challenger_calibration.csv", index=False)
importance.to_csv(f"{METRICS_DIR}/challenger_feature_importance.csv", index=False)

metrics = {
    "model": "challenger_lightgbm",
    "features": FEATURES,
    "n_features": len(FEATURES),
    "best_n_estimators": int(best_n),
    "n_train": int(len(train)),
    "n_holdout": int(len(holdout)),
    "train_default_rate": float(y_train.mean()),
    "holdout_default_rate": float(y_holdout.mean()),
    "auc": float(auc),
    "ks_statistic": float(ks_stat),
    "calibration_by_decile": calibration.to_dict(orient="records"),
    "drift_by_holdout_year": drift_by_year.to_dict(orient="records"),
    "top_feature_importance": top_importance.to_dict(orient="records"),
    "vintage_leakage_check": VINTAGE_CHECK_MSG,
}
with open(f"{METRICS_DIR}/challenger_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# --- Summary (same format as champion for direct comparison) ---
print("=" * 80)
print("CHALLENGER MODEL - LightGBM gradient boosting (37 borrower-level features)")
print("=" * 80)
print(VINTAGE_CHECK_MSG)
print()
print(f"Train:   issue_year {TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}   n={len(train):,}   default_rate={y_train.mean():.4f}")
print(f"Holdout: issue_year {HOLDOUT_YEARS[0]}-{HOLDOUT_YEARS[-1]}   n={len(holdout):,}   default_rate={y_holdout.mean():.4f}")
print(f"Boosting rounds selected via early stopping on {last_train_year} (internal val): {best_n}")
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
print("Top 15 features by gain importance:")
print(top_importance.to_string(index=False))
print()
print(f"Saved: {METRICS_DIR}/challenger_model.joblib")
print(f"Saved: {METRICS_DIR}/challenger_metrics.json")
print(f"Saved: {METRICS_DIR}/challenger_calibration.csv")
print(f"Saved: {METRICS_DIR}/challenger_feature_importance.csv")
print(f"Saved: {FIGURES_DIR}/challenger_calibration.png")
