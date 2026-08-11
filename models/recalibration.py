"""
Phase 4, Part C — Vintage-level recalibration overlay (diagnostic only).

IMPORTANT FRAMING: this recalibration uses each holdout vintage's REALIZED
default rate to compute a per-vintage log-odds shift. In a genuine
forward-looking forecast, a vintage's realized rate isn't known until well
after the fact (see §11 on censoring — even "realized" 2016-2018 rates are
themselves still-maturing figures). This is therefore an oracle-style
diagnostic answering "if we had somehow known the vintage's true base rate,
would rescaling to it fix the miscalibration seen in Phase 2/3?" — not a
deployable recalibration method. It cannot be run in production as designed
here, because it requires the answer it's trying to predict.

Method: logistic (log-odds intercept shift) recalibration, one shift per
holdout issue_year: shift = logit(actual_vintage_rate) - logit(avg_predicted_vintage_rate).
Chosen over a plain multiplicative ratio because it can't push probabilities
outside (0, 1).
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

DATA_PATH = "e:/credit_risk/data/processed/lendingclub_features"
METRICS_DIR = "e:/credit_risk/outputs/metrics"
FIGURES_DIR = "e:/credit_risk/outputs/figures"

CHAMPION_FEATURES = ["grade", "dti_bucket", "revol_util_raw"]
CAT_FEATURES = [
    "grade", "sub_grade", "purpose", "application_type", "disbursement_method",
    "home_ownership", "verification_status", "addr_state", "zip3",
    "dti_bucket", "delinq_recency_bucket",
]
BOOL_FLAGS = [
    "annual_inc_nonpositive_flag", "dti_missing_flag", "dti_invalid_flag", "dti_capped_flag",
    "emp_length_missing", "credit_hist_negative_flag", "revol_util_missing", "pub_rec_bankruptcies_missing",
]
NUM_FEATURES = [
    "funded_amnt", "term_months", "int_rate", "installment", "annual_inc", "loan_to_income",
    "dti_clean", "emp_length_years", "credit_hist_months", "open_acc", "total_acc", "revol_bal",
    "revol_util_raw", "delinq_2yrs", "inq_last_6mths", "pub_rec", "pub_rec_bankruptcies",
    "mths_since_last_delinq",
]
CHALLENGER_FEATURES = CAT_FEATURES + BOOL_FLAGS + NUM_FEATURES

with open(f"{METRICS_DIR}/oot_split.json") as f:
    oot_split = json.load(f)
HOLDOUT_YEARS = oot_split["holdout_years"]

all_cols = sorted(set(["target", "issue_year"]) | set(CHAMPION_FEATURES) | set(CHALLENGER_FEATURES))
df = pd.read_parquet(DATA_PATH, columns=all_cols)
df["issue_year"] = df["issue_year"].astype(int)
for c in CAT_FEATURES:
    df[c] = df[c].astype("category")
for c in BOOL_FLAGS:
    df[c] = df[c].astype(int)

holdout = df[df["issue_year"].isin(HOLDOUT_YEARS)].copy()

champion = joblib.load(f"{METRICS_DIR}/champion_model.joblib")
challenger = joblib.load(f"{METRICS_DIR}/challenger_model.joblib")

holdout["champion_raw"] = champion.predict_proba(holdout[CHAMPION_FEATURES])[:, 1]
holdout["challenger_raw"] = challenger.predict_proba(holdout[CHALLENGER_FEATURES])[:, 1]

EPS = 1e-6


def clip01(p):
    return np.clip(p, EPS, 1 - EPS)


def calibration_table(y_true, y_prob):
    d = pd.DataFrame({"y_true": y_true, "y_prob": y_prob})
    d["decile"] = pd.qcut(d["y_prob"], 10, labels=False, duplicates="drop") + 1
    return (
        d.groupby("decile")
        .agg(n=("y_true", "size"), avg_predicted=("y_prob", "mean"), actual_default_rate=("y_true", "mean"))
        .reset_index()
    )


results = {}
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, model_name, raw_col in zip(axes, ["champion", "challenger"], ["champion_raw", "challenger_raw"]):
    # --- per-vintage logit shift, computed from each holdout vintage's own realized rate ---
    shifts = {}
    for year in HOLDOUT_YEARS:
        sub = holdout[holdout["issue_year"] == year]
        avg_pred = clip01(sub[raw_col]).mean()
        actual = sub["target"].mean()
        shifts[year] = float(logit(clip01(actual)) - logit(avg_pred))

    holdout[f"{model_name}_shift"] = holdout["issue_year"].map(shifts)
    holdout[f"{model_name}_recal"] = expit(logit(clip01(holdout[raw_col])) + holdout[f"{model_name}_shift"])

    auc_before = roc_auc_score(holdout["target"], holdout[raw_col])
    auc_after = roc_auc_score(holdout["target"], holdout[f"{model_name}_recal"])
    ks_before, _ = ks_2samp(holdout.loc[holdout["target"] == 1, raw_col], holdout.loc[holdout["target"] == 0, raw_col])
    ks_after, _ = ks_2samp(
        holdout.loc[holdout["target"] == 1, f"{model_name}_recal"], holdout.loc[holdout["target"] == 0, f"{model_name}_recal"]
    )

    calib_before = calibration_table(holdout["target"], holdout[raw_col])
    calib_after = calibration_table(holdout["target"], holdout[f"{model_name}_recal"])
    calib_after.to_csv(f"{METRICS_DIR}/{model_name}_recalibrated_calibration.csv", index=False)

    results[model_name] = {
        "vintage_shifts_logit_space": shifts,
        "auc_before": float(auc_before),
        "auc_after": float(auc_after),
        "ks_before": float(ks_before),
        "ks_after": float(ks_after),
        "calibration_before": calib_before.to_dict(orient="records"),
        "calibration_after": calib_after.to_dict(orient="records"),
    }

    ax.plot(calib_before["decile"], calib_before["avg_predicted"], marker="o", linestyle="--", label="Predicted (raw)")
    ax.plot(calib_after["decile"], calib_after["avg_predicted"], marker="^", linestyle="--", label="Predicted (recalibrated)")
    ax.plot(calib_before["decile"], calib_before["actual_default_rate"], marker="s", label="Actual")
    ax.set_title(model_name.capitalize())
    ax.set_xlabel("Predicted-probability decile (1 = lowest risk)")
    ax.legend()

axes[0].set_ylabel("Default rate")
fig.suptitle("Before/after vintage-level recalibration — holdout (2016-2018)\n(diagnostic only — uses realized vintage rates, not deployable)")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/recalibration_before_after.png", dpi=150)

with open(f"{METRICS_DIR}/recalibration_summary.json", "w") as f:
    json.dump(results, f, indent=2)

print("=" * 80)
print("PHASE 4C - RECALIBRATION OVERLAY (diagnostic — uses realized vintage rates)")
print("=" * 80)
for model_name in ["champion", "challenger"]:
    r = results[model_name]
    print(f"\n--- {model_name.upper()} ---")
    print(f"Per-vintage logit shift: {r['vintage_shifts_logit_space']}")
    print(f"AUC:  {r['auc_before']:.4f} -> {r['auc_after']:.4f}")
    print(f"KS:   {r['ks_before']:.4f} -> {r['ks_after']:.4f}")
    print("Calibration by decile AFTER recalibration:")
    print(pd.DataFrame(r["calibration_after"]).to_string(index=False))

print()
print(f"Saved: {METRICS_DIR}/recalibration_summary.json")
print(f"Saved: {METRICS_DIR}/champion_recalibrated_calibration.csv")
print(f"Saved: {METRICS_DIR}/challenger_recalibrated_calibration.csv")
print(f"Saved: {FIGURES_DIR}/recalibration_before_after.png")
