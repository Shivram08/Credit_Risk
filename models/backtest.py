"""
Phase 4, Part A — Multi-vintage backtest.

Scores both saved models (champion, challenger) against every issue_year in
the processed table (2007-2018), not just the 2016-2018 OOT holdout.

Years <= 2015 were used to TRAIN both models (outputs/metrics/oot_split.json)
so their calibration there is in-sample, not a true backtest — each row is
explicitly labeled train/holdout rather than hiding that distinction in the
figure or CSV.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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
TRAIN_YEARS = set(oot_split["train_years"])
HOLDOUT_YEARS = set(oot_split["holdout_years"])

all_cols = sorted(set(["target", "issue_year"]) | set(CHAMPION_FEATURES) | set(CHALLENGER_FEATURES))
df = pd.read_parquet(DATA_PATH, columns=all_cols)
df["issue_year"] = df["issue_year"].astype(int)
for c in CAT_FEATURES:
    df[c] = df[c].astype("category")
for c in BOOL_FLAGS:
    df[c] = df[c].astype(int)

champion = joblib.load(f"{METRICS_DIR}/champion_model.joblib")
challenger = joblib.load(f"{METRICS_DIR}/challenger_model.joblib")

df["champion_pred"] = champion.predict_proba(df[CHAMPION_FEATURES])[:, 1]
df["challenger_pred"] = challenger.predict_proba(df[CHALLENGER_FEATURES])[:, 1]

records = []
for year, g in df.groupby("issue_year"):
    split = "train" if year in TRAIN_YEARS else "holdout"
    for model_name, pred_col in [("champion", "champion_pred"), ("challenger", "challenger_pred")]:
        records.append(
            {
                "issue_year": int(year),
                "model": model_name,
                "split": split,
                "n": int(len(g)),
                "avg_predicted": float(g[pred_col].mean()),
                "actual_default_rate": float(g["target"].mean()),
                "gap": float(g["target"].mean() - g[pred_col].mean()),
            }
        )
backtest = pd.DataFrame(records).sort_values(["model", "issue_year"]).reset_index(drop=True)
backtest.to_csv(f"{METRICS_DIR}/vintage_backtest.csv", index=False)

# --- Figure: predicted vs actual by vintage, champion left / challenger right ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, model_name in zip(axes, ["champion", "challenger"]):
    sub = backtest[backtest["model"] == model_name]
    ax.plot(sub["issue_year"], sub["avg_predicted"], marker="o", linestyle="--", label="Predicted")
    ax.plot(sub["issue_year"], sub["actual_default_rate"], marker="s", label="Actual")
    ax.axvline(max(TRAIN_YEARS) + 0.5, color="gray", linestyle=":", label="OOT boundary")
    ax.set_title(model_name.capitalize())
    ax.set_xlabel("issue_year")
    ax.legend()
axes[0].set_ylabel("Default rate")
fig.suptitle("Predicted vs. actual default rate by vintage\n(left of dotted line = in-sample/train, right = true OOT holdout)")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/vintage_backtest.png", dpi=150)

print("=" * 80)
print("PHASE 4A - MULTI-VINTAGE BACKTEST (all issue years, both models)")
print("=" * 80)
print(backtest.to_string(index=False))
print()
print(f"Saved: {METRICS_DIR}/vintage_backtest.csv")
print(f"Saved: {FIGURES_DIR}/vintage_backtest.png")
