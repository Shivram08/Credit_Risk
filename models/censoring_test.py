"""
Phase 4, Part B — Test the 2018 "immaturity/censoring" hypothesis.

Uses RAW fields (last_credit_pull_d, last_pymnt_d) that are correctly
excluded from the modeling feature table as post-origination leakage (see
docs/model_governance.md §1) — that exclusion rule is about model INPUTS.
Here we're retrospectively analyzing realized outcomes across the full raw
population (not just the resolved subset used for target derivation) to
validate a hypothesis about the dataset itself, not building a feature.

Two pieces of evidence:
  1. Population composition by vintage — how much of each vintage's fate is
     still unresolved (Current/Late/Grace) as of the dataset snapshot.
  2. A fixed-loan-age cumulative default rate: for each vintage, the default
     rate among loans old enough to have reached age X months, counting a
     loan as "defaulted by age X" only if it is a bad-terminal loan AND
     went bad (approximated via last_pymnt_d) by month X. This directly
     answers "does 2018 still look anomalous once vintages are compared at
     the same loan age, instead of at the same calendar snapshot?"
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAW_PATH = "e:/credit_risk/data/raw/loan.csv"
METRICS_DIR = "e:/credit_risk/outputs/metrics"
FIGURES_DIR = "e:/credit_risk/outputs/figures"

BAD_STATUSES = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]
GOOD_STATUSES = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
OPEN_STATUSES = ["Current", "Late (16-30 days)", "Late (31-120 days)", "In Grace Period", "Issued"]

df = pd.read_csv(RAW_PATH, usecols=["issue_d", "loan_status", "last_pymnt_d", "last_credit_pull_d", "term"])
df["issue_dt"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
df["last_pymnt_dt"] = pd.to_datetime(df["last_pymnt_d"], format="%b-%Y", errors="coerce")
df["last_credit_pull_dt"] = pd.to_datetime(df["last_credit_pull_d"], format="%b-%Y", errors="coerce")
df["issue_year"] = df["issue_dt"].dt.year

SNAPSHOT = df["last_credit_pull_dt"].max()  # 2019-03-01, proxy for dataset "as of" date
df["age_months_at_snapshot"] = (SNAPSHOT.year - df["issue_dt"].dt.year) * 12 + (SNAPSHOT.month - df["issue_dt"].dt.month)

df["bucket"] = "other"
df.loc[df["loan_status"].isin(BAD_STATUSES), "bucket"] = "bad"
df.loc[df["loan_status"].isin(GOOD_STATUSES), "bucket"] = "good_resolved"
df.loc[df["loan_status"].isin(OPEN_STATUSES), "bucket"] = "still_open"

# --- Evidence 1: population composition by vintage (full raw population) ---
composition = (
    df.groupby(["issue_year", "bucket"]).size().unstack(fill_value=0)
)
composition["total"] = composition.sum(axis=1)
for col in ["bad", "good_resolved", "still_open"]:
    if col not in composition.columns:
        composition[col] = 0
    composition[f"{col}_pct"] = composition[col] / composition["total"]
composition = composition.reset_index()
composition.to_csv(f"{METRICS_DIR}/censoring_composition.csv", index=False)

# --- Evidence 2: cumulative default rate by fixed loan age ---
# months_to_bad approximates when a bad loan actually went bad (last payment
# before it stopped performing); only meaningful for bad-terminal loans.
df["months_to_bad"] = (df["last_pymnt_dt"].dt.year - df["issue_dt"].dt.year) * 12 + (
    df["last_pymnt_dt"].dt.month - df["issue_dt"].dt.month
)

AGE_BANDS = [6, 9, 12]  # only bands with real 2018 coverage given the Mar-2019 snapshot
age_records = []
for age_x in AGE_BANDS:
    cohort = df[df["age_months_at_snapshot"] >= age_x].copy()
    cohort["defaulted_by_age_x"] = (
        (cohort["bucket"] == "bad") & (cohort["months_to_bad"] <= age_x)
    ).astype(int)
    by_vintage = (
        cohort.groupby("issue_year")
        .agg(n=("defaulted_by_age_x", "size"), default_rate_by_age=("defaulted_by_age_x", "mean"))
        .reset_index()
    )
    by_vintage["age_band_months"] = age_x
    age_records.append(by_vintage)
age_curve = pd.concat(age_records, ignore_index=True)
age_curve.to_csv(f"{METRICS_DIR}/censoring_age_curve.csv", index=False)

# --- Figure: age-matched default rate curves per vintage ---
fig, ax = plt.subplots(figsize=(9, 6))
for age_x in AGE_BANDS:
    sub = age_curve[age_curve["age_band_months"] == age_x]
    ax.plot(sub["issue_year"], sub["default_rate_by_age"], marker="o", label=f"Default rate by age {age_x}mo")
ax.set_xlabel("issue_year")
ax.set_ylabel("Cumulative default rate at fixed loan age")
ax.set_title("Age-matched vintage comparison — does 2018 still look anomalous?")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/censoring_age_curve.png", dpi=150)

# --- Summary ---
print("=" * 80)
print(f"SNAPSHOT DATE (max last_credit_pull_d): {SNAPSHOT.date()}")
print("=" * 80)
print()
print("Population composition by vintage (full raw population, % still open vs. resolved):")
print(composition[["issue_year", "total", "bad", "good_resolved", "still_open", "still_open_pct"]].to_string(index=False))
print()
print("Cumulative default rate at fixed loan age, by vintage:")
print(age_curve.pivot(index="issue_year", columns="age_band_months", values="default_rate_by_age").to_string())
print()
print("For reference — full-maturity (current, Phase-1-style) default rate by vintage was:")
full_maturity = df[df["bucket"].isin(["bad", "good_resolved"])].groupby("issue_year").apply(
    lambda g: (g["bucket"] == "bad").mean()
)
print(full_maturity.to_string())
print()
print(f"Saved: {METRICS_DIR}/censoring_composition.csv")
print(f"Saved: {METRICS_DIR}/censoring_age_curve.csv")
print(f"Saved: {FIGURES_DIR}/censoring_age_curve.png")
