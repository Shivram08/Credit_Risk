"""
Phase 1 — Spark feature pipeline.

Loads the raw LendingClub CSV, derives the binary default target from
loan_status, builds an origination-time-only feature table (see CLAUDE.md
allowlist), and writes it to data/processed/ as parquet partitioned by
issue_year for downstream vintage-based splitting (Phase 2+).

Known dataset deviation from docs/LCDataDictionary.xlsx: this extract has no
fico_range_low / fico_range_high / last_fico_range_* columns at all (145
columns total, confirmed by full header dump). FICO is therefore dropped
from the feature set; grade/sub_grade (LendingClub's own underwriting tiers,
which are themselves FICO-derived) serve as the origination-time
credit-quality proxy. See docs/model_governance.md for the full writeup.
"""
import os

os.environ.setdefault("JAVA_HOME", "C:/Program Files/Microsoft/jdk-17.0.20.8-hotspot")
os.environ.setdefault("HADOOP_HOME", "C:/hadoop")
os.environ["PATH"] = "C:/hadoop/bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RAW_PATH = "e:/credit_risk/data/raw/loan.csv"
OUT_PATH = "e:/credit_risk/data/processed/lendingclub_features"

BAD_STATUSES = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]
GOOD_STATUSES = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
EXCLUDED_STATUSES = ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)", "Issued"]

spark = (
    SparkSession.builder.appName("lendingclub-feature-pipeline")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

raw = spark.read.csv(RAW_PATH, header=True, inferSchema=False, escape='"')
n_raw = raw.count()

# ---------------------------------------------------------------------------
# Target derivation
# ---------------------------------------------------------------------------
# Judgment call: the two legacy "Does not meet the credit policy. Status:X"
# labels are pre-2010 loans LendingClub flagged as not meeting its *then*
# credit policy, but the substantive outcome is still Fully Paid / Charged
# Off — mapped to the same target as their base status rather than excluded.
labeled = raw.withColumn(
    "target",
    F.when(F.col("loan_status").isin(BAD_STATUSES), F.lit(1))
    .when(F.col("loan_status").isin(GOOD_STATUSES), F.lit(0))
    .otherwise(F.lit(None).cast("int")),
)
status_counts = raw.groupBy("loan_status").count().collect()

modeled = labeled.filter(F.col("target").isNotNull())
n_excluded = n_raw - modeled.count()

# ---------------------------------------------------------------------------
# Vintage columns (issue_d) — kept for OOT splitting, NEVER used as a feature
# ---------------------------------------------------------------------------
modeled = (
    modeled.withColumn("issue_date", F.to_date(F.col("issue_d"), "MMM-yyyy"))
    .withColumn("issue_year", F.year("issue_date"))
    .withColumn("issue_yq", F.concat(F.col("issue_year"), F.lit("Q"), F.quarter("issue_date")))
)

# ---------------------------------------------------------------------------
# earliest_cr_line -> credit history length in months
# ---------------------------------------------------------------------------
modeled = modeled.withColumn(
    "earliest_cr_line_date", F.to_date(F.col("earliest_cr_line"), "MMM-yyyy")
)
n_before_crline_filter = modeled.count()
modeled = modeled.filter(F.col("earliest_cr_line_date").isNotNull())
n_dropped_crline_null = n_before_crline_filter - modeled.count()

modeled = modeled.withColumn(
    "credit_hist_months_raw",
    F.floor(F.months_between(F.col("issue_date"), F.col("earliest_cr_line_date"))).cast("int"),
)
modeled = modeled.withColumn(
    "credit_hist_negative_flag", F.col("credit_hist_months_raw") < 0
).withColumn(
    "credit_hist_months",
    F.when(F.col("credit_hist_months_raw") < 0, F.lit(0)).otherwise(F.col("credit_hist_months_raw")),
)

# ---------------------------------------------------------------------------
# Loan terms
# ---------------------------------------------------------------------------
modeled = (
    modeled.withColumn("term_months", F.regexp_extract(F.col("term"), r"(\d+)", 1).cast("int"))
    .withColumn("int_rate", F.col("int_rate").cast("double"))
    .withColumn("installment", F.col("installment").cast("double"))
    .withColumn("loan_amnt", F.col("loan_amnt").cast("double"))
    .withColumn("funded_amnt", F.col("funded_amnt").cast("double"))
)

# ---------------------------------------------------------------------------
# annual_inc -> loan-to-income ratio
# ---------------------------------------------------------------------------
modeled = modeled.withColumn("annual_inc", F.col("annual_inc").cast("double"))
modeled = modeled.withColumn(
    "annual_inc_nonpositive_flag", (F.col("annual_inc").isNull()) | (F.col("annual_inc") <= 0)
)
modeled = modeled.withColumn(
    "loan_to_income",
    F.when(F.col("annual_inc_nonpositive_flag"), F.lit(None).cast("double")).otherwise(
        F.col("loan_amnt") / F.col("annual_inc")
    ),
)

# ---------------------------------------------------------------------------
# dti — clean + bucket. Judgment call: dti < 0 treated as invalid -> null;
# dti > 100 treated as a data-entry outlier (LC's own sentinel value of 999
# appears in the raw data) and capped at 100, with a flag so the cap is
# auditable rather than silently applied.
# ---------------------------------------------------------------------------
modeled = modeled.withColumn("dti_raw", F.col("dti").cast("double"))
modeled = (
    modeled.withColumn("dti_missing_flag", F.col("dti_raw").isNull())
    # coalesce to False when dti_raw is null: SQL three-valued logic would
    # otherwise make "dti_raw < 0" / "dti_raw > 100" evaluate to NULL (not
    # False) when dti_raw itself is null, silently turning a boolean flag
    # into a tri-state column. Missing/invalid/capped must be mutually
    # exclusive, so a missing value is by definition not invalid or capped.
    .withColumn("dti_invalid_flag", F.coalesce(F.col("dti_raw") < 0, F.lit(False)))
    .withColumn("dti_capped_flag", F.coalesce(F.col("dti_raw") > 100, F.lit(False)))
    .withColumn(
        "dti_clean",
        F.when(F.col("dti_raw").isNull(), F.lit(None).cast("double"))
        .when(F.col("dti_raw") < 0, F.lit(None).cast("double"))
        .when(F.col("dti_raw") > 100, F.lit(100.0))
        .otherwise(F.col("dti_raw")),
    )
    .withColumn(
        "dti_bucket",
        F.when(F.col("dti_clean").isNull(), F.lit("Missing"))
        .when(F.col("dti_clean") < 10, F.lit("<10"))
        .when(F.col("dti_clean") < 20, F.lit("10-20"))
        .when(F.col("dti_clean") < 30, F.lit("20-30"))
        .when(F.col("dti_clean") < 40, F.lit("30-40"))
        .otherwise(F.lit("40+")),
    )
)

# ---------------------------------------------------------------------------
# emp_length -> numeric years
# ---------------------------------------------------------------------------
modeled = modeled.withColumn(
    "emp_length_years",
    F.when(F.col("emp_length").isNull() | (F.trim(F.col("emp_length")) == "n/a"), F.lit(None).cast("int"))
    .when(F.col("emp_length") == "< 1 year", F.lit(0))
    .when(F.col("emp_length") == "10+ years", F.lit(10))
    .otherwise(F.regexp_extract(F.col("emp_length"), r"(\d+)", 1).cast("int")),
).withColumn("emp_length_missing", F.col("emp_length_years").isNull())

# ---------------------------------------------------------------------------
# Credit bureau snapshot fields
# ---------------------------------------------------------------------------
modeled = (
    modeled.withColumn("open_acc", F.col("open_acc").cast("int"))
    .withColumn("total_acc", F.col("total_acc").cast("int"))
    .withColumn("revol_bal", F.col("revol_bal").cast("double"))
    .withColumn("revol_util_raw", F.col("revol_util").cast("double"))
    .withColumn("revol_util_missing", F.col("revol_util_raw").isNull())
    .withColumn("delinq_2yrs", F.col("delinq_2yrs").cast("int"))
    .withColumn("inq_last_6mths", F.col("inq_last_6mths").cast("int"))
    .withColumn("pub_rec", F.col("pub_rec").cast("int"))
)

# pub_rec_bankruptcies / mort_acc: rare nulls (~0.06% / ~2.2%) imputed to 0
# (i.e. "no bankruptcy / mortgage on file") with an explicit missing flag so
# the imputation is auditable rather than silently baked in.
modeled = (
    modeled.withColumn("pub_rec_bankruptcies_raw", F.col("pub_rec_bankruptcies").cast("int"))
    .withColumn("pub_rec_bankruptcies_missing", F.col("pub_rec_bankruptcies_raw").isNull())
    .withColumn(
        "pub_rec_bankruptcies",
        F.when(F.col("pub_rec_bankruptcies_raw").isNull(), F.lit(0)).otherwise(F.col("pub_rec_bankruptcies_raw")),
    )
    .withColumn("mort_acc_raw", F.col("mort_acc").cast("int"))
    .withColumn("mort_acc_missing", F.col("mort_acc_raw").isNull())
    .withColumn("mort_acc", F.when(F.col("mort_acc_raw").isNull(), F.lit(0)).otherwise(F.col("mort_acc_raw")))
)

# mths_since_last_delinq: null is structural (verified against delinq_2yrs —
# null-group avg delinq_2yrs ~0.007 vs ~0.62 for non-null), i.e. null means
# "never delinquent," not "unknown." Bucketed rather than imputed as a number
# so that meaning isn't collapsed into an arbitrary numeric fill value.
modeled = modeled.withColumn("mths_since_last_delinq", F.col("mths_since_last_delinq").cast("int")).withColumn(
    "delinq_recency_bucket",
    F.when(F.col("mths_since_last_delinq").isNull(), F.lit("Never"))
    .when(F.col("mths_since_last_delinq") <= 12, F.lit("0-12mo"))
    .when(F.col("mths_since_last_delinq") <= 24, F.lit("12-24mo"))
    .when(F.col("mths_since_last_delinq") <= 60, F.lit("24-60mo"))
    .otherwise(F.lit("60mo+")),
)

# zip_code -> 3-digit prefix as a clean string category
modeled = modeled.withColumn("zip3", F.substring(F.col("zip_code"), 1, 3))

# ---------------------------------------------------------------------------
# Final column selection
# ---------------------------------------------------------------------------
final_cols = [
    "target",
    "loan_status",
    # vintage — NOT a model feature, kept for OOT splitting only
    "issue_d",
    "issue_date",
    "issue_year",
    "issue_yq",
    # loan terms
    "loan_amnt",
    "funded_amnt",
    "term_months",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "purpose",
    "application_type",
    "disbursement_method",
    # borrower financials
    "annual_inc",
    "annual_inc_nonpositive_flag",
    "loan_to_income",
    "dti_raw",
    "dti_clean",
    "dti_bucket",
    "dti_missing_flag",
    "dti_invalid_flag",
    "dti_capped_flag",
    "emp_length_years",
    "emp_length_missing",
    "home_ownership",
    "verification_status",
    "addr_state",
    "zip3",
    # credit bureau snapshot
    "earliest_cr_line_date",
    "credit_hist_months",
    "credit_hist_negative_flag",
    "open_acc",
    "total_acc",
    "revol_bal",
    "revol_util_raw",
    "revol_util_missing",
    "delinq_2yrs",
    "inq_last_6mths",
    "pub_rec",
    "pub_rec_bankruptcies",
    "pub_rec_bankruptcies_missing",
    "mort_acc",
    "mort_acc_missing",
    "mths_since_last_delinq",
    "delinq_recency_bucket",
]
final_df = modeled.select(*final_cols).cache()

n_final = final_df.count()

# ---------------------------------------------------------------------------
# Write output
# ---------------------------------------------------------------------------
final_df.write.mode("overwrite").partitionBy("issue_year").parquet(OUT_PATH)

# ---------------------------------------------------------------------------
# Summary printout
# ---------------------------------------------------------------------------
print("=" * 80)
print("TARGET DERIVATION")
print("=" * 80)
print(f"Raw row count:            {n_raw:,}")
for row in sorted(status_counts, key=lambda r: -r["count"]):
    bucket = (
        "BAD (target=1)"
        if row["loan_status"] in BAD_STATUSES
        else "GOOD (target=0)"
        if row["loan_status"] in GOOD_STATUSES
        else "EXCLUDED"
    )
    print(f"  {row['loan_status']:55s} {row['count']:>8,}  -> {bucket}")
print(f"Excluded rows (Current/Grace/Late/Issued/unmapped): {n_excluded:,}")
print(f"Rows after target derivation:                       {n_raw - n_excluded:,}")

print(f"\nRows dropped for null earliest_cr_line (can't compute credit history): {n_dropped_crline_null:,}")
print(f"FINAL row count in processed table: {n_final:,}")

print("\n" + "=" * 80)
print("OVERALL DEFAULT RATE")
print("=" * 80)
final_df.agg(F.avg("target").alias("default_rate"), F.count("target").alias("n")).show()

print("\n" + "=" * 80)
print("DEFAULT RATE BY ISSUE YEAR (vintage sanity check)")
print("=" * 80)
final_df.groupBy("issue_year").agg(
    F.count("target").alias("n_loans"), F.avg("target").alias("default_rate")
).orderBy("issue_year").show(30)

print("\n" + "=" * 80)
print("NULL / OUTLIER / IMPUTATION DIAGNOSTICS (post-filter, on final table)")
print("=" * 80)
final_df.agg(
    F.sum(F.col("dti_missing_flag").cast("int")).alias("dti_missing"),
    F.sum(F.col("dti_invalid_flag").cast("int")).alias("dti_invalid_negative"),
    F.sum(F.col("dti_capped_flag").cast("int")).alias("dti_capped_over_100"),
    F.sum(F.col("annual_inc_nonpositive_flag").cast("int")).alias("annual_inc_nonpositive"),
    F.sum(F.col("emp_length_missing").cast("int")).alias("emp_length_missing"),
    F.sum(F.col("revol_util_missing").cast("int")).alias("revol_util_missing"),
    F.sum(F.col("pub_rec_bankruptcies_missing").cast("int")).alias("pub_rec_bankruptcies_missing_imputed_0"),
    F.sum(F.col("mort_acc_missing").cast("int")).alias("mort_acc_missing_imputed_0"),
    F.sum(F.col("credit_hist_negative_flag").cast("int")).alias("credit_hist_negative_clipped_to_0"),
).show(vertical=True, truncate=False)

print("\n" + "=" * 80)
print("mort_acc_missing RATE BY ISSUE YEAR (checking if null is vintage-structural)")
print("=" * 80)
final_df.groupBy("issue_year").agg(
    F.avg(F.col("mort_acc_missing").cast("int")).alias("mort_acc_missing_rate")
).orderBy("issue_year").show(30)

final_df.unpersist()
spark.stop()
