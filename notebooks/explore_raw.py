"""
Phase 1, step 1 — exploratory pass over the raw LendingClub CSV.
Prints schema, row count, null % per column, and loan_status distribution.
Not the final feature pipeline — just the sanity-check dump requested before
building feature logic.
"""
import os

os.environ.setdefault("JAVA_HOME", "C:/Program Files/Microsoft/jdk-17.0.20.8-hotspot")
os.environ.setdefault("HADOOP_HOME", "C:/hadoop")
os.environ["PATH"] = "C:/hadoop/bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RAW_PATH = "e:/credit_risk/data/raw/loan.csv"

spark = (
    SparkSession.builder.appName("lendingclub-explore")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.csv.parser.columnPruning.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv(RAW_PATH, header=True, inferSchema=False, multiLine=False, escape='"')

print("=" * 80)
print("SCHEMA")
print("=" * 80)
df.printSchema()

n_rows = df.count()
n_cols = len(df.columns)
print(f"\nROW COUNT: {n_rows:,}")
print(f"COLUMN COUNT: {n_cols}")

print("\n" + "=" * 80)
print("NULL PERCENTAGE PER COLUMN (sorted descending)")
print("=" * 80)
null_exprs = [
    F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == ""), 1).otherwise(0)).alias(c)
    for c in df.columns
]
null_counts_row = df.select(null_exprs).first()
null_pcts = sorted(
    ((c, null_counts_row[c] / n_rows * 100) for c in df.columns),
    key=lambda x: -x[1],
)
for c, pct in null_pcts:
    print(f"{c:45s} {pct:6.2f}%")

print("\n" + "=" * 80)
print("loan_status VALUE COUNTS")
print("=" * 80)
df.groupBy("loan_status").count().orderBy(F.desc("count")).show(50, truncate=False)

print("\n" + "=" * 80)
print("issue_d SAMPLE VALUES (format check)")
print("=" * 80)
df.select("issue_d").distinct().orderBy("issue_d").show(5, truncate=False)
df.select("issue_d").distinct().orderBy(F.desc("issue_d")).show(5, truncate=False)

spark.stop()
