import os

os.environ.setdefault("JAVA_HOME", "C:/Program Files/Microsoft/jdk-17.0.20.8-hotspot")
os.environ.setdefault("HADOOP_HOME", "C:/hadoop")
os.environ["PATH"] = "C:/hadoop/bin;" + os.environ["PATH"]

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RAW_PATH = "e:/credit_risk/data/raw/loan.csv"

spark = (
    SparkSession.builder.appName("lendingclub-explore2")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

df = df = spark.read.csv(RAW_PATH, header=True, inferSchema=False, escape='"')

print("--- dti (raw string) stats ---")
dti_d = df.withColumn("dti_d", F.col("dti").cast("double"))
dti_d.select(
    F.min("dti_d"), F.max("dti_d"),
    F.expr("percentile_approx(dti_d, 0.01)").alias("p01"),
    F.expr("percentile_approx(dti_d, 0.5)").alias("p50"),
    F.expr("percentile_approx(dti_d, 0.99)").alias("p99"),
    F.expr("percentile_approx(dti_d, 0.999)").alias("p999"),
).show()
print("count dti > 100:", dti_d.filter(F.col("dti_d") > 100).count())
print("count dti < 0:", dti_d.filter(F.col("dti_d") < 0).count())

print("\n--- emp_length distinct ---")
df.groupBy("emp_length").count().orderBy(F.desc("count")).show(20, truncate=False)

print("\n--- term distinct ---")
df.groupBy("term").count().show(10, truncate=False)

print("\n--- home_ownership distinct ---")
df.groupBy("home_ownership").count().orderBy(F.desc("count")).show(10, truncate=False)

print("\n--- verification_status distinct ---")
df.groupBy("verification_status").count().show(10, truncate=False)

print("\n--- application_type distinct ---")
df.groupBy("application_type").count().show(10, truncate=False)

print("\n--- disbursement_method distinct ---")
df.groupBy("disbursement_method").count().show(10, truncate=False)

print("\n--- purpose distinct ---")
df.groupBy("purpose").count().orderBy(F.desc("count")).show(20, truncate=False)

print("\n--- zip_code sample ---")
df.select("zip_code").distinct().show(10, truncate=False)

print("\n--- int_rate / revol_util sample raw strings ---")
df.select("int_rate", "revol_util").show(5, truncate=False)

print("\n--- annual_inc stats ---")
inc_d = df.withColumn("inc_d", F.col("annual_inc").cast("double"))
inc_d.select(
    F.min("inc_d"), F.max("inc_d"),
    F.expr("percentile_approx(inc_d, 0.5)").alias("p50"),
    F.expr("percentile_approx(inc_d, 0.99)").alias("p99"),
).show()
print("count annual_inc == 0:", inc_d.filter(F.col("inc_d") == 0).count())
print("count annual_inc is null:", inc_d.filter(F.col("inc_d").isNull()).count())

print("\n--- mths_since_last_delinq: null means never delinquent? sanity check against delinq_2yrs ---")
df.withColumn("msld_null", F.col("mths_since_last_delinq").isNull()).groupBy("msld_null").agg(
    F.avg(F.col("delinq_2yrs").cast("double")).alias("avg_delinq_2yrs")
).show()

print("\n--- earliest_cr_line sample + format check ---")
df.select("earliest_cr_line").distinct().orderBy("earliest_cr_line").show(5, truncate=False)

print("\n--- pub_rec_bankruptcies / mort_acc distinct (small ints, check for weirdness) ---")
df.groupBy("pub_rec_bankruptcies").count().orderBy(F.desc("count")).show(10, truncate=False)

spark.stop()
