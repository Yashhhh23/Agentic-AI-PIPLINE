"""
Project 3: ETL Pipeline with PySpark
======================================
Extracts raw customer/order data, applies transformations
(cleaning, enrichment, deduplication), and loads to Parquet.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField,
                                StringType, DoubleType, IntegerType)
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "/tmp/etl_output"


def create_spark_session():
    return SparkSession.builder \
        .appName("ETL_Pipeline") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()


# ── Extract ────────────────────────────────────────────────────────────────────

def extract_customers(spark):
    """Simulate a raw customers source (could be CSV/DB in production)."""
    data = [
        (1, "Alice Smith",   "alice@email.com",  "New York",    "NY", "USA"),
        (2, "bob jones",     "BOB@EMAIL.COM",    "los angeles", "CA", "USA"),
        (3, "Charlie Brown", "charlie@email.com","Chicago",     "IL", "USA"),
        (4, "Alice Smith",   "alice@email.com",  "New York",    "NY", "USA"),  # duplicate
        (5, "Diana Prince",  None,               "Houston",     "TX", "USA"),  # missing email
        (6, "Eve Adams",     "eve@email.com",    "Phoenix",     "AZ", "USA"),
    ]
    schema = StructType([
        StructField("customer_id", IntegerType(), True),
        StructField("full_name",   StringType(),  True),
        StructField("email",       StringType(),  True),
        StructField("city",        StringType(),  True),
        StructField("state",       StringType(),  True),
        StructField("country",     StringType(),  True),
    ])
    return spark.createDataFrame(data, schema)


def extract_orders(spark):
    data = [
        (101, 1, "2024-01-10", 250.00, "completed"),
        (102, 2, "2024-01-12", 89.50,  "completed"),
        (103, 1, "2024-02-01", 540.00, "completed"),
        (104, 3, "2024-02-14", 30.00,  "cancelled"),
        (105, 6, "2024-03-01", 199.99, "completed"),
        (106, 2, "2024-03-05", None,   "pending"),    # missing amount
        (107, 5, "2024-03-10", 75.00,  "completed"),
    ]
    schema = StructType([
        StructField("order_id",    IntegerType(), True),
        StructField("customer_id", IntegerType(), True),
        StructField("order_date",  StringType(),  True),
        StructField("amount",      DoubleType(),  True),
        StructField("status",      StringType(),  True),
    ])
    return spark.createDataFrame(data, schema)


# ── Transform ──────────────────────────────────────────────────────────────────

def clean_customers(df):
    logger.info("Cleaning customers...")
    return df \
        .dropDuplicates(["email"]) \
        .filter(F.col("email").isNotNull()) \
        .withColumn("full_name", F.initcap(F.trim(F.col("full_name")))) \
        .withColumn("email",     F.lower(F.trim(F.col("email")))) \
        .withColumn("city",      F.initcap(F.trim(F.col("city"))))


def clean_orders(df):
    logger.info("Cleaning orders...")
    return df \
        .filter(F.col("amount").isNotNull()) \
        .filter(F.col("status") != "cancelled") \
        .withColumn("order_date", F.to_date("order_date")) \
        .withColumn("amount",     F.round(F.col("amount"), 2))


def enrich_and_join(customers_df, orders_df):
    logger.info("Joining and enriching data...")
    joined = customers_df.join(orders_df, "customer_id", "left")

    return joined \
        .withColumn("order_year",  F.year("order_date")) \
        .withColumn("order_month", F.month("order_date")) \
        .withColumn("amount_bucket",
            F.when(F.col("amount") < 50,   "low")
             .when(F.col("amount") < 200,  "medium")
             .otherwise("high")) \
        .withColumn("etl_timestamp", F.current_timestamp())


# ── Load ───────────────────────────────────────────────────────────────────────

def load_to_parquet(df, path):
    logger.info(f"Writing output to {path}...")
    os.makedirs(path, exist_ok=True)
    df.write.mode("overwrite").partitionBy("order_year", "order_month") \
      .parquet(path)
    logger.info("Write complete.")


def generate_summary(df):
    logger.info("--- ETL Summary ---")
    df.groupBy("state", "amount_bucket") \
      .agg(F.count("order_id").alias("orders"),
           F.round(F.sum("amount"), 2).alias("revenue")) \
      .orderBy("state", "amount_bucket") \
      .show()


def main():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    # Extract
    raw_customers = extract_customers(spark)
    raw_orders    = extract_orders(spark)

    logger.info(f"Raw customers: {raw_customers.count()}, Raw orders: {raw_orders.count()}")

    # Transform
    clean_cust   = clean_customers(raw_customers)
    clean_ord    = clean_orders(raw_orders)
    enriched_df  = enrich_and_join(clean_cust, clean_ord)

    enriched_df.printSchema()
    enriched_df.show(truncate=False)

    # Load
    load_to_parquet(enriched_df, f"{OUTPUT_DIR}/customer_orders")

    # Summary
    generate_summary(enriched_df)

    # Verify load
    logger.info("Verifying loaded data...")
    loaded = spark.read.parquet(f"{OUTPUT_DIR}/customer_orders")
    logger.info(f"Loaded record count: {loaded.count()}")

    spark.stop()
    logger.info("ETL pipeline complete.")


if __name__ == "__main__":
    main()
