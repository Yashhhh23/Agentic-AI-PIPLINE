"""
Project 5: Streaming Analytics with PySpark Structured Streaming
=================================================================
Simulates a real-time e-commerce event stream and computes
windowed aggregations (clicks, purchases, revenue) using
Structured Streaming with in-memory sink for demo purposes.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField,
                                StringType, DoubleType, TimestampType)
import time
import threading
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SOCKET_HOST = "localhost"
SOCKET_PORT = 9999
CHECKPOINT  = "/tmp/streaming_checkpoint"


def create_spark_session():
    return SparkSession.builder \
        .appName("StreamingAnalytics") \
        .config("spark.sql.streaming.checkpointLocation", CHECKPOINT) \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()


# ── Schema ─────────────────────────────────────────────────────────────────────

EVENT_SCHEMA = StructType([
    StructField("event_time", TimestampType(), True),
    StructField("user_id",    StringType(),    True),
    StructField("event_type", StringType(),    True),   # click | add_to_cart | purchase
    StructField("product_id", StringType(),    True),
    StructField("category",   StringType(),    True),
    StructField("amount",     DoubleType(),    True),
])


# ── Static batch simulation (no socket needed for demo) ────────────────────────

def run_batch_simulation(spark):
    """
    Demonstrates windowed aggregations on a static DataFrame.
    In production replace with:
        spark.readStream.format("kafka") ...
    or:
        spark.readStream.format("socket") ...
    """
    logger.info("Running batch simulation of streaming logic...")

    from datetime import datetime, timedelta

    base = datetime(2024, 3, 1, 10, 0, 0)
    events = [
        (base,                          "u1", "click",       "p101", "Electronics", 0.0),
        (base + timedelta(minutes=1),   "u2", "click",       "p202", "Clothing",    0.0),
        (base + timedelta(minutes=2),   "u1", "add_to_cart", "p101", "Electronics", 0.0),
        (base + timedelta(minutes=3),   "u1", "purchase",    "p101", "Electronics", 299.99),
        (base + timedelta(minutes=5),   "u3", "click",       "p303", "Home",        0.0),
        (base + timedelta(minutes=6),   "u2", "purchase",    "p202", "Clothing",     89.50),
        (base + timedelta(minutes=8),   "u3", "add_to_cart", "p303", "Home",         0.0),
        (base + timedelta(minutes=9),   "u4", "click",       "p101", "Electronics",  0.0),
        (base + timedelta(minutes=11),  "u3", "purchase",    "p303", "Home",        149.99),
        (base + timedelta(minutes=12),  "u4", "purchase",    "p101", "Electronics", 299.99),
        (base + timedelta(minutes=15),  "u5", "click",       "p404", "Electronics",  0.0),
        (base + timedelta(minutes=16),  "u5", "purchase",    "p404", "Electronics", 599.00),
    ]

    df = spark.createDataFrame(events, EVENT_SCHEMA)
    return df


def windowed_revenue(df):
    """5-minute tumbling window revenue by category."""
    logger.info("--- Windowed Revenue by Category (5-min tumbling) ---")
    result = df.filter(F.col("event_type") == "purchase") \
               .groupBy(
                   F.window("event_time", "10 minutes"),
                   "category"
               ) \
               .agg(
                   F.count("*").alias("purchases"),
                   F.round(F.sum("amount"), 2).alias("revenue")
               ) \
               .select(
                   F.col("window.start").alias("window_start"),
                   F.col("window.end").alias("window_end"),
                   "category", "purchases", "revenue"
               ) \
               .orderBy("window_start", "category")
    result.show(truncate=False)
    return result


def funnel_analysis(df):
    """Conversion funnel: click → add_to_cart → purchase."""
    logger.info("--- Funnel Analysis ---")
    funnel = df.groupBy("event_type") \
               .agg(F.countDistinct("user_id").alias("unique_users"),
                    F.count("*").alias("total_events")) \
               .orderBy(F.desc("total_events"))
    funnel.show()

    clicks    = df.filter(F.col("event_type") == "click").select("user_id").distinct()
    purchases = df.filter(F.col("event_type") == "purchase").select("user_id").distinct()
    converted = clicks.join(purchases, "user_id").count()
    total     = clicks.count()

    logger.info(f"Conversion rate (click→purchase): {converted}/{total} = {converted/total:.1%}")
    return funnel


def top_products(df):
    logger.info("--- Top Products by Revenue ---")
    result = df.filter(F.col("event_type") == "purchase") \
               .groupBy("product_id", "category") \
               .agg(F.count("*").alias("purchases"),
                    F.round(F.sum("amount"), 2).alias("revenue")) \
               .orderBy(F.desc("revenue"))
    result.show()
    return result


def session_activity(df):
    """Events per user session."""
    logger.info("--- User Activity Summary ---")
    result = df.groupBy("user_id") \
               .agg(F.count("*").alias("total_events"),
                    F.countDistinct("event_type").alias("event_types"),
                    F.round(F.sum("amount"), 2).alias("total_spend")) \
               .orderBy(F.desc("total_spend"))
    result.show()
    return result


def main():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    logger.info("Starting streaming analytics simulation...")
    df = run_batch_simulation(spark)
    df.cache()

    logger.info(f"Total events: {df.count()}")
    df.show(5)

    windowed_revenue(df)
    funnel_analysis(df)
    top_products(df)
    session_activity(df)

    # ── How to run REAL Structured Streaming (Kafka) ──────────────────────────
    logger.info("""
    ── Real Streaming (Kafka) Template ──────────────────────────────
    stream_df = (spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("subscribe", "ecommerce_events")
        .load()
        .selectExpr("CAST(value AS STRING) as json_str")
        .select(F.from_json("json_str", EVENT_SCHEMA).alias("data"))
        .select("data.*"))

    query = (stream_df
        .groupBy(F.window("event_time", "5 minutes"), "category")
        .agg(F.sum("amount").alias("revenue"))
        .writeStream
        .outputMode("update")
        .format("console")
        .start())

    query.awaitTermination()
    ─────────────────────────────────────────────────────────────────
    """)

    spark.stop()
    logger.info("Streaming analytics complete.")


if __name__ == "__main__":
    main()
