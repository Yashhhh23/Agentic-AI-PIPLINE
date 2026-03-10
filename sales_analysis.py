"""
Project 1: Sales Data Analysis with PySpark
============================================
Analyzes sales data to extract KPIs, trends, and top performers.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, DateType
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_spark_session(app_name="SalesAnalysis"):
    return SparkSession.builder \
        .appName(app_name) \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()


def generate_sample_data(spark):
    """Generate sample sales data for demonstration."""
    data = [
        ("2024-01-05", "Alice",   "Electronics", "Laptop",     1200.00, 3),
        ("2024-01-10", "Bob",     "Clothing",    "Jacket",       89.99, 5),
        ("2024-01-15", "Alice",   "Electronics", "Phone",       799.00, 2),
        ("2024-02-03", "Charlie", "Electronics", "Tablet",      499.00, 4),
        ("2024-02-14", "Bob",     "Clothing",    "Shoes",       120.00, 6),
        ("2024-02-20", "Alice",   "Home",        "Blender",      59.99, 8),
        ("2024-03-01", "Charlie", "Electronics", "Laptop",     1200.00, 2),
        ("2024-03-15", "Bob",     "Home",        "Coffee Maker", 79.99, 3),
        ("2024-03-22", "Alice",   "Clothing",    "Dress",        55.00, 7),
        ("2024-04-05", "Charlie", "Home",        "Vacuum",      199.99, 2),
        ("2024-04-18", "Bob",     "Electronics", "Headphones",  149.99, 5),
        ("2024-04-25", "Alice",   "Electronics", "Monitor",     329.00, 3),
    ]
    schema = StructType([
        StructField("sale_date",  StringType(),  True),
        StructField("salesperson",StringType(),  True),
        StructField("category",   StringType(),  True),
        StructField("product",    StringType(),  True),
        StructField("unit_price", DoubleType(),  True),
        StructField("quantity",   IntegerType(), True),
    ])
    df = spark.createDataFrame(data, schema)
    return df.withColumn("sale_date", F.to_date("sale_date")) \
             .withColumn("revenue",   F.col("unit_price") * F.col("quantity"))


def monthly_revenue(df):
    logger.info("--- Monthly Revenue ---")
    result = df.withColumn("month", F.date_format("sale_date", "yyyy-MM")) \
               .groupBy("month") \
               .agg(F.round(F.sum("revenue"), 2).alias("total_revenue"),
                    F.count("*").alias("num_transactions")) \
               .orderBy("month")
    result.show()
    return result


def top_salespeople(df):
    logger.info("--- Top Salespeople ---")
    window = Window.orderBy(F.desc("total_revenue"))
    result = df.groupBy("salesperson") \
               .agg(F.round(F.sum("revenue"), 2).alias("total_revenue"),
                    F.sum("quantity").alias("units_sold")) \
               .withColumn("rank", F.rank().over(window))
    result.show()
    return result


def category_breakdown(df):
    logger.info("--- Category Breakdown ---")
    total = df.agg(F.sum("revenue").alias("grand_total")).collect()[0]["grand_total"]
    result = df.groupBy("category") \
               .agg(F.round(F.sum("revenue"), 2).alias("revenue"),
                    F.count("*").alias("transactions")) \
               .withColumn("pct_of_total", F.round(F.col("revenue") / total * 100, 1)) \
               .orderBy(F.desc("revenue"))
    result.show()
    return result


def yoy_growth(df):
    logger.info("--- Quarter-over-Quarter Revenue ---")
    result = df.withColumn("quarter", F.concat(
                    F.year("sale_date"), F.lit("-Q"), F.quarter("sale_date"))) \
               .groupBy("quarter") \
               .agg(F.round(F.sum("revenue"), 2).alias("revenue")) \
               .orderBy("quarter")
    result.show()
    return result


def main():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    logger.info("Loading sales data...")
    df = generate_sample_data(spark)
    df.cache()

    logger.info(f"Total records: {df.count()}")
    df.printSchema()
    df.show(5)

    monthly_revenue(df)
    top_salespeople(df)
    category_breakdown(df)
    yoy_growth(df)

    spark.stop()
    logger.info("Sales analysis complete.")


if __name__ == "__main__":
    main()
