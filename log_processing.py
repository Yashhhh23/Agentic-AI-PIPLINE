"""
Project 2: Web Server Log Processing with PySpark
==================================================
Parses and analyzes web server logs to detect errors,
traffic patterns, and suspicious IPs.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LOG_PATTERN = r'^(\S+) \S+ \S+ \[([^\]]+)\] "(\S+) (\S+) \S+" (\d{3}) (\d+|-)'


def create_spark_session():
    return SparkSession.builder \
        .appName("WebLogProcessing") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()


def generate_sample_logs(spark):
    """Simulate raw web server log lines."""
    logs = [
        ('192.168.1.1 - - [10/Jan/2024:08:01:00 +0000] "GET /home HTTP/1.1" 200 1024',),
        ('192.168.1.2 - - [10/Jan/2024:08:02:00 +0000] "POST /login HTTP/1.1" 401 256',),
        ('10.0.0.5   - - [10/Jan/2024:08:03:00 +0000] "GET /api/data HTTP/1.1" 200 4096',),
        ('192.168.1.1 - - [10/Jan/2024:08:04:00 +0000] "GET /about HTTP/1.1" 200 512',),
        ('10.0.0.99  - - [10/Jan/2024:08:05:00 +0000] "GET /admin HTTP/1.1" 403 128',),
        ('10.0.0.99  - - [10/Jan/2024:08:05:10 +0000] "GET /admin HTTP/1.1" 403 128',),
        ('10.0.0.99  - - [10/Jan/2024:08:05:20 +0000] "GET /admin HTTP/1.1" 403 128',),
        ('192.168.1.3 - - [10/Jan/2024:08:06:00 +0000] "GET /missing HTTP/1.1" 404 64',),
        ('192.168.1.4 - - [10/Jan/2024:08:07:00 +0000] "GET /home HTTP/1.1" 500 0',),
        ('192.168.1.2 - - [10/Jan/2024:08:08:00 +0000] "POST /login HTTP/1.1" 200 512',),
        ('10.0.0.5   - - [10/Jan/2024:08:09:00 +0000] "GET /api/users HTTP/1.1" 200 8192',),
        ('192.168.1.1 - - [10/Jan/2024:09:00:00 +0000] "GET /home HTTP/1.1" 200 1024',),
        ('10.0.0.99  - - [10/Jan/2024:09:01:00 +0000] "GET /admin HTTP/1.1" 403 128',),
        ('192.168.1.5 - - [10/Jan/2024:09:05:00 +0000] "DELETE /api/item HTTP/1.1" 405 64',),
    ]
    schema = StructType([StructField("raw_log", StringType(), True)])
    return spark.createDataFrame(logs, schema)


def parse_logs(df):
    """Extract fields from raw log lines using regex."""
    return df.select(
        F.regexp_extract("raw_log", LOG_PATTERN, 1).alias("ip"),
        F.regexp_extract("raw_log", LOG_PATTERN, 2).alias("timestamp"),
        F.regexp_extract("raw_log", LOG_PATTERN, 3).alias("method"),
        F.regexp_extract("raw_log", LOG_PATTERN, 4).alias("endpoint"),
        F.regexp_extract("raw_log", LOG_PATTERN, 5).cast(IntegerType()).alias("status_code"),
        F.regexp_extract("raw_log", LOG_PATTERN, 6).alias("bytes_sent"),
    ).filter(F.col("ip") != "")


def traffic_by_status(df):
    logger.info("--- Traffic by Status Code ---")
    result = df.groupBy("status_code") \
               .agg(F.count("*").alias("count")) \
               .withColumn("status_class",
                    F.when(F.col("status_code") < 300, "2xx Success")
                     .when(F.col("status_code") < 400, "3xx Redirect")
                     .when(F.col("status_code") < 500, "4xx Client Error")
                     .otherwise("5xx Server Error")) \
               .orderBy("status_code")
    result.show()
    return result


def top_endpoints(df):
    logger.info("--- Top Endpoints ---")
    result = df.groupBy("endpoint") \
               .agg(F.count("*").alias("hits"),
                    F.countDistinct("ip").alias("unique_ips")) \
               .orderBy(F.desc("hits"))
    result.show()
    return result


def suspicious_ips(df, threshold=3):
    """Flag IPs with repeated 4xx/5xx errors."""
    logger.info(f"--- Suspicious IPs (>{threshold} errors) ---")
    result = df.filter(F.col("status_code") >= 400) \
               .groupBy("ip") \
               .agg(F.count("*").alias("error_count")) \
               .filter(F.col("error_count") > threshold) \
               .orderBy(F.desc("error_count"))
    result.show()
    return result


def hourly_traffic(df):
    logger.info("--- Hourly Traffic ---")
    result = df.withColumn("hour",
                    F.regexp_extract("timestamp", r":(\d{2}):", 1)) \
               .groupBy("hour") \
               .agg(F.count("*").alias("requests")) \
               .orderBy("hour")
    result.show()
    return result


def main():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    logger.info("Ingesting raw log data...")
    raw_df = generate_sample_logs(spark)

    logger.info("Parsing log entries...")
    parsed_df = parse_logs(raw_df)
    parsed_df.cache()
    parsed_df.show(5)

    traffic_by_status(parsed_df)
    top_endpoints(parsed_df)
    suspicious_ips(parsed_df, threshold=2)
    hourly_traffic(parsed_df)

    spark.stop()
    logger.info("Log processing complete.")


if __name__ == "__main__":
    main()
