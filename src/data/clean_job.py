"""Clean Amazon Reviews 2023 (Home and Kitchen) and keep the chosen product types.

Reads the raw review and metadata JSONL files, tags each product with a product
type from its category path, joins reviews to products, removes duplicate
reviews, creates review_id, and writes Parquet.

Usage:
  spark-submit --driver-memory 4g src/data/clean_job.py \
      --reviews <reviews.jsonl.gz> --meta <meta.jsonl.gz> --out <clean_dir>
Paths default to the values in config.json.
"""
import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (ArrayType, BooleanType, DoubleType, IntegerType,
                               LongType, StringType, StructField, StructType)

REVIEW_SCHEMA = StructType([
    StructField("rating", DoubleType()),
    StructField("title", StringType()),
    StructField("text", StringType()),
    StructField("parent_asin", StringType()),
    StructField("user_id", StringType()),
    StructField("timestamp", LongType()),
    StructField("helpful_vote", IntegerType()),
    StructField("verified_purchase", BooleanType()),
])

META_SCHEMA = StructType([
    StructField("parent_asin", StringType()),
    StructField("title", StringType()),
    StructField("store", StringType()),
    StructField("price", StringType()),
    StructField("average_rating", DoubleType()),
    StructField("rating_number", LongType()),
    StructField("categories", ArrayType(StringType())),
])


def load_config():
    root = Path(__file__).resolve().parents[2]
    with open(root / "config.json") as f:
        return json.load(f)


def clean_text(col):
    # Amazon text contains HTML line breaks; replace them and trim spaces.
    return F.trim(F.regexp_replace(F.regexp_replace(col, r"<br\s*/?>", " "), r"\s+", " "))


def main():
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--reviews", default=cfg["paths"]["raw_reviews"])
    p.add_argument("--meta", default=cfg["paths"]["raw_meta"])
    p.add_argument("--out", default=cfg["paths"]["clean_dir"])
    p.add_argument("--partitions", type=int, default=16)
    args = p.parse_args()

    spark = SparkSession.builder.appName("clean_job").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.shuffle.partitions", args.partitions)
    types = cfg["product_types"]

    # Products: tag product type from the category path.
    meta = spark.read.schema(META_SCHEMA).json(args.meta)
    path = F.concat_ws(" > ", "categories")
    product_type = F.lit(None).cast("string")
    for name, prefix in types.items():
        product_type = F.when((path == prefix) | path.startswith(prefix + " > "), F.lit(name)).otherwise(product_type)
    products = (meta
                .withColumn("product_type", product_type)
                .where(F.col("product_type").isNotNull())
                .select("parent_asin",
                        F.col("title").alias("product_title"),
                        "product_type",
                        "store",
                        F.col("price").cast("double").alias("price"),
                        "average_rating",
                        "rating_number")
                .dropDuplicates(["parent_asin"]))
    products.cache()

    # Reviews: keep only the chosen product types, clean text, dedupe, add review_id.
    # Filter with a broadcast join first, then repartition. Repartitioning before
    # the join would shuffle all 67M reviews to local disk.
    reviews = (spark.read.schema(REVIEW_SCHEMA).json(args.reviews)
               .join(F.broadcast(products.select("parent_asin", "product_type")), "parent_asin")
               .repartition(args.partitions)
               .withColumn("title", clean_text(F.col("title")))
               .withColumn("text", clean_text(F.col("text")))
               .where(F.col("text").isNotNull() & (F.length("text") > 0))
               .dropDuplicates(["user_id", "parent_asin", "timestamp"])
               .withColumn("review_id", F.substring(F.sha1(F.concat_ws(
                   "|", "user_id", "parent_asin", F.col("timestamp").cast("string"))), 1, 16))
               .select("review_id", "user_id", "parent_asin", "product_type", "rating",
                       "title", "text", "helpful_vote", "verified_purchase", "timestamp"))

    out = args.out.rstrip("/")
    products.write.mode("overwrite").parquet(f"{out}/products")
    reviews.write.mode("overwrite").partitionBy("product_type").parquet(f"{out}/reviews")

    # Small summary for the report.
    written = spark.read.parquet(f"{out}/reviews")
    stats = (written.groupBy("product_type")
             .agg(F.count("*").alias("reviews"), F.countDistinct("parent_asin").alias("products"))
             .orderBy("product_type"))
    stats.show(truncate=False)
    stats.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{out}/_stats")
    spark.stop()


if __name__ == "__main__":
    main()
