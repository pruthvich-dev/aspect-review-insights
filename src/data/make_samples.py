"""Build the shared samples from the cleaned Parquet.

dev_sample:  random reviews per product type, for building and testing code (Parquet).
label_pool:  reviews per product type for LLM labeling and hand labeling (CSV, one per type).
             Spread evenly across star ratings so negative reviews are not drowned out,
             and limited to reviews with enough text to mention aspects.
             label_pool and dev_sample do not overlap.

Usage:
  spark-submit --driver-memory 4g src/data/make_samples.py --clean <clean_dir> --out <samples_dir>
"""
import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession, Window, functions as F

SEED = 42


def main():
    root = Path(__file__).resolve().parents[2]
    cfg = json.load(open(root / "config.json"))
    p = argparse.ArgumentParser()
    p.add_argument("--clean", default=cfg["paths"]["clean_dir"])
    p.add_argument("--out", required=True)
    p.add_argument("--dev-per-type", type=int, default=50000)
    p.add_argument("--label-per-rating", type=int, default=600)
    p.add_argument("--min-words", type=int, default=15)
    args = p.parse_args()

    spark = SparkSession.builder.appName("make_samples").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    reviews = spark.read.parquet(f"{args.clean}/reviews")
    products = spark.read.parquet(f"{args.clean}/products").select("parent_asin", "product_title")
    out = args.out.rstrip("/")

    # label_pool: per product type and star rating, random reviews with enough words.
    words = F.size(F.split(F.col("text"), r"\s+"))
    w = Window.partitionBy("product_type", "rating").orderBy(F.rand(SEED))
    label_pool = (reviews.where(words >= args.min_words)
                  .withColumn("rn", F.row_number().over(w))
                  .where(F.col("rn") <= args.label_per_rating)
                  .drop("rn")
                  .join(products, "parent_asin", "left"))
    label_pool.cache()
    for t in cfg["product_types"]:
        (label_pool.where(F.col("product_type") == t)
         .select("review_id", "parent_asin", "product_title", "product_type", "rating",
                 "title", "text", "helpful_vote", "verified_purchase", "timestamp")
         .orderBy("review_id")
         .coalesce(1).write.mode("overwrite").option("header", True)
         .option("escape", '"').option("multiLine", True).csv(f"{out}/label_pool/{t}"))

    # dev_sample: random reviews per product type, excluding label_pool reviews.
    # Sample a bit more than needed first, so the ranking below runs on a small set.
    counts = {r["product_type"]: r["count"] for r in reviews.groupBy("product_type").count().collect()}
    fractions = {t: min(1.0, 1.2 * args.dev_per_type / n) for t, n in counts.items()}
    wd = Window.partitionBy("product_type").orderBy(F.rand(SEED + 1))
    dev = (reviews.sampleBy("product_type", fractions, seed=SEED)
           .join(label_pool.select("review_id"), "review_id", "left_anti")
           .withColumn("rn", F.row_number().over(wd))
           .where(F.col("rn") <= args.dev_per_type)
           .drop("rn"))
    dev.repartition(4).write.mode("overwrite").partitionBy("product_type").parquet(f"{out}/dev_sample")

    s = spark.read.parquet(f"{out}/dev_sample")
    s.groupBy("product_type").count().orderBy("product_type").show()
    label_pool.groupBy("product_type").pivot("rating").count().orderBy("product_type").show()
    spark.stop()


if __name__ == "__main__":
    main()
