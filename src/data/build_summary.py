"""Build the product x aspect summary table that the API and app read.

Reads the scored output of every product type that has been scored, joins review
text and product info, ranks products per aspect and picks supporting quotes.

Usage (from the repo root):
  python src/data/build_summary.py \
      --reviews "<clean>/reviews" --products "<clean>/products" \
      --output data/summary/product_aspect_summary.json

Rules (agreed by the team):
- positive_percentage = positive / (positive + negative + neutral) mentions, x 100
- only products with at least --min-mentions mentions of the aspect are ranked
- rank: highest positive_percentage first, ties broken by more mentions
- quotes: the top positive reviews for that product and aspect. Sorted by model
  confidence where the model gives one; otherwise (Linear SVC) by helpful votes,
  then most recent. Each excerpt is cut around the first aspect keyword
  (src/data/aspect_keywords.json) so it shows the part about that aspect.
"""
import argparse
import html
import json
import re
from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[2]
KEYWORDS_PATH = ROOT / "src" / "data" / "aspect_keywords.json"


def make_excerpt(text, keywords, chars):
    """Cut a window of about `chars` characters around the first keyword match."""
    text = re.sub(r"\s+", " ", html.unescape(text or "")).strip()
    if len(text) <= chars:
        return text
    start = 0
    match = re.search(r"\b(" + "|".join(map(re.escape, keywords)) + r")", text, re.I) if keywords else None
    if match:
        start = max(0, match.start() - chars // 3)
        space = text.rfind(" ", 0, start)
        start = 0 if space < 0 or start == 0 else space + 1
    end = min(len(text), start + chars)
    space = text.rfind(" ", start, end)
    if end < len(text) and space > start:
        end = space
    return ("..." if start > 0 else "") + text[start:end] + ("..." if end < len(text) else "")


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    p = argparse.ArgumentParser(description="Build the product x aspect summary table.")
    p.add_argument("--reviews", required=True, help="cleaned reviews Parquet folder (partitioned by product_type)")
    p.add_argument("--products", required=True, help="cleaned products Parquet folder")
    p.add_argument("--scored", default="data/scored/{product_type}/full_v1/scored",
                   help="scored folder per product type; {product_type} is filled in")
    p.add_argument("--min-mentions", type=int, default=50)
    p.add_argument("--quotes", type=int, default=3)
    p.add_argument("--excerpt-chars", type=int, default=300)
    p.add_argument("--output", default="data/summary/product_aspect_summary.json")
    args = p.parse_args()

    spark = (SparkSession.builder.appName("build-summary").master("local[*]")
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    # 1. Scored rows of every product type that has been scored so far.
    parts, found = [], []
    for product_type in cfg["product_types"]:
        path = ROOT / args.scored.format(product_type=product_type)
        if path.exists():
            parts.append(spark.read.parquet(str(path)))
            found.append(product_type)
        else:
            print(f"Skipping {product_type}: no scored output at {path}")
    if not parts:
        raise SystemExit("No scored output found.")
    scored = parts[0]
    for part in parts[1:]:
        scored = scored.unionByName(part)
    mentions = scored.filter(F.col("sentiment") != "not_mentioned")

    # 2. Counts and positive percentage per product and aspect.
    keys = ["product_type", "parent_asin", "aspect"]
    counts = (mentions.groupBy(*keys).agg(
        F.count("*").alias("mention_count"),
        F.sum((F.col("sentiment") == "positive").cast("int")).alias("positive_count"),
        F.sum((F.col("sentiment") == "negative").cast("int")).alias("negative_count"),
        F.sum((F.col("sentiment") == "neutral").cast("int")).alias("neutral_count"),
        F.first("model_version").alias("model_version"))
        .filter(F.col("mention_count") >= args.min_mentions)
        .withColumn("positive_percentage", F.round(100 * F.col("positive_count") / F.col("mention_count"), 1)))
    rank_window = Window.partitionBy("product_type", "aspect").orderBy(
        F.desc("positive_percentage"), F.desc("mention_count"), F.asc("parent_asin"))
    counts = counts.withColumn("rank", F.row_number().over(rank_window))

    # 3. Quotes: top positive reviews per ranked product and aspect.
    reviews = (spark.read.parquet(args.reviews)
               .select("review_id", "title", "text", "helpful_vote", "timestamp"))
    positives = (mentions.filter(F.col("sentiment") == "positive")
                 .join(counts.select(*keys), keys, "left_semi")
                 .join(reviews, "review_id"))
    quote_window = Window.partitionBy(*keys).orderBy(
        F.desc_nulls_last("confidence"), F.desc("helpful_vote"), F.desc("timestamp"))
    quotes = (positives.withColumn("n", F.row_number().over(quote_window))
              .filter(F.col("n") <= args.quotes)
              .groupBy(*keys).agg(
                  F.sort_array(F.collect_list(F.struct("n", "text", "review_id"))).alias("q"),
                  F.max(F.col("confidence").isNotNull().cast("int")).alias("has_confidence"))
              .select(*keys,
                      F.col("q.text").alias("review_excerpts"),
                      F.col("q.review_id").alias("quote_review_ids"),
                      F.when(F.col("has_confidence") == 1, "confidence").otherwise("helpful_votes").alias("quote_rule")))
    # Products with no positive reviews have no quotes; the rule still follows the model.
    rule = (scored.groupBy("product_type", "aspect")
            .agg(F.max(F.col("confidence").isNotNull().cast("int")).alias("c"))
            .select("product_type", "aspect",
                    F.when(F.col("c") == 1, "confidence").otherwise("helpful_votes").alias("default_rule")))

    # 4. Product info, final columns.
    products = (spark.read.parquet(args.products)
                .select("parent_asin", F.col("product_title").alias("product_name"), "store", "price",
                        F.col("average_rating").alias("avg_stars"), "rating_number"))
    table = (counts.join(quotes, keys, "left").join(products, "parent_asin", "left")
             .join(rule, ["product_type", "aspect"], "left")
             .withColumn("quote_rule", F.coalesce("quote_rule", "default_rule"))
             .withColumn("review_excerpts", F.coalesce("review_excerpts", F.array().cast("array<string>")))
             .select("rank", F.col("parent_asin").alias("product_id"), "product_name", "product_type", "aspect",
                     "positive_percentage", "mention_count", "review_excerpts",
                     "quote_review_ids", "quote_rule", "positive_count", "negative_count", "neutral_count",
                     "avg_stars", "rating_number", "store", "price", "model_version")
             .orderBy("product_type", "aspect", "rank"))

    rows = table.toPandas()
    keywords = json.loads(KEYWORDS_PATH.read_text()) if KEYWORDS_PATH.exists() else {}
    if not keywords:
        print(f"No keyword file at {KEYWORDS_PATH}: excerpts start at the beginning of each review.")
    for column in ["review_excerpts", "quote_review_ids"]:
        rows[column] = rows[column].apply(lambda v: list(v) if v is not None else [])
    rows["review_excerpts"] = [
        [make_excerpt(t, keywords.get(pt, {}).get(a, []), args.excerpt_chars) for t in texts]
        for texts, pt, a in zip(rows["review_excerpts"], rows["product_type"], rows["aspect"])]
    rows["review_excerpt"] = rows["review_excerpts"].apply(lambda v: v[0] if v else None)
    rows.insert(rows.columns.get_loc("review_excerpts"), "review_excerpt", rows.pop("review_excerpt"))
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rows.to_json(orient="records", indent=1, force_ascii=False))
    print(f"Wrote {len(rows)} rows for {found} to {out}")
    print(rows.groupby(["product_type", "aspect"]).size().to_string())
    spark.stop()


if __name__ == "__main__":
    main()
