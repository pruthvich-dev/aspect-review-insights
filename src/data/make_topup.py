"""Add keyword-matched reviews for rare aspects to the label pool.

An aspect counts as rare when its keywords appear in fewer than --threshold of the
random label_pool reviews. For each rare aspect, --per-aspect extra reviews that
match its keywords are drawn from the full cleaned data (15+ words, not already in
label_pool or dev_sample). The LLM still decides the labels; keywords only pick
which reviews get labeled.

Each output row has sample_source: "random" or "topup_<aspect>". Use only the
random rows when measuring how often aspects are mentioned.

Usage:
  spark-submit --driver-memory 4g src/data/make_topup.py --clean <clean_dir> \
      --label-pool <dir with <type>.csv> --dev-sample <dev_sample dir> --out <dir>
"""
import argparse
import csv
import json
import re
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

SEED = 7


def pattern(words):
    return r"\b(" + "|".join(re.escape(w) for w in words) + r")\w*"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean", required=True)
    p.add_argument("--label-pool", required=True)
    p.add_argument("--dev-sample", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--keywords", default=str(Path(__file__).with_name("aspect_keywords.json")))
    p.add_argument("--threshold", type=float, default=0.15)
    p.add_argument("--per-aspect", type=int, default=300)
    p.add_argument("--min-words", type=int, default=15)
    args = p.parse_args()

    keywords = json.load(open(args.keywords))
    spark = SparkSession.builder.appName("make_topup").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    reviews = spark.read.parquet(f"{args.clean}/reviews")
    products = spark.read.parquet(f"{args.clean}/products").select("parent_asin", "product_title")
    dev_ids = spark.read.parquet(args.dev_sample).select("review_id")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for ptype, aspects in keywords.items():
        with open(Path(args.label_pool) / f"{ptype}.csv", encoding="utf-8", newline="") as f:
            pool = list(csv.DictReader(f))
        cols = list(pool[0].keys())
        docs = [(r["title"] + " " + r["text"]).lower() for r in pool]
        rare = []
        for aspect, words in aspects.items():
            rx = re.compile(pattern(words))
            share = sum(1 for d in docs if rx.search(d)) / len(docs)
            if share < args.threshold:
                rare.append(aspect)
            print(f"{ptype:14} {aspect:22} {share:6.1%}{'  -> top-up' if share < args.threshold else ''}")

        taken = {r["review_id"] for r in pool}
        pool_ids = spark.createDataFrame([(i,) for i in taken], ["review_id"])
        base = (reviews.where(F.col("product_type") == ptype)
                .where(F.size(F.split("text", r"\s+")) >= args.min_words)
                .join(pool_ids, "review_id", "left_anti")
                .join(dev_ids, "review_id", "left_anti")
                .withColumn("doc", F.lower(F.concat_ws(" ", "title", "text"))))
        extra = []
        for aspect in rare:
            rows = (base.where(F.col("doc").rlike(pattern(aspects[aspect])))
                    .orderBy(F.rand(SEED))
                    .limit(args.per_aspect * 2)
                    .join(products, "parent_asin", "left")
                    .collect())
            added = 0
            for r in rows:
                if r["review_id"] in taken or added >= args.per_aspect:
                    continue
                taken.add(r["review_id"])
                row = {c: (str(r[c]).lower() if isinstance(r[c], bool) else r[c]) for c in cols}
                row["sample_source"] = f"topup_{aspect}"
                extra.append(row)
                added += 1
            print(f"{ptype:14} {aspect:22} added {added}")

        with open(out / f"{ptype}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols + (["sample_source"] if "sample_source" not in cols else []))
            w.writeheader()
            for r in pool:
                w.writerow({**r, "sample_source": r.get("sample_source") or "random"})
            for r in extra:
                w.writerow({**r, "sample_source": r["sample_source"]})
        print(f"{ptype}: {len(pool)} random + {len(extra)} top-up")
    spark.stop()


if __name__ == "__main__":
    main()
