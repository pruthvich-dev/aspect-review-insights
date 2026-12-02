"""Check the Spark model on the natural review mix (not the star-balanced label pool).

The label pool takes the same number of reviews per star rating, and the test set
comes from it. Real reviews are mostly 5-star. This check draws random reviews from
the full cleaned data, has the LLM label them, and compares Spark with the LLM on
them, next to the test-set score.

1. Sample (no API calls):
   python src/eval/natural_check.py sample --product-type vacuums \
       --reviews <clean>/reviews --output data/natural_check/vacuums_natural200.csv
2. Label them with the LLM (paid, a few cents):
   python src/labeling/label_reviews.py --product-type vacuums \
       --input data/natural_check/vacuums_natural200.csv --run-name natural200 --run --budget-usd <cap>
3. Compare (no API calls):
   python src/eval/natural_check.py compare --product-type vacuums \
       --labels data/labeling/outputs/vacuums/natural200/labels.csv \
       --scored data/scored/vacuums/full_v1/scored --run-dir data/models/vacuums/v1 \
       --output data/eval/vacuums/natural200_spark_vs_llm.csv

Sampling excludes the label pool and dev_sample, and uses seed 303, so the same
reviews are drawn every time. Scores use src/models/metrics.score, the same function
as training and evaluate.py. The LLM labels are the reference: this measures agreement
with the LLM, not with people.
"""
import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
import metrics  # noqa: E402


def sample(args):
    path = Path(args.reviews) / f"product_type={args.product_type}"
    reviews = pd.read_parquet(path, columns=["review_id", "parent_asin", "rating", "title", "text"])
    used = set(pd.read_csv(args.label_pool.format(product_type=args.product_type),
                           usecols=["review_id"], dtype=str).review_id)
    used |= set(pd.read_parquet(args.dev_sample.format(product_type=args.product_type),
                                columns=["review_id"]).review_id)
    picked = reviews[~reviews.review_id.isin(used)].sample(args.n, random_state=args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    picked.to_csv(out, index=False)
    mix = picked.rating.value_counts(normalize=True).sort_index().round(2).to_dict()
    print(f"Wrote {len(picked)} reviews to {out}. Star mix: {mix}")


def compare(args):
    llm = pd.read_csv(args.labels, dtype=str)
    ids = sorted(set(llm.review_id))
    scored = pd.read_parquet(args.scored, columns=["review_id", "aspect", "sentiment"],
                             filters=[("review_id", "in", ids)])
    both = llm.merge(scored, on=["review_id", "aspect"], suffixes=("_llm", "_spark"))
    missing = len(llm) - len(both)
    if missing:
        raise SystemExit(f"{missing} labeled rows have no Spark prediction. Score the full data first.")
    test = {}
    table = Path(args.run_dir) / "table_test_by_aspect.csv"
    if table.exists():
        test = {r["aspect"]: float(r["macro_f1"]) for r in csv.DictReader(table.open()) if r["model"] == "selected"}
    rows = []
    for aspect, g in both.groupby("aspect", sort=False):
        s = metrics.score(g.sentiment_llm.tolist(), g.sentiment_spark.tolist())
        rows.append({"aspect": aspect, "llm_mentions": int((g.sentiment_llm != "not_mentioned").sum()),
                     "natural_macro_f1": round(s["macro_f1"], 3), "test_macro_f1": round(test.get(aspect, float("nan")), 3),
                     "mention_precision": round(s["mention_precision"], 2), "mention_recall": round(s["mention_recall"], 2)})
    result = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(f"Reviews compared: {both.review_id.nunique()}")
    print(result.to_string(index=False))
    print(f"Mean macro F1: natural {result.natural_macro_f1.mean():.3f}, test {result.test_macro_f1.mean():.3f}")


def main():
    p = argparse.ArgumentParser(description="Spark vs LLM on randomly drawn reviews from the full data.")
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--product-type", required=True)
    s.add_argument("--reviews", required=True, help="cleaned reviews folder (partitioned by product_type)")
    s.add_argument("--label-pool", default="data/label_pool/{product_type}.csv")
    s.add_argument("--dev-sample", default="data/dev_sample/{product_type}")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--seed", type=int, default=303)
    s.add_argument("--output", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--product-type", required=True)
    c.add_argument("--labels", required=True, help="LLM labels.csv for the sampled reviews")
    c.add_argument("--scored", required=True, help="scored/ Parquet folder of the full data")
    c.add_argument("--run-dir", required=True, help="training run folder, for the test-set scores")
    c.add_argument("--output", required=True)
    args = p.parse_args()
    sample(args) if args.step == "sample" else compare(args)


if __name__ == "__main__":
    main()
