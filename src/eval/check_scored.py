"""Sanity checks on a product type's full-scale scored output. Read-only.

There are no labels for the full data, so these checks look for problems:
1. Completeness: one row per review and aspect, nothing missing (confidence is
   expected to be empty for Linear SVC).
2. Mention rates: how often the model says each aspect is mentioned, next to the
   LLM's rate on the label pool's random rows (from training's summary.json). The
   label pool is star-balanced, so the LLM rates are higher for complaint-heavy
   aspects; large gaps are still worth a look.
3. Rankings vs star ratings: for products with at least --min-mentions mentions of
   an aspect, the Spearman correlation between % positive and the product's average
   star rating. Positive values mean the rankings carry real signal.
4. Spot check: a few random reviews with the aspects the model found, to read.

Usage (from the repo root):
  python src/eval/check_scored.py --product-type vacuums --reviews <clean>/reviews
Optional: --output data/eval/<product_type>/scored_checks.csv saves the per-aspect table.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Sanity checks on full-scale scored output (read-only).")
    p.add_argument("--product-type", required=True)
    p.add_argument("--reviews", required=True, help="cleaned reviews folder (partitioned by product_type)")
    p.add_argument("--scored", default="data/scored/{product_type}/full_v1/scored")
    p.add_argument("--run-dir", default="data/models/{product_type}/v1", help="for the LLM mention rates")
    p.add_argument("--min-mentions", type=int, default=50)
    p.add_argument("--spot", type=int, default=8, help="reviews to print for the spot check (0 = none)")
    p.add_argument("--seed", type=int, default=303)
    p.add_argument("--output", help="optional CSV for the per-aspect table")
    args = p.parse_args()
    t = args.product_type

    scored_path = Path(args.scored.format(product_type=t))
    if not scored_path.exists():
        raise SystemExit(f"No scored output for {t} at {scored_path}. Run score_reviews.py for it first.")
    scored = pd.read_parquet(scored_path)
    aspects = sorted(scored.aspect.unique())
    per_review = scored.groupby("review_id").size()
    print(f"1. Completeness: {len(scored):,} rows, {per_review.size:,} reviews, "
          f"rows per review: {sorted(per_review.unique().tolist())} (expected [{len(aspects)}])")
    missing = {c: int(n) for c, n in scored.isna().sum().items() if n}
    print(f"   Missing values: {missing or 'none'}"
          + ("  (confidence is empty for Linear SVC)" if "confidence" in missing else ""))

    llm_rates = {}
    summary = Path(args.run_dir.format(product_type=t)) / "summary.json"
    if summary.exists():
        rates = json.loads(summary.read_text()).get("data", {}).get("mention_rates_random_rows", {})
        llm_rates = {a: v["rate"] for a, v in rates.items()}
    mentions = scored[scored.sentiment != "not_mentioned"]
    model_rate = mentions.groupby("aspect").size() / per_review.size

    reviews = pd.read_parquet(Path(args.reviews) / f"product_type={t}",
                              columns=["review_id", "parent_asin", "rating", "title", "text"])
    stars = reviews.groupby("parent_asin").rating.mean().rename("stars")
    pos = (mentions.assign(p=mentions.sentiment == "positive")
           .groupby(["parent_asin", "aspect"]).agg(n=("p", "size"), pct=("p", "mean")).reset_index())
    pos = pos[pos.n >= args.min_mentions].join(stars, on="parent_asin")

    rows = []
    for a in aspects:
        g = pos[pos.aspect == a]
        corr = g.pct.rank().corr(g.stars.rank()) if len(g) > 2 else float("nan")
        rows.append({"aspect": a, "model_mention_rate": round(model_rate.get(a, 0.0), 3),
                     "llm_mention_rate_sample": round(llm_rates[a], 3) if a in llm_rates else None,
                     "ranked_products": len(g), "spearman_pct_positive_vs_stars": round(corr, 2)})
    table = pd.DataFrame(rows)
    print("\n2-3. Mention rates and rankings vs star ratings:")
    print(table.to_string(index=False))
    print(f"   Products ranked on at least one aspect (>= {args.min_mentions} mentions): {pos.parent_asin.nunique():,}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
        print(f"   Saved {args.output}")

    if args.spot:
        print(f"\n4. Spot check ({args.spot} random reviews):")
        wide = scored.pivot(index="review_id", columns="aspect", values="sentiment")
        sample = reviews.sample(args.spot, random_state=args.seed).set_index("review_id").join(wide)
        for _, r in sample.iterrows():
            found = {a: r[a] for a in aspects if r[a] != "not_mentioned"}
            print(f"\n[{int(r.rating)} stars] {r.title}: {str(r.text)[:400]}\n   -> {found or 'no aspects found'}")


if __name__ == "__main__":
    main()
