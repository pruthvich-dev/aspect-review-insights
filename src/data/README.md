# Data pipeline

## clean_job.py
Cleans the raw Amazon Reviews 2023 Home and Kitchen files and keeps the product types listed in `config.json`.

Steps:
1. Read product metadata and tag each product with a product type from its category path.
2. Keep only reviews for those products (broadcast join), then repartition.
3. Remove HTML line breaks from title and text, drop empty reviews and duplicate reviews (same user, product and timestamp).
4. Create `review_id` = first 16 characters of SHA-1 of `user_id|parent_asin|timestamp`.
5. Write Parquet: `clean/products`, `clean/reviews` (partitioned by `product_type`) and a small `clean/_stats` CSV.

Run from the repo root:
```bash
spark-submit --driver-memory 4g src/data/clean_job.py \
  --reviews <path>/Home_and_Kitchen.jsonl.gz \
  --meta <path>/meta_Home_and_Kitchen.jsonl.gz \
  --out <path>/clean
```

## make_samples.py
Builds the shared samples from the cleaned Parquet (they don't overlap):
- `dev_sample`: 50,000 random reviews per product type (Parquet), for building and testing code.
- `label_pool`: 3,000 reviews per product type (CSV, one per type), 600 per star rating, only reviews with 15+ words. Used for LLM labeling and hand labeling. A keyword top-up for rare aspects is added once aspect lists are final.

```bash
spark-submit --driver-memory 4g src/data/make_samples.py --clean <path>/clean --out <path>/samples
```

## make_topup.py
Adds keyword-matched reviews to `label_pool` for rare aspects. An aspect is rare when its keywords (in `aspect_keywords.json`) appear in fewer than 15% of the random label_pool reviews. For each rare aspect, 300 matching reviews are added from the full cleaned data (15+ words, not already in label_pool or dev_sample). The LLM still decides the labels.

A `sample_source` column marks each row as `random` or `topup_<aspect>`. Use only `random` rows when measuring how often aspects are mentioned.

```bash
spark-submit --driver-memory 4g src/data/make_topup.py --clean <path>/clean \
  --label-pool <path>/label_pool --dev-sample <path>/dev_sample --out <path>/label_pool_topup
```

## exploration/
One-off scripts used to choose the product types (the counts in `docs/DATA.md`). Run in this order from a working folder:

| Script | What it does | Output |
| --- | --- | --- |
| `meta_explore.py <meta.jsonl.gz>` | Counts products per category path | `category_counts.tsv`, `meta_slim.tsv` |
| `count_reviews.py <reviews.jsonl.gz>` | Counts reviews per product | `reviews_per_asin.tsv` |
| `by_type.py` | Reviews and products per candidate product type | printed table |

