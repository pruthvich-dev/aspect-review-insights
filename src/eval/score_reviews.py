"""Score reviews with a saved model, write the scored/ format and time it.

  python src/eval/score_reviews.py --product-type coffee_makers \
      --run-dir data/models/coffee_makers/v1 --input <reviews> --output data/scored/coffee_makers/v1

--input is a CSV file or a Parquet file/folder. --ids limits scoring to the
review_id values in a CSV (with --id-set to pick rows by its `set` column).
Writes <output>/scored (Parquet) and <output>/timing.json. No API calls.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import prep  # noqa: E402


def score_to_folder(spark, run_dir, input_path, output, product_type, ids=None, probabilities=False):
    import spark_pipeline as sp

    run_dir, output = Path(run_dir), Path(output)
    info = json.loads((run_dir / "model_info.json").read_text())
    if info["product_type"] != product_type:
        raise ValueError(f"This model was trained for {info['product_type']}.")
    if (output / "timing.json").exists():
        raise ValueError(f"{output} already has results. Choose another --output.")

    started = time.time()
    model = sp.load_model(run_dir / "model")
    load_seconds = time.time() - started

    # Timed: reading the input, scoring and writing the output.
    started = time.time()
    reviews = sp.read_reviews(spark, input_path, product_type)
    if ids is not None:
        reviews = reviews.filter(reviews.review_id.isin(sorted(ids)))
    scored = sp.to_scored(model.transform(reviews), info["aspects"], info["model_version"])
    scored.write.mode("overwrite").parquet(str(output / "scored"))
    seconds = time.time() - started

    rows = spark.read.parquet(str(output / "scored")).count()
    count = rows // len(info["aspects"])
    if ids is not None and count != len(ids):
        raise ValueError(f"Scored {count} reviews but {len(ids)} ids were requested.")
    if probabilities:  # extra output, not part of the timing
        classes = {a: info["classes"][a] for a in info["aspects"]}
        sp.to_probabilities(model.transform(reviews), classes).write.mode("overwrite").parquet(
            str(output / "probabilities"))
    timing = {"product_type": product_type, "model_version": info["model_version"], "reviews": count,
              "rows": rows, "read_score_write_seconds": round(seconds, 2),
              "model_load_seconds": round(load_seconds, 2), "spark_version": spark.version,
              "spark_master": spark.sparkContext.master, "cores": spark.sparkContext.defaultParallelism,
              "input": str(input_path)}
    (output / "timing.json").write_text(json.dumps(timing, indent=2))
    return timing


def main(argv=None):
    p = argparse.ArgumentParser(description="Score reviews with a saved Spark model.")
    p.add_argument("--product-type", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ids", help="CSV with a review_id column")
    p.add_argument("--id-set", help="value of the `set` column to keep in --ids")
    p.add_argument("--probabilities", action="store_true",
                   help="also write all four class probabilities to <output>/probabilities")
    p.add_argument("--spark-local-dir")
    args = p.parse_args(argv)

    import spark_pipeline as sp
    started = time.time()
    spark = sp.get_spark(args.spark_local_dir)
    startup = time.time() - started
    try:
        ids = prep.load_holdout_ids(args.ids, args.id_set) if args.ids else None
        timing = score_to_folder(spark, args.run_dir, args.input, args.output, args.product_type, ids,
                                 args.probabilities)
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps({**timing, "spark_startup_seconds": round(startup, 2)}, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
