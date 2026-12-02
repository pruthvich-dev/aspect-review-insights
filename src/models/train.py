"""Benchmark three algorithm families, select by fixed rules and train one multi-label model.

  python src/models/train.py --product-type coffee_makers --run-name v1 \
      --speed-input <large reviews file or Parquet folder>
  add --check-data to check the data and splits without starting Spark
  add --no-mlflow to train without MLflow

Logistic Regression, Naive Bayes and Linear SVC (OneVsRest) get the same
features, folds and number of settings. The rules in selection.py use only
cross-validation on dev rows plus a scoring-speed timing. selection.json is
written BEFORE the test rows are scored, and test results change nothing.
The hand-labeled answer key is removed first; this script reads only its
review ids, never the human labels. Keyword top-up reviews (sample_source
"topup_...") are used for training only: validation, test and mention rates use
random rows.

No API calls are made.
"""
import argparse
import csv
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

import prep
import selection
from metrics import CLASSES, majority_baseline, rating_baseline, score
from tracking import MlflowTracking, NoTracking

ROOT = Path(__file__).resolve().parents[2]
MIN_SPEED_REVIEWS = 10000
SUMMARY_KEYS = ["n", "true_mentions", "classes_averaged", "macro_f1", "macro_precision", "macro_recall",
                "neutral_f1", "neutral_recall", "negative_recall", "mention_precision", "mention_recall",
                "sentiment_accuracy_all_mentions", "sentiment_accuracy_found_mentions"]


def resolve(path, product_type):
    path = Path(path.format(product_type=product_type))
    return path if path.is_absolute() else ROOT / path


def prepare(cfg, product_type, aspects):
    """Reviews + labels with the holdout removed, plus split and fold columns."""
    reviews = prep.load_reviews(resolve(cfg["reviews_path"], product_type))
    labels, prompt_version = prep.load_labels(resolve(cfg["labels_path"], product_type), aspects)
    unmatched = set(labels["review_id"]) - set(reviews["review_id"])
    if unmatched:
        raise ValueError(f"{len(unmatched)} labeled reviews are not in the reviews file.")
    holdout = prep.load_holdout_ids(resolve(cfg["holdout_ids_path"], product_type), cfg.get("holdout_set"))
    kept = prep.apply_holdout(reviews, holdout, cfg["holdout_mode"])
    data = kept.merge(labels, on="review_id", how="inner", validate="one_to_one")
    if data["review_id"].isin(holdout).any():
        raise AssertionError("An answer-key review reached the training data.")
    split = cfg["split"]
    # Measured on every labeled random review, before any split or holdout (LLM labels only).
    rates = prep.mention_rates(reviews.merge(labels, on="review_id", how="inner"), aspects)
    before_split = len(data)
    data = prep.assign_splits(data, split["test"], split["folds"], split["seed"])
    scored = prep.random_rows(data)
    topups = data[data["sample_source"] != prep.RANDOM]
    info = {"reviews_in_file": len(reviews), "reviews_labeled": len(labels),
            "reviews_without_labels": len(reviews) - len(labels),
            "removed_by_holdout_rule": len(reviews) - len(kept), "reviews_used": len(data),
            "has_sample_source_column": reviews.attrs["has_sample_source"],
            "random_split_sizes": scored["split"].value_counts().to_dict(),
            "validation_fold_sizes_random_only": {
                str(k): int(v) for k, v in scored.loc[scored["fold"] >= 0, "fold"].value_counts()
                .sort_index().items()},
            "topups_used_for_training": len(topups),
            "topups_dropped_because_product_is_in_test": before_split - len(data),
            "mention_rates_random_rows": rates,
            "prompt_version": prompt_version, "holdout_mode": cfg["holdout_mode"]}
    return data, info


def class_weights(labels, strength):
    """(n / (number of classes * class count)) ** strength. 0 means no weighting, 1 fully balanced."""
    counts = labels.value_counts()
    return {c: (len(labels) / (len(counts) * n)) ** strength for c, n in counts.items()}


def classes_in(labels):
    present = set(labels)
    return [c for c in prep.SENTIMENTS if c in present]


def weight_column(aspect, strength, strengths):
    return f"weight_{aspect}_{strengths.index(strength)}"


def with_label_columns(rows, aspects, train_rows, strengths):
    """Number each aspect's classes and compute weights, using the training rows only."""
    rows = rows.copy()
    new, class_lists = {}, {}
    for aspect in aspects:
        classes = classes_in(train_rows[aspect])
        index = {c: float(i) for i, c in enumerate(classes)}
        # Held-out rows may have a class unseen in training; these values are never used to fit.
        new[f"label_{aspect}"] = rows[aspect].map(index).fillna(0.0).astype(float)
        for strength in strengths:
            weights = class_weights(train_rows[aspect], strength)
            new[weight_column(aspect, strength, strengths)] = rows[aspect].map(weights).fillna(1.0).astype(float)
        class_lists[aspect] = classes
    return rows.assign(**new), list(new), class_lists


def setting_key(setting):
    return (setting["algorithm"], setting["strength"], setting["elastic_net"], setting["weight_strength"])


def cross_validate(sp, spark, dev, aspects, settings, strengths, features):
    """Out-of-fold predictions for every aspect and setting.

    Features are learned once per fold, from that fold's training rows, and are
    shared by every family.
    """
    predictions = {(a, setting_key(s)): {} for a in aspects for s in settings}
    seconds = {key: 0.0 for key in predictions}
    feature_seconds = 0.0
    folds = sorted(dev["fold"].unique())
    for number, fold in enumerate(folds, 1):
        train_rows = dev[dev["fold"] != fold]  # random and top-up rows
        held_rows = prep.random_rows(dev[dev["fold"] == fold])  # only random rows are scored
        train_pd, columns, class_lists = with_label_columns(train_rows, aspects, train_rows, strengths)
        held_pd, _, _ = with_label_columns(held_rows, aspects, train_rows, strengths)
        started = time.time()
        raw_train = sp.to_spark(spark, train_pd, columns)
        feature_model = sp.fit_features(raw_train, features)
        keep = ["review_id", "features"] + columns
        train_df = feature_model.transform(raw_train).select(*keep).cache()
        held_df = feature_model.transform(sp.to_spark(spark, held_pd, columns)).select(*keep).cache()
        train_df.count()
        feature_seconds += time.time() - started
        for family in selection.FAMILIES:
            mine = [s for s in settings if s["algorithm"] == family]
            print(f"  fold {number}/{len(folds)}: {family} ({len(mine) * len(aspects)} fits)", flush=True)
            for aspect, setting in itertools.product(aspects, mine):
                key = (aspect, setting_key(setting))
                classes = class_lists[aspect]
                if len(classes) < 2:
                    predictions[key].update({i: classes[0] for i in held_rows["review_id"]})
                    continue
                started = time.time()
                fitted = sp.make_classifier(
                    setting, f"label_{aspect}",
                    weight_column(aspect, setting["weight_strength"], strengths)).fit(train_df)
                seconds[key] += time.time() - started
                for r in fitted.transform(held_df).select("review_id", "prediction").collect():
                    predictions[key][r["review_id"]] = classes[int(r["prediction"])]
        train_df.unpersist()
        held_df.unpersist()
    return predictions, seconds, feature_seconds


def fold_scores(dev, aspect, output):
    values = []
    for fold in sorted(dev["fold"].unique()):
        part = prep.random_rows(dev[dev["fold"] == fold])
        values.append(score(list(part[aspect]), [output[i] for i in part["review_id"]])["macro_f1"])
    return values


def evaluate_candidate(dev, aspect, output):
    """Pooled out-of-fold scores plus the score of each fold, on random rows only."""
    rows = prep.random_rows(dev)
    result = score(list(rows[aspect]), [output[i] for i in rows["review_id"]])
    return {**result, "fold_macro_f1": fold_scores(dev, aspect, output)}


def baseline_oof(dev, aspect):
    majority, rating = {}, {}
    for fold in sorted(dev["fold"].unique()):
        fit, held = dev[dev["fold"] != fold], prep.random_rows(dev[dev["fold"] == fold])
        majority.update(zip(held["review_id"], majority_baseline(list(fit[aspect]))(held)))
        rating.update(zip(held["review_id"], rating_baseline(list(fit["rating"]), list(fit[aspect]))
                          (list(held["rating"]))))
    return {"majority_baseline": majority, "rating_baseline": rating}


def table_row(aspect, model, result, **extra):
    return {"aspect": aspect, "model": model, **{k: result[k] for k in SUMMARY_KEYS}, **extra}


def class_rows(aspect, model, result):
    return [{"aspect": aspect, "model": model, "class": c, **result["per_class"][c]} for c in CLASSES]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(data, aspects, cfg, out_dir, tracker, product_type, run_name, speed_input, spark_local_dir=None):
    import spark_pipeline as sp

    spark = sp.get_spark(spark_local_dir)
    # Read the speed input first, so a bad file fails before the long benchmark.
    speed_reviews = sp.read_reviews(spark, speed_input, product_type)
    dev = data[data["split"] == "dev"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    features, rules = cfg["features"], cfg["selection"]
    grids = {f: selection.expand_grid(f, cfg["grids"][f]) for f in selection.FAMILIES}
    if len({len(g) for g in grids.values()}) != 1:
        raise ValueError(f"Unequal tuning budgets: { {f: len(g) for f, g in grids.items()} }")
    settings = [s for grid in grids.values() for s in grid]
    strengths = sorted({s["weight_strength"] for s in settings})

    # 1. Cross-validation on dev rows only.
    started = time.time()
    print(f"Cross-validation: {len(settings)} settings x {len(aspects)} aspects x "
          f"{dev['fold'].nunique()} folds", flush=True)
    predictions, fit_seconds, cv_feature_seconds = cross_validate(sp, spark, dev, aspects, settings,
                                                                  strengths, features)
    records = {}
    cv_rows = []
    for aspect, setting in itertools.product(aspects, settings):
        key = (aspect, setting_key(setting))
        result = evaluate_candidate(dev, aspect, predictions[key])
        record = {**result, "setting": setting}
        records[key] = record
        row = {"aspect": aspect, **setting, **{k: result[k] for k in SUMMARY_KEYS},
               **{f"fold_{i}_macro_f1": v for i, v in enumerate(result["fold_macro_f1"])},
               "fit_seconds_all_folds": round(fit_seconds[key], 2)}
        cv_rows.append(row)
        tracker.log_candidate(aspect, setting, row)
    cv_seconds = time.time() - started
    write_csv(out_dir / "results_cv.csv", cv_rows)

    # Rule: tune each aspect separately within each family.
    best = {f: {} for f in selection.FAMILIES}
    chosen_rows = []
    for family, aspect in itertools.product(selection.FAMILIES, aspects):
        chosen, top = selection.choose_setting([records[(aspect, setting_key(s))] for s in grids[family]],
                                               rules["setting_tie"])
        best[family][aspect] = chosen
        chosen_rows.append({"aspect": aspect, "family": family, **{k: v for k, v in chosen["setting"].items()
                            if k != "algorithm"}, "macro_f1": chosen["macro_f1"],
                            "top_macro_f1_in_grid": top["macro_f1"],
                            "preferred_over_top": chosen["setting"] != top["setting"]})
    write_csv(out_dir / "cv_chosen_settings.csv", chosen_rows)

    # 2. Fit each family's chosen settings on all dev rows.
    started = time.time()
    train_pd, columns, class_lists = with_label_columns(dev, aspects, dev, strengths)
    raw_dev = sp.to_spark(spark, train_pd, columns)
    feature_model = sp.fit_features(raw_dev, features)
    dev_df = feature_model.transform(raw_dev).select("features", *columns).cache()
    heads = {}
    for family, aspect in itertools.product(selection.FAMILIES, aspects):
        classes, setting = class_lists[aspect], best[family][aspect]["setting"]
        fitted = None
        if len(classes) >= 2:
            fitted = sp.make_classifier(
                setting, f"label_{aspect}", weight_column(aspect, setting["weight_strength"], strengths),
                sp.output_columns(family, aspect)).fit(dev_df)
        heads[(family, aspect)] = sp.head_stages(aspect, fitted, classes)
    dev_df.unpersist()
    family_models = {f: sp.combine(feature_model, [heads[(f, a)] for a in aspects])
                     for f in selection.FAMILIES}
    family_fit_seconds = time.time() - started
    missing = {a: [c for c in CLASSES if c not in class_lists[a]] for a in aspects}
    for aspect, gone in missing.items():
        if gone:
            print(f"WARNING {aspect}: no {gone} examples in dev, so no model can predict them.")

    # 3. Scoring speed: same reviews, same machine.
    started = time.time()
    print("Timing scoring speed ...", flush=True)
    speed_count, speed_runs, speed_median = sp.time_scoring(family_models, speed_reviews, aspects,
                                                            rules["speed_repeats"])
    speed_seconds = time.time() - started

    # 4. Apply the selection rules. Only dev results and speed go in.
    compared = [a for a in aspects if len(classes_in(prep.random_rows(dev)[a])) >= 2]
    if not compared:
        raise ValueError("No aspect has two classes in dev; nothing can be compared.")
    summaries = {f: {**selection.family_summary(best[f], compared),
                     "scoring_seconds_median": speed_median[f]} for f in selection.FAMILIES}
    overall, steps = selection.choose_family(summaries, speed_median, rules)
    chosen_family = selection.apply_exceptions(overall, best, compared, rules)

    per_aspect, cv_table, cv_class_table = {}, [], []
    for aspect in aspects:
        baselines = {name: evaluate_candidate(dev, aspect, output)
                     for name, output in baseline_oof(dev, aspect).items()}
        for name, result in baselines.items():
            cv_table.append(table_row(aspect, name, result))
            cv_class_table += class_rows(aspect, name, result)
        for family in selection.FAMILIES:
            cv_table.append(table_row(aspect, family, best[family][aspect]))
            cv_class_table += class_rows(aspect, family, best[family][aspect])
        family, checks = chosen_family.get(aspect, (overall, []))
        record = best[family][aspect]
        passed = aspect in compared and selection.passes_baselines(
            record["macro_f1"], baselines["majority_baseline"]["macro_f1"],
            baselines["rating_baseline"]["macro_f1"])
        per_aspect[aspect] = {
            "family": family, "is_exception": family != overall, "exception_checks": checks,
            "setting": record["setting"], "cv_macro_f1": record["macro_f1"],
            "cv_fold_macro_f1": record["fold_macro_f1"],
            "cv_majority_macro_f1": baselines["majority_baseline"]["macro_f1"],
            "cv_rating_macro_f1": baselines["rating_baseline"]["macro_f1"],
            "status": "passed" if passed else "did_not_pass",
            "classes": class_lists[aspect], "classes_missing_in_dev": missing[aspect],
            "validation_support_random_rows": {c: record["per_class"][c]["support"] for c in CLASSES},
            "training_support_all_dev_rows": {c: int((dev[aspect] == c).sum()) for c in CLASSES}}
    write_csv(out_dir / "table_cv_by_aspect.csv", cv_table)
    write_csv(out_dir / "table_cv_by_class.csv", cv_class_table)

    needs_confidence_decision = [a for a in aspects if per_aspect[a]["family"] == "linear_svc"]
    selected = {
        "rules": rules, "features": features, "overall_family": overall, "family_steps": steps,
        "family_summaries": summaries, "aspects_compared": compared,
        "aspects_left_out_of_comparison": [a for a in aspects if a not in compared],
        "per_aspect": per_aspect,
        "passed_aspects": [a for a in aspects if per_aspect[a]["status"] == "passed"],
        "failed_aspects": [a for a in aspects if per_aspect[a]["status"] != "passed"],
        "linear_svc_aspects_without_probabilities": needs_confidence_decision,
        "speed": {"reviews": speed_count, "runs_seconds": speed_runs, "median_seconds": speed_median,
                  "reviews_per_second": {f: speed_count / s for f, s in speed_median.items()},
                  "cores": spark.sparkContext.defaultParallelism, "spark_master": spark.sparkContext.master,
                  "input": str(speed_input)}}
    # Saved before any test row is scored.
    (out_dir / "selection.json").write_text(json.dumps(selected, indent=2))
    print(f"Selected overall: {overall}; exceptions: "
          f"{ {a: v['family'] for a, v in per_aspect.items() if v['is_exception']} }", flush=True)

    # 5. Save the final model.
    started = time.time()
    model = sp.combine(feature_model, [heads[(per_aspect[a]["family"], a)] for a in aspects])
    model.write().overwrite().save(str(out_dir / "model"))
    model = sp.load_model(out_dir / "model")
    save_seconds = time.time() - started
    model_version = f"{product_type}-{run_name}"
    (out_dir / "model_info.json").write_text(json.dumps(
        {"model_version": model_version, "product_type": product_type, "aspects": aspects,
         "classes": class_lists, "families": {a: per_aspect[a]["family"] for a in aspects},
         "status": {a: per_aspect[a]["status"] for a in aspects}}, indent=2))

    # 6. Final reporting on the test rows: every family, the selection and both baselines.
    test_df = sp.to_spark(spark, test).selectExpr("*", f"'{product_type}' AS product_type")
    outputs = {}
    for name, candidate in [*family_models.items(), ("selected", model)]:
        scored = sp.to_scored(candidate.transform(test_df), aspects, model_version).toPandas()
        outputs[name] = {(r.review_id, r.aspect): r.sentiment for r in scored.itertuples()}
    test_table, test_class_table, test_predictions = [], [], []
    for aspect in aspects:
        truth = list(test[aspect])
        guesses = {"majority_baseline": majority_baseline(list(dev[aspect]))(test),
                   "rating_baseline": rating_baseline(list(dev["rating"]), list(dev[aspect]))
                   (list(test["rating"]))}
        guesses.update({name: [out[(i, aspect)] for i in test["review_id"]] for name, out in outputs.items()})
        for name, guess in guesses.items():
            result = score(truth, guess)
            test_table.append(table_row(aspect, name, result))
            test_class_table += class_rows(aspect, name, result)
            if name == "selected":
                per_aspect[aspect]["test"] = result
        test_predictions += [{"review_id": i, "aspect": aspect, "llm": truth[n],
                              **{name: guess[n] for name, guess in guesses.items()}}
                             for n, i in enumerate(test["review_id"])]
        print(f"{aspect}: {per_aspect[aspect]['family']} | CV {per_aspect[aspect]['cv_macro_f1']:.3f}"
              f" | test {per_aspect[aspect]['test']['macro_f1']:.3f} | {per_aspect[aspect]['status']}",
              flush=True)
    write_csv(out_dir / "table_test_by_aspect.csv", test_table)
    write_csv(out_dir / "table_test_by_class.csv", test_class_table)
    write_csv(out_dir / "test_predictions.csv", test_predictions)

    timings = {"cv_seconds": round(cv_seconds, 1), "cv_feature_seconds": round(cv_feature_seconds, 1),
               "family_fit_seconds": round(family_fit_seconds, 1), "save_seconds": round(save_seconds, 1),
               "speed_benchmark_seconds": round(speed_seconds, 1)}
    details = {"model_version": model_version, "aspects": aspects, "selection": selected,
               "per_aspect": per_aspect, "timings": timings}
    tracker.log_final(details, model)
    if needs_confidence_decision:
        print(f"PAUSED BEFORE REGISTRATION: Linear SVC was selected for {needs_confidence_decision} and has "
              "no probabilities. Decide how to fill confidence first.")
    if selected["failed_aspects"]:
        print(f"DID NOT PASS the baselines on validation: {selected['failed_aspects']}")
    return details, spark


def main(argv=None):
    config = json.loads((ROOT / "config.json").read_text())
    cfg = config["training"]
    p = argparse.ArgumentParser(description="Benchmark, select and train the multi-label aspect model.")
    p.add_argument("--product-type", default=cfg.get("product_type"))
    p.add_argument("--run-name", required=True)
    p.add_argument("--speed-input", help="reviews used to time scoring (required unless --check-data)")
    p.add_argument("--check-data", action="store_true", help="check data and splits, then stop")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--spark-local-dir", help="folder for Spark's temporary files")
    args = p.parse_args(argv)
    if not args.check_data and not args.speed_input:
        p.error("--speed-input is required: speed is part of the selection rules")

    aspects = config["labeling"]["aspects"].get(args.product_type)
    if not aspects:
        sys.exit(f"Add the aspect list for {args.product_type} to config.json under labeling.")
    try:
        data, info = prepare(cfg, args.product_type, aspects)
    except ValueError as e:
        sys.exit(str(e))

    print(json.dumps(info, indent=2))
    warnings = prep.label_warnings(data, aspects)
    if not info["has_sample_source_column"]:
        warnings.insert(0, "The reviews file has no sample_source column, so every row is treated as random. "
                           "If it contains keyword top-ups, stop and use the file that marks them.")
    for line in warnings:
        print("WARNING", line)
    if args.check_data:
        print("DATA CHECK ONLY: no model was trained.")
        return

    out_dir = resolve(cfg["output_dir"], args.product_type) / args.product_type / args.run_name
    if (out_dir / "selection.json").exists():
        sys.exit(f"{out_dir} already has results. Choose a new --run-name.")
    out_dir.mkdir(parents=True, exist_ok=True)
    use_mlflow = cfg["mlflow"]["enabled"] and not args.no_mlflow
    tracker = MlflowTracking(cfg["mlflow"], ROOT, args.product_type, args.run_name) if use_mlflow else NoTracking()
    data[["review_id", "parent_asin", "sample_source", "split", "fold"]].to_csv(out_dir / "split_assignments.csv", index=False)

    started = time.time()
    try:
        details, spark = train(data, aspects, cfg, out_dir, tracker, args.product_type, args.run_name,
                               args.speed_input, args.spark_local_dir)
    except ValueError as e:
        sys.exit(str(e))
    if details["selection"]["speed"]["reviews"] < MIN_SPEED_REVIEWS:
        warnings.append(f"Speed was timed on fewer than {MIN_SPEED_REVIEWS} reviews; do not rely on it.")
        print("WARNING", warnings[-1])
    summary = {"product_type": args.product_type, "run_name": args.run_name, "data": info,
               "settings": {k: cfg[k] for k in ["split", "features", "grids", "selection"]},
               "total_seconds": round(time.time() - started, 1), "spark_version": spark.version,
               "spark_master": spark.sparkContext.master,
               "cores": spark.sparkContext.defaultParallelism, "mlflow": use_mlflow,
               "warnings": warnings, **details}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    spark.stop()
    print(f"Done in {summary['total_seconds']}s. Results in {out_dir}")


if __name__ == "__main__":
    main()
