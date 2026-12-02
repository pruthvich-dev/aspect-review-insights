"""Cost and time per million reviews: LLM versus the Spark model.

  python src/eval/cost_report.py \
      --llm-logs data/labeling/outputs/coffee_makers/full/run_log.jsonl \
      --training data/models/coffee_makers/v1/summary.json \
      --scoring data/scored/coffee_makers/timing_run/timing.json \
      --hourly-rate <USD per hour for the Spark machine> --output data/eval/coffee_makers/cost.json

--llm-logs: every run log that paid for the labels (same model and prompt).
Without --hourly-rate the report shows time only for Spark; it never assumes a
price. No API calls.
"""
import argparse
import json
import sys
from pathlib import Path

MIN_TIMING_REVIEWS = 10000


def llm_numbers(logs):
    runs = [json.loads(line) for path in logs for line in Path(path).read_text().splitlines() if line.strip()]
    runs = [r for r in runs if r["calls"]]
    if not runs:
        raise ValueError("No paid calls in the LLM run logs.")
    if len({(r["model"], r["prompt_hash"]) for r in runs}) > 1:
        raise ValueError("The run logs mix models or prompts.")
    cost = sum(r["cost_usd"] for r in runs)
    calls = sum(r["calls"] for r in runs)
    # Failed replies were paid for but gave no labels.
    labeled = calls - sum(1 for r in runs for f in r["failures"]
                          if f["reason"].startswith(("stop_reason", "invalid response")))
    if labeled <= 0:
        raise ValueError("No successful calls in the LLM run logs.")
    seconds = sum(r["seconds"] for r in runs)
    return {"model": runs[0]["model"], "calls": calls, "reviews_labeled": labeled, "cost_usd": cost,
            "seconds": seconds, "workers": sorted({r["workers"] for r in runs}),
            "cost_per_million_usd": cost / labeled * 1e6,
            "hours_per_million": seconds / labeled * 1e6 / 3600}


def report(llm, training, scoring, hourly_rate=None, reviews=1_000_000, passes=(1, 5, 20)):
    # Training includes benchmarking all three families. The speed test is a measurement, so it is left out.
    training_seconds = training["total_seconds"] - (training["timings"].get("speed_benchmark_seconds") or 0)
    spark_hours_per_million = scoring["read_score_write_seconds"] / scoring["reviews"] * 1e6 / 3600
    out = {"llm": llm,
           "spark": {"training_hours": training_seconds / 3600, "training_cores": training.get("cores"),
                     "scoring_hours_per_million": spark_hours_per_million,
                     "scoring_reviews_timed": scoring["reviews"], "scoring_cores": scoring["cores"],
                     "scoring_master": scoring["spark_master"],
                     "training_label_cost_usd": llm["cost_usd"], "hourly_rate_usd": hourly_rate},
           "scenario_reviews_per_pass": reviews, "warnings": []}
    if scoring["reviews"] < MIN_TIMING_REVIEWS:
        out["warnings"].append(f"Scoring was timed on only {scoring['reviews']} reviews. Fixed overhead "
                               "dominates small runs, so do not rely on the per-million figure.")
    out["warnings"].append("LLM time depends on simultaneous requests and rate limits; Spark time depends "
                           "on hardware. State both setups with any comparison.")
    out["warnings"].append("Not included: human labeling, Spark startup, model loading, storage, "
                           "failed or abandoned experiments.")
    if hourly_rate is None:
        out["warnings"].append("No --hourly-rate given, so Spark computing cost is not calculated.")
        return out

    one_time = llm["cost_usd"] + training_seconds / 3600 * hourly_rate
    spark_per_review = spark_hours_per_million * hourly_rate / 1e6
    llm_per_review = llm["cost_per_million_usd"] / 1e6
    out["spark"]["one_time_cost_usd"] = one_time
    out["spark"]["scoring_cost_per_million_usd"] = spark_per_review * 1e6
    out["scenarios"] = [{"passes": k, "reviews_scored": k * reviews,
                         "llm_total_usd": k * reviews * llm_per_review,
                         "spark_total_usd": one_time + k * reviews * spark_per_review} for k in passes]
    saving = llm_per_review - spark_per_review
    # Reviews to score before Spark's one-time cost is repaid.
    out["break_even_reviews"] = one_time / saving if saving > 0 else None
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="LLM versus Spark cost and time.")
    p.add_argument("--llm-logs", nargs="+", required=True)
    p.add_argument("--training", required=True)
    p.add_argument("--scoring", required=True)
    p.add_argument("--hourly-rate", type=float)
    p.add_argument("--reviews", type=int, default=1_000_000)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    try:
        llm = llm_numbers(args.llm_logs)
    except ValueError as e:
        sys.exit(str(e))
    out = report(llm, json.loads(Path(args.training).read_text()), json.loads(Path(args.scoring).read_text()),
                 args.hourly_rate, args.reviews)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
