"""Compare the LLM and the Spark model with human labels, on the same reviews.

  python src/eval/evaluate.py --product-type coffee_makers \
      --human <filled sheet.csv> --sheet-ids data/labeling/sheet_ids_do_not_edit.csv --sheet-set answer_key_120 \
      --llm data/labeling/outputs/coffee_makers/full/labels.csv \
      --spark data/scored/coffee_makers/answer_key/scored \
      --output data/eval/coffee_makers/v1

--human is a filled labeling sheet (pos/neg/neu, blank = not mentioned, done=Y),
or a file in the labels/ format with label_source=human. --spark is optional.
Scores on held-out LLM labels come from training (results_test.csv).
No API calls.
"""
import argparse
import csv
import io
import json
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
import prep  # noqa: E402
from metrics import score  # noqa: E402

CODES = {"pos": "positive", "neg": "negative", "neu": "neutral", "": "not_mentioned"}
FEW_MENTIONS = 10
KEYS = ["n", "true_mentions", "macro_f1", "macro_precision", "macro_recall", "mention_precision",
        "mention_recall", "sentiment_accuracy_all_mentions", "sentiment_accuracy_found_mentions"]


def read_sheet(path, ids_path, set_name, aspects, allow_partial=False):
    """Turn a filled sheet into one row per review with one column per aspect."""
    lines = Path(path).read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(lines)))
    # Some spreadsheet apps add a title line above the header.
    header = next((i for i, r in enumerate(rows[:5]) if r and r[0].strip().lower() == "row"), None)
    if header is None:
        raise ValueError("No header line starting with 'row' was found in the sheet.")
    names = [c.strip() for c in rows[header]]
    sheet = pd.DataFrame([r[:len(names)] + [""] * (len(names) - len(r)) for r in rows[header + 1:]
                          if any(c.strip() for c in r)], columns=names)
    prep.require_columns(sheet, ["row", "done", *aspects], "Human sheet")
    if sheet["row"].duplicated().any():
        raise ValueError("The sheet has the same row id twice.")

    ids = pd.read_csv(ids_path, dtype=str)
    if set_name:
        ids = ids[ids["set"] == set_name]
    ids = ids[["row", "review_id"]]  # the other columns of this file are not used
    unknown = set(sheet["row"]) - set(ids["row"])
    if unknown:
        raise ValueError(f"{len(unknown)} sheet rows are not in the id file for this set.")

    done = sheet["done"].str.strip().str.upper() == "Y"
    unfinished = len(ids) - int(done.sum())
    if unfinished and not allow_partial:
        raise ValueError(f"{unfinished} of {len(ids)} rows are not marked done=Y. "
                         "Finish them, or use --allow-partial for a check.")
    sheet = sheet[done].copy()
    for aspect in aspects:
        values = sheet[aspect].str.strip().str.lower()
        bad = sheet.loc[~values.isin(list(CODES)), "row"].tolist()
        if bad:
            raise ValueError(f"Unknown code in column {aspect}, rows: {bad[:10]}. Use pos, neg, neu or blank.")
        sheet[aspect] = values.map(CODES)
    return sheet.merge(ids, on="row", validate="one_to_one")[["review_id", *aspects]], unfinished


def read_long(path, aspects, review_ids, name):
    """labels/ or scored/ format -> {(review_id, aspect): sentiment}, for the wanted reviews."""
    df = prep.read_table(path)
    prep.require_columns(df, ["review_id", "aspect", "sentiment"], name)
    df = df.assign(review_id=df["review_id"].astype(str))
    df = df[df["review_id"].isin(review_ids) & df["aspect"].isin(aspects)]
    if df.duplicated(["review_id", "aspect"]).any():
        raise ValueError(f"{name} has the same review and aspect twice.")
    bad = set(df["sentiment"]) - set(prep.SENTIMENTS)
    if bad:
        raise ValueError(f"{name} has unknown sentiments: {sorted(map(str, bad))}")
    missing = len(review_ids) * len(aspects) - len(df)
    if missing:
        raise ValueError(f"{name} is missing {missing} labels for the human-labeled reviews.")
    return {(r.review_id, r.aspect): r.sentiment for r in df.itertuples()}


def read_human_long(path, aspects):
    df = prep.read_table(path)
    prep.require_columns(df, ["review_id", "aspect", "sentiment", "label_source"], "Human labels")
    if set(df["label_source"]) != {"human"}:
        raise ValueError("--human must contain only label_source=human.")
    ids = sorted(df["review_id"].astype(str).unique())
    lookup = read_long(path, aspects, ids, "Human labels")
    return pd.DataFrame([{"review_id": i, **{a: lookup[(i, a)] for a in aspects}} for i in ids])


def compare(human, aspects, llm, spark=None):
    ids = list(human["review_id"])
    pairs = {"llm_vs_human": (None, llm)}
    if spark is not None:
        pairs["spark_vs_human"] = (None, spark)
        pairs["spark_vs_llm"] = (llm, spark)
    rows = []
    for aspect in aspects:
        for name, (truth_source, predicted_source) in pairs.items():
            truth = (list(human[aspect]) if truth_source is None
                     else [truth_source[(i, aspect)] for i in ids])
            result = score(truth, [predicted_source[(i, aspect)] for i in ids])
            human_mentions = int((human[aspect] != "not_mentioned").sum())
            rows.append({"aspect": aspect, "comparison": name, **{k: result[k] for k in KEYS},
                         "human_mentions": human_mentions,
                         "too_few_to_judge": human_mentions < FEW_MENTIONS})
    return rows


def summarize(rows):
    """Averages across aspects, with and without the aspects that have too few mentions."""
    out = {}
    for name in sorted({r["comparison"] for r in rows}):
        chosen = [r for r in rows if r["comparison"] == name]
        enough = [r for r in chosen if not r["too_few_to_judge"]]
        out[name] = {"mean_macro_f1_all_aspects": statistics.mean(r["macro_f1"] for r in chosen),
                     "mean_macro_f1_aspects_with_enough_mentions":
                         statistics.mean(r["macro_f1"] for r in enough) if enough else None,
                     "aspects_with_enough_mentions": [r["aspect"] for r in enough]}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare LLM and Spark labels with human labels.")
    p.add_argument("--product-type", required=True)
    p.add_argument("--human", required=True)
    p.add_argument("--sheet-ids", help="needed when --human is a labeling sheet")
    p.add_argument("--sheet-set", help="e.g. answer_key_120")
    p.add_argument("--llm", required=True)
    p.add_argument("--spark")
    p.add_argument("--output", required=True)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--note", default="", help="e.g. whether these reviews influenced the prompt")
    args = p.parse_args(argv)

    aspects = json.loads((ROOT / "config.json").read_text())["labeling"]["aspects"].get(args.product_type)
    if not aspects:
        sys.exit(f"Add the aspect list for {args.product_type} to config.json first.")
    try:
        if args.sheet_ids:
            human, unfinished = read_sheet(args.human, args.sheet_ids, args.sheet_set, aspects,
                                           args.allow_partial)
        else:
            human, unfinished = read_human_long(args.human, aspects), 0
        if human.empty:
            raise ValueError("No finished human rows.")
        ids = list(human["review_id"])
        llm = read_long(args.llm, aspects, ids, "LLM labels")
        spark = read_long(args.spark, aspects, ids, "Spark predictions") if args.spark else None
    except ValueError as e:
        sys.exit(str(e))

    rows = compare(human, aspects, llm, spark)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "human_comparison.csv", index=False)
    summary = {"reviews": len(ids), "unfinished_rows_skipped": unfinished, "note": args.note,
               "few_mentions_threshold": FEW_MENTIONS, "averages": summarize(rows)}
    (out / "human_summary.json").write_text(json.dumps(summary, indent=2))
    table = pd.DataFrame(rows).pivot(index="aspect", columns="comparison", values="macro_f1").reindex(aspects)
    table["human_mentions"] = [int((human[a] != "not_mentioned").sum()) for a in aspects]
    print(table.round(3).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
