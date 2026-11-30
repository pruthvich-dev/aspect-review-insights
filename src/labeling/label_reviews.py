"""Label reviews with aspect-level sentiment using Claude.


Preview:
  python src/labeling/label_reviews.py --product-type coffee_makers \
      --input data/label_pool/coffee_makers.csv --run-name pilot \
      --ids data/labeling/pilot_ids.csv
Paid run:
  add: --run --budget-usd 0.50

Outputs in data/labeling/outputs/<product_type>/<run_name>/:
  labels.csv  review_id, aspect, sentiment, label_source, prompt_version
  quotes.csv  review_id, aspect, quote, quote_found, model, prompt_version
  run_log.jsonl  one summary per paid run (tokens, cost, time, failures)

Every response is saved in data/labeling/cache/, so a rerun does not pay again
for a review already labeled with the same model and prompt. Spending is
recorded in data/labeling/spend_log.jsonl, and --budget-usd caps the TOTAL
recorded there, across all runs.
"""
import argparse
import csv
import hashlib
import html
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
WORK_DIR = ROOT / "data" / "labeling"

SENTIMENTS = ["positive", "negative", "neutral", "not_mentioned"]
PRODUCT_NAMES = {"coffee_makers": "coffee makers", "vacuums": "vacuums", "blenders": "blenders"}
MAX_TOKENS = 1500
# USD per 1M tokens, for prompts up to 100K tokens. Check current rates in the Console.
PRICES = {"claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01}}


# ---------- inputs ----------

def clean_text(value):
    """Same cleanup as the hand-labeling sheets: HTML entities, line breaks, video tags."""
    text = html.unescape("" if pd.isna(value) else str(value))
    text = re.sub(r"<br\s*/?>|\[\[VIDEOID:[^\]]*\]\]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_reviews(path, ids_path=None, limit=None):
    path = Path(path)
    if path.is_dir() or path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=["review_id", "title", "text"])
    else:
        df = pd.read_csv(path, dtype={"review_id": str})
    missing = {"review_id", "title", "text"} - set(df.columns)
    if missing:
        sys.exit(f"Input is missing columns: {sorted(missing)}")
    df["review_id"] = df["review_id"].astype(str)
    if df["review_id"].duplicated().any():
        sys.exit("Input has duplicate review_id values.")
    if ids_path:
        wanted = pd.read_csv(ids_path, dtype=str)["review_id"].drop_duplicates().tolist()
        unknown = set(wanted) - set(df["review_id"])
        if unknown:
            sys.exit(f"{len(unknown)} ids in {ids_path} are not in the input.")
        df = df.set_index("review_id").loc[wanted].reset_index()
    if limit is not None:
        df = df.head(limit)
    # Only the id, title and text are kept. The star rating is never sent to the model.
    return [{"review_id": r.review_id, "title": clean_text(r.title), "text": clean_text(r.text)}
            for r in df.itertuples()]


# ---------- prompt and response format ----------

def build_system_prompt(product_type):
    version = load_config()["labeling"]["prompt_versions"].get(product_type)
    if not version:
        sys.exit(f"No prompt version set for {product_type} in config.json.")
    common = (PROMPT_DIR / "common_v1.md").read_text()
    aspects = (PROMPT_DIR / f"{version}.md").read_text()
    prompt = common.replace("{product_name}", PRODUCT_NAMES[product_type]) + "\n" + aspects
    return version, prompt


def load_config():
    return json.loads((ROOT / "config.json").read_text())


def response_schema(aspects):
    item = {"type": "object",
            "properties": {"sentiment": {"type": "string", "enum": SENTIMENTS},
                           "quote": {"type": "string"}},
            "required": ["sentiment", "quote"], "additionalProperties": False}
    return {"type": "object", "properties": {a: item for a in aspects},
            "required": list(aspects), "additionalProperties": False}


def user_message(review):
    return f"<review>\n<title>{review['title']}</title>\n<text>{review['text']}</text>\n</review>"


def normalize(s):
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def parse_labels(raw, aspects, review):
    """Check the model's JSON. Raises ValueError if it cannot be used."""
    data = json.loads(raw)
    if set(data) != set(aspects):
        raise ValueError("aspects missing or unexpected")
    sources = [normalize(review["title"]), normalize(review["text"])]
    labels = {}
    for aspect in aspects:
        sentiment, quote = data[aspect]["sentiment"], data[aspect]["quote"]
        if sentiment not in SENTIMENTS:
            raise ValueError(f"invalid sentiment for {aspect}")
        if sentiment == "not_mentioned":
            labels[aspect] = {"sentiment": sentiment, "quote": "", "quote_found": None}
        else:
            q = normalize(quote).strip('"')
            labels[aspect] = {"sentiment": sentiment, "quote": quote,
                              "quote_found": bool(q) and any(q in s for s in sources)}
    return labels


# ---------- cost ----------

def call_cost(model, usage):
    p = PRICES[model]
    return (usage["input_tokens"] * p["input"] + usage["output_tokens"] * p["output"]
            + usage["cache_write"] * p["cache_write"] + usage["cache_read"] * p["cache_read"]) / 1e6


def approx_tokens(s):
    return len(s) // 3 + 1  # deliberately on the high side; real usage comes from the API


def worst_case_cost(model, system, schema, review):
    """Upper-end cost of one call: no cache discount and a full-length reply."""
    p = PRICES[model]
    tokens_in = approx_tokens(system) + approx_tokens(json.dumps(schema)) + approx_tokens(user_message(review)) + 500
    return (tokens_in * p["cache_write"] + MAX_TOKENS * p["output"]) / 1e6


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"Warning: skipped an unreadable line in {path.name}")
    return rows


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    with path.open("a") as f:
        f.write(("\n" if needs_newline else "") + json.dumps(row) + "\n")


# ---------- API ----------

def make_client():
    from anthropic import Anthropic
    from dotenv import dotenv_values

    key = (dotenv_values(ROOT / ".env").get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        sys.exit("No ANTHROPIC_API_KEY in .env. Copy .env.example to .env and add your key.")
    # Use only the project's key, and send it only to Anthropic's own API.
    return Anthropic(api_key=key, base_url="https://api.anthropic.com", max_retries=3, timeout=60.0)


def call_model(client, model, system, schema, review):
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        thinking={"type": "disabled"},
        # The instructions are identical in every call, so cache them.
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": user_message(review)}],
    )
    u = response.usage
    usage = {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0,
             "cache_write": u.cache_creation_input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0}
    text = next((b.text for b in response.content if b.type == "text"), "")
    return response.stop_reason, text, usage, response.model


def run_calls(client, todo, model, system, schema, aspects, key, cache_path, spend_path,
              budget, run_name, workers):
    """Label the reviews in `todo`. Stops before the recorded total could pass the budget."""
    lock = threading.Lock()
    stop = threading.Event()
    state = {"spent": sum(r["cost_usd"] for r in read_jsonl(spend_path)), "reserved": 0.0,
             "errors_in_row": 0, "calls": 0, "cost": 0.0, "failures": [], "stop_reason": None,
             "tokens": {"input_tokens": 0, "output_tokens": 0, "cache_write": 0, "cache_read": 0}}

    def halt(message):
        state["stop_reason"] = state["stop_reason"] or message
        stop.set()

    def one(review):
        reserve = worst_case_cost(model, system, schema, review)
        with lock:
            if stop.is_set():
                return
            if state["spent"] + state["reserved"] + reserve > budget:
                halt("budget limit reached")
                return
            state["reserved"] += reserve
        try:
            stop_reason, text, usage, served_by = call_model(client, model, system, schema, review)
        except Exception as e:  # the SDK has already retried temporary errors
            status = getattr(e, "status_code", None)
            with lock:
                state["reserved"] -= reserve
                state["failures"].append({"review_id": review["review_id"], "reason": type(e).__name__})
                state["errors_in_row"] += 1
                if status in (400, 401, 403, 404):
                    # Key, model or request problem: every later call would fail the same way.
                    halt(f"{type(e).__name__}: {getattr(e, 'message', e)}")
                elif state["errors_in_row"] >= 5:
                    halt("5 errors in a row")
            return

        cost = call_cost(model, usage)
        problem, labels = None, None
        if stop_reason != "end_turn":
            problem = f"stop_reason={stop_reason}"
        else:
            try:
                labels = parse_labels(text, aspects, review)
            except (ValueError, KeyError, TypeError) as e:
                problem = f"invalid response: {e}"

        with lock:
            state["reserved"] -= reserve
            state["spent"] += cost
            state["cost"] += cost
            state["calls"] += 1
            state["errors_in_row"] = 0
            for k, v in usage.items():
                state["tokens"][k] += v
            append_jsonl(spend_path, {"time": time.time(), "run_name": run_name,
                                      "review_id": review["review_id"], "cost_usd": cost, **usage})
            row = {**key, "review_id": review["review_id"], "ok": problem is None,
                   "problem": problem, "served_by": served_by, "raw": text, "labels": labels,
                   "usage": usage}
            append_jsonl(cache_path, row)
            if problem:
                state["failures"].append({"review_id": review["review_id"], "reason": problem})
            if state["calls"] % 100 == 0:
                print(f"  {state['calls']} calls, ${state['cost']:.4f} this run")

    started = time.time()
    # The first call goes alone: it fills the prompt cache and surfaces setup errors cheaply.
    if todo:
        one(todo[0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo[1:]))
    state["seconds"] = round(time.time() - started, 1)
    return state


# ---------- outputs ----------

def cached_results(cache_path, key):
    done = {}
    for row in read_jsonl(cache_path):
        if row.get("ok") and all(row.get(k) == v for k, v in key.items()):
            done[row["review_id"]] = row
    return done


def write_outputs(out_dir, reviews, done, aspects, version, model):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [(r["review_id"], a, done[r["review_id"]]["labels"][a])
            for r in reviews if r["review_id"] in done for a in aspects]
    with (out_dir / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "aspect", "sentiment", "label_source", "prompt_version"])
        w.writerows((rid, a, v["sentiment"], "llm", version) for rid, a, v in rows)
    with (out_dir / "quotes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "aspect", "quote", "quote_found", "model", "prompt_version"])
        w.writerows((rid, a, v["quote"], v["quote_found"], model, version)
                    for rid, a, v in rows if v["sentiment"] != "not_mentioned")
    return len(rows), sum(1 for *_, v in rows if v["quote_found"] is False)


# ---------- main ----------

def main(argv=None):
    p = argparse.ArgumentParser(description="Label reviews with Claude. Previews unless --run is given.")
    p.add_argument("--product-type", required=True, choices=sorted(PRODUCT_NAMES))
    p.add_argument("--input", required=True, help="CSV file, Parquet file or Parquet folder")
    p.add_argument("--run-name", required=True, help="e.g. pilot or full")
    p.add_argument("--ids", help="CSV with a review_id column: label only these")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--run", action="store_true", help="make paid API calls")
    p.add_argument("--budget-usd", type=float, help="cap on TOTAL recorded spend; required with --run")
    args = p.parse_args(argv)
    if args.run and (args.budget_usd is None or args.budget_usd <= 0):
        p.error("--run needs --budget-usd")

    cfg = load_config()["labeling"]
    model, aspects = cfg["model"], cfg["aspects"].get(args.product_type)
    if not aspects:
        sys.exit(f"Add the aspect list for {args.product_type} to config.json first.")
    if model not in PRICES:
        sys.exit(f"Add prices for {model} to PRICES before running it.")
    version, system = build_system_prompt(args.product_type)
    schema = response_schema(aspects)
    reviews = load_reviews(args.input, args.ids, args.limit)

    # The hash means an edited prompt is never mixed up with earlier cached answers.
    prompt_hash = hashlib.sha256((system + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[:12]
    key = {"model": model, "prompt_version": version, "prompt_hash": prompt_hash}
    cache_path = WORK_DIR / "cache" / f"{args.product_type}.jsonl"
    spend_path = WORK_DIR / "spend_log.jsonl"
    out_dir = WORK_DIR / "outputs" / args.product_type / args.run_name

    done = cached_results(cache_path, key)
    todo = [r for r in reviews if r["review_id"] not in done]
    spent = sum(r["cost_usd"] for r in read_jsonl(spend_path))
    price = PRICES[model]
    fixed = approx_tokens(system) + approx_tokens(json.dumps(schema))
    review_tokens = sum(approx_tokens(user_message(r)) for r in todo)
    out_tokens = 250 * len(todo)  # assumed reply size
    no_cache = ((fixed * len(todo) + review_tokens) * price["input"] + out_tokens * price["output"]) / 1e6

    print(f"Model {model} | prompt {version} (hash {prompt_hash}) | {len(aspects)} aspects")
    print(f"Reviews selected: {len(reviews)} | already cached: {len(reviews) - len(todo)} | to call: {len(todo)}")
    print(f"Rough estimate without cache savings: ${no_cache:.4f} (assumes 250 output tokens per review)")
    print(f"Spend recorded so far: ${spent:.4f}")

    if not args.run:
        print("PREVIEW ONLY: no API call was made. Add --run --budget-usd <limit> to label.")
        return

    if todo:
        client = make_client()
        state = run_calls(client, todo, model, system, schema, aspects, key, cache_path, spend_path,
                          args.budget_usd, args.run_name, args.workers)
        summary = {"time": time.time(), "run_name": args.run_name, **key, "calls": state["calls"],
                   "cost_usd": round(state["cost"], 6), "total_spend_usd": round(state["spent"], 6),
                   "seconds": state["seconds"], "workers": args.workers, "tokens": state["tokens"],
                   "failures": state["failures"], "stopped_early": state["stop_reason"]}
        append_jsonl(out_dir / "run_log.jsonl", summary)
        print(f"Calls: {state['calls']} | cost: ${state['cost']:.4f} | total recorded: ${state['spent']:.4f}"
              f" | time: {state['seconds']}s | failures: {len(state['failures'])}")
        if state["stop_reason"]:
            print(f"STOPPED EARLY: {state['stop_reason']}")

    done = cached_results(cache_path, key)
    n_rows, bad_quotes = write_outputs(out_dir, reviews, done, aspects, version, model)
    left = sum(1 for r in reviews if r["review_id"] not in done)
    print(f"Wrote {n_rows} label rows to {out_dir.relative_to(ROOT)} | quotes not found: {bad_quotes}"
          f" | reviews still unlabeled: {left}")


if __name__ == "__main__":
    main()
