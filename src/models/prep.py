"""Load reviews and labels, hold out the answer key, and split by product.

Plain pandas, no Spark.
"""
import re
from pathlib import Path

import pandas as pd

SENTIMENTS = ["not_mentioned", "positive", "negative", "neutral"]
SPLITS = ["dev", "test"]
RANDOM = "random"
REVIEW_COLUMNS = ["review_id", "parent_asin", "rating", "title", "text", "helpful_vote", "verified_purchase"]


def read_table(path):
    path = Path(path)
    if not path.exists():
        raise ValueError(f"File not found: {path}")
    if path.is_dir() or path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"review_id": str, "parent_asin": str})


def require_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def load_reviews(path):
    df = read_table(path)
    require_columns(df, REVIEW_COLUMNS, "Reviews file")
    has_source = "sample_source" in df.columns
    df = df[REVIEW_COLUMNS + (["sample_source"] if has_source else [])].copy()
    if not has_source:
        df["sample_source"] = RANDOM  # a pool made before the keyword top-up
    values = df["sample_source"].fillna("").astype(str)
    if not (values.eq(RANDOM) | values.str.startswith("topup_")).all():
        raise ValueError('sample_source must be "random" or "topup_<aspect>" in every row.')
    df["sample_source"] = values
    df.attrs["has_sample_source"] = has_source
    for column in ["review_id", "parent_asin"]:
        if df[column].isna().any():
            raise ValueError(f"Reviews file has empty {column} values.")
        df[column] = df[column].astype(str)
    if df["review_id"].duplicated().any():
        raise ValueError("Reviews file has duplicate review_id values.")
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0).astype(float)
    df["helpful_vote"] = pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0.0).astype(float)
    df["verified_purchase"] = df["verified_purchase"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return df


def load_labels(path, aspects):
    """Return one row per review with one column per aspect, from the long labels format."""
    df = read_table(path)
    require_columns(df, ["review_id", "aspect", "sentiment", "label_source", "prompt_version"], "Labels file")
    df["review_id"] = df["review_id"].astype(str)
    if set(df["label_source"]) != {"llm"}:
        raise ValueError("Training labels must all have label_source=llm. Human labels are for evaluation only.")
    if df["prompt_version"].nunique() != 1:
        raise ValueError("Labels mix several prompt versions.")
    unknown = set(df["aspect"]) - set(aspects)
    if unknown:
        raise ValueError(f"Labels contain aspects that are not in config.json: {sorted(unknown)}")
    bad = set(df["sentiment"]) - set(SENTIMENTS)
    if bad:
        raise ValueError(f"Labels contain unknown sentiments: {sorted(map(str, bad))}")
    if df.duplicated(["review_id", "aspect"]).any():
        raise ValueError("Labels contain the same review and aspect twice.")
    wide = df.pivot(index="review_id", columns="aspect", values="sentiment")
    wide = wide.reindex(columns=aspects)
    incomplete = int(wide.isna().any(axis=1).sum())
    if incomplete:
        raise ValueError(f"{incomplete} reviews do not have a label for every aspect.")
    wide.columns.name = None
    return wide.reset_index(), df["prompt_version"].iloc[0]


def text_key(text):
    """Texts that differ only in case, spacing or punctuation count as repeats."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_holdout_ids(path, set_name=None):
    df = read_table(path)
    require_columns(df, ["review_id"], "Holdout file")
    if "set" in df.columns and set_name:
        df = df[df["set"] == set_name]
    ids = set(df["review_id"].astype(str))
    if not ids:
        raise ValueError("The holdout list is empty. Check holdout_set in config.json.")
    return ids


def apply_holdout(reviews, holdout_ids, mode):
    """Remove the answer key from the reviews, before labels are joined.

    mode "products": also remove every other review of those products.
    mode "reviews": remove only the listed reviews.
    Reviews that repeat a held-out text are removed in both modes.
    `reviews` must contain every held-out review, so their products are known.
    """
    if mode not in ("products", "reviews"):
        raise ValueError('holdout_mode must be "products" or "reviews".')
    held = reviews[reviews["review_id"].isin(holdout_ids)]
    if len(held) != len(holdout_ids):
        raise ValueError(f"Only {len(held)} of {len(holdout_ids)} held-out reviews are in the reviews file. "
                         "Use the full label pool so the holdout can be applied safely.")
    drop = reviews["review_id"].isin(holdout_ids)
    if mode == "products":
        drop |= reviews["parent_asin"].isin(held["parent_asin"])
    held_texts = set(held["text"].map(text_key)) - {""}
    drop |= reviews["text"].map(text_key).isin(held_texts)
    return reviews[~drop].copy()


def split_groups(df):
    """Group products that share a repeated text, so neither can cross splits."""
    parent = {p: p for p in df["parent_asin"].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keys = df["text"].map(text_key)
    for key, products in df.groupby(keys)["parent_asin"]:
        if not key:
            continue
        unique = list(products.unique())
        for other in unique[1:]:
            parent[find(other)] = find(unique[0])
    return df["parent_asin"].map(find)


def random_rows(df):
    """The randomly picked reviews: the only ones that may be scored or counted."""
    return df[df["sample_source"] == RANDOM]


def assign_splits(df, test_share, folds, seed):
    """Add `split` ("dev" or "test") and `fold` (0..folds-1 for dev rows, -1 for test).

    Whole product groups are assigned together. Sizes are set by the RANDOM rows
    only. Keyword top-up rows are for training: they never enter the test set, and
    top-ups of test products are dropped. A top-up in a dev group shares that
    group's fold, so it never trains the model that is validated on its product.
    """
    if not 0 < test_share < 1 or folds < 2:
        raise ValueError("test must be between 0 and 1, and folds at least 2.")
    df = df.copy()
    is_random = df["sample_source"] == RANDOM
    group = split_groups(df)
    sizes = group[is_random].value_counts().sort_index().sample(frac=1, random_state=seed)
    names = [-1] + list(range(folds))  # -1 is the test set
    total = int(is_random.sum())
    targets = {n: total * (test_share if n == -1 else (1 - test_share) / folds) for n in names}
    filled = {n: 0 for n in names}
    where = {}
    for name, size in sizes.items():
        # Send each group to the part that is furthest below its target.
        part = max(names, key=lambda n: (targets[n] - filled[n]) / targets[n])
        where[name] = part
        filled[part] += size
    if any(filled[n] == 0 for n in names):
        raise ValueError("Too few products to fill the test set and every fold.")
    # Groups with only top-ups can never be scored: spread them over the folds, never test.
    only_topup = group[~group.isin(sizes.index)].value_counts().sort_index().sample(frac=1, random_state=seed)
    added = {n: 0 for n in range(folds)}
    for name, size in only_topup.items():
        part = min(added, key=added.get)
        where[name] = part
        added[part] += size
    df["fold"] = group.map(where).astype(int)
    df = df[~((df["fold"] == -1) & (df["sample_source"] != RANDOM))].copy()
    df["split"] = df["fold"].map(lambda f: "test" if f == -1 else "dev")
    check_splits(df)
    return df


def check_splits(df):
    for column, values in [("product", df["parent_asin"]), ("repeated text", df["text"].map(text_key))]:
        spread = df.assign(v=values)
        spread = spread[spread["v"] != ""].groupby("v")["fold"].nunique()
        if (spread > 1).any():
            raise AssertionError(f"A {column} crosses the test set or the folds.")
    if ((df["split"] == "test") & (df["sample_source"] != RANDOM)).any():
        raise AssertionError("A keyword top-up review reached the test set.")


def mention_rates(df, aspects):
    """How often each aspect is mentioned (by the given labels), in random rows only."""
    rows = random_rows(df)
    return {a: {"random_reviews": len(rows), "mentions": int((rows[a] != "not_mentioned").sum()),
                "rate": float((rows[a] != "not_mentioned").mean()) if len(rows) else None}
            for a in aspects}


def label_warnings(df, aspects, minimum=10):
    """Point out classes with too few examples to score reliably (random rows only)."""
    warnings = []
    scored = random_rows(df)
    for aspect in aspects:
        for split in SPLITS:
            counts = scored.loc[scored["split"] == split, aspect].value_counts()
            low = {s: int(counts.get(s, 0)) for s in SENTIMENTS if counts.get(s, 0) < minimum}
            if low:
                warnings.append(f"{aspect} / {split} (random rows): fewer than {minimum} examples for {low}")
    return warnings
