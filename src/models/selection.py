"""The algorithm-selection rules, fixed before any real benchmark. Plain Python.

Family: highest mean validation macro-F1 across aspects. Families less than
`family_tie` below the best are tied; ties go to worst-aspect macro-F1, then
neutral F1, then negative recall, then Spark scoring speed, then logistic
regression. One family is used overall, except that an aspect switches to
another family that beats it by at least `exception_margin` and wins in at least
`exception_min_folds` folds. Settings are tuned per aspect (choose_setting).

All inputs come from cross-validation on dev rows (and a speed timing). Nothing
here sees the test set or human labels.
"""
import itertools
import statistics

FAMILIES = ["logistic_regression", "naive_bayes", "linear_svc"]
PREFERRED = "logistic_regression"
EPS = 1e-12


def expand_grid(family, grid):
    """Every setting of one family, as dicts. "strength" is regParam, or smoothing for Naive Bayes."""
    if family == "logistic_regression":
        combos = itertools.product(grid["reg_param"], grid["elastic_net"], grid["weight_strength"])
        return [{"algorithm": family, "strength": r, "elastic_net": e, "weight_strength": w}
                for r, e, w in combos]
    key = "smoothing" if family == "naive_bayes" else "reg_param"
    return [{"algorithm": family, "strength": s, "elastic_net": None, "weight_strength": w}
            for s, w in itertools.product(grid[key], grid["weight_strength"])]


def not_worse(value, reference):
    return reference is None or (value is not None and value >= reference - EPS)


def mean_known(values):
    known = [v for v in values if v is not None]
    return statistics.mean(known) if known else None


def choose_setting(records, tie):
    """Pick one setting for one aspect and family.

    Start with the highest pooled validation macro-F1. Among settings within `tie`
    of it that are at least as regularized, keep those whose neutral and negative
    recall are both no worse than the top setting's. Take the most regularized;
    among equal strength, the best average of the two recalls, then the higher
    macro-F1, then the earlier setting.
    """
    top = max(records, key=lambda r: r["macro_f1"])  # max keeps the earlier one on exact ties
    eligible = [r for r in records
                if top["macro_f1"] - r["macro_f1"] <= tie + EPS
                and r["setting"]["strength"] >= top["setting"]["strength"]
                and not_worse(r["neutral_recall"], top["neutral_recall"])
                and not_worse(r["negative_recall"], top["negative_recall"])]

    def rank(record):
        recall = mean_known([record["neutral_recall"], record["negative_recall"]])
        return (record["setting"]["strength"], -1.0 if recall is None else recall, record["macro_f1"])

    chosen = max(eligible, key=rank)
    return chosen, top


def family_summary(best, aspects):
    """`best` maps aspect -> chosen record, for one family. `aspects` are those being compared."""
    worst = min(aspects, key=lambda a: best[a]["macro_f1"])
    return {"mean_macro_f1": statistics.mean(best[a]["macro_f1"] for a in aspects),
            "worst_aspect_macro_f1": best[worst]["macro_f1"], "worst_aspect": worst,
            # Averages skip aspects with no true examples of the class (same aspects for every family).
            "neutral_f1": mean_known([best[a]["neutral_f1"] for a in aspects]),
            "negative_recall": mean_known([best[a]["negative_recall"] for a in aspects])}


def choose_family(summaries, seconds, rules):
    """Return (family, steps). `seconds` maps family -> median scoring seconds on the same input."""
    steps = []
    remaining = [f for f in FAMILIES if f in summaries]

    def narrow(name, key, tie):
        nonlocal remaining
        values = {f: summaries[f][key] for f in remaining}
        if any(v is None for v in values.values()):
            steps.append({"step": name, "values": values, "kept": list(remaining), "note": "no examples"})
            return
        best = max(values.values())
        # "Differ by less than `tie`" counts as tied; a gap of exactly `tie` does not.
        remaining = [f for f in remaining if best - values[f] < tie - EPS or values[f] == best]
        steps.append({"step": name, "values": values, "kept": list(remaining)})

    narrow("mean_macro_f1", "mean_macro_f1", rules["family_tie"])
    for name in ["worst_aspect_macro_f1", "neutral_f1", "negative_recall"]:
        if len(remaining) > 1:
            narrow(name, name, rules["family_tie"])
    if len(remaining) > 1:
        values = {f: seconds[f] for f in remaining}
        fastest = min(values.values())
        remaining = [f for f in remaining if values[f] <= fastest * (1 + rules["speed_tie"]) + EPS]
        steps.append({"step": "scoring_seconds", "values": values, "kept": list(remaining)})
    if len(remaining) > 1:
        if PREFERRED in remaining:
            remaining = [PREFERRED]
            note = "still tied: logistic regression, for probabilities and interpretability"
        else:
            remaining = [max(remaining, key=lambda f: summaries[f]["mean_macro_f1"])]
            note = "still tied without logistic regression: higher mean macro-F1"
        steps.append({"step": "final_tie", "kept": list(remaining), "note": note})
    return remaining[0], steps


def apply_exceptions(overall, best_by_family, aspects, rules):
    """aspect -> (family, details). Switch only for a large gain that repeats across folds."""
    chosen = {}
    for aspect in aspects:
        base = best_by_family[overall][aspect]
        qualified, checks = [], []
        for family, best in best_by_family.items():
            if family == overall:
                continue
            other = best[aspect]
            margin = other["macro_f1"] - base["macro_f1"]
            wins = sum(o > b + EPS for o, b in zip(other["fold_macro_f1"], base["fold_macro_f1"]))
            passed = margin >= rules["exception_margin"] - EPS and wins >= rules["exception_min_folds"]
            checks.append({"family": family, "margin": margin, "folds_won": wins, "qualifies": passed})
            if passed:
                qualified.append(family)
        family = (max(qualified, key=lambda f: best_by_family[f][aspect]["macro_f1"])
                  if qualified else overall)
        chosen[aspect] = (family, checks)
    return chosen


def passes_baselines(model_f1, majority_f1, rating_f1):
    """The selected model must strictly beat both baselines on validation macro-F1."""
    return model_f1 > majority_f1 + EPS and model_f1 > rating_f1 + EPS
