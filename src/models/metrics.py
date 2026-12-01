"""Scores for one aspect. Plain Python, shared with the evaluation script."""

NOT_MENTIONED = "not_mentioned"
CLASSES = ["positive", "negative", "neutral", NOT_MENTIONED]


def ratio(top, bottom):
    return top / bottom if bottom else 0.0


def f1(precision, recall):
    return ratio(2 * precision * recall, precision + recall)


def score(truth, predicted):
    """macro_f1 averages the four classes that have at least one TRUE example.

    The set depends only on the truth, so every model scored on the same rows is
    averaged over the same classes. A class with no true example is left out of
    the average (its wrong predictions still lower the other classes' recall).
    """
    if len(truth) != len(predicted) or not truth:
        raise ValueError("truth and predicted must be non-empty and the same length.")
    if set(truth) - set(CLASSES) or set(predicted) - set(CLASSES):
        raise ValueError("Unknown class name.")
    pairs = list(zip(truth, predicted))
    per_class = {}
    for c in CLASSES:
        hit = sum(t == c and p == c for t, p in pairs)
        precision = ratio(hit, sum(p == c for _, p in pairs))
        recall = ratio(hit, sum(t == c for t, _ in pairs))
        support = sum(t == c for t, _ in pairs)
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1(precision, recall),
                        "support": support, "predicted": sum(p == c for _, p in pairs),
                        "in_average": support > 0}
    averaged = [c for c in CLASSES if per_class[c]["in_average"]]

    # Finding mentions, ignoring which sentiment was chosen.
    true_mentions = sum(t != NOT_MENTIONED for t, _ in pairs)
    predicted_mentions = sum(p != NOT_MENTIONED for _, p in pairs)
    both = [(t, p) for t, p in pairs if t != NOT_MENTIONED and p != NOT_MENTIONED]

    return {
        "n": len(pairs),
        "macro_f1": sum(per_class[c]["f1"] for c in averaged) / len(averaged),
        "macro_precision": sum(per_class[c]["precision"] for c in averaged) / len(averaged),
        "macro_recall": sum(per_class[c]["recall"] for c in averaged) / len(averaged),
        "classes_averaged": len(averaged),
        # None when there is no true example, so it is never mistaken for a score of zero.
        "neutral_f1": per_class["neutral"]["f1"] if per_class["neutral"]["support"] else None,
        "neutral_recall": per_class["neutral"]["recall"] if per_class["neutral"]["support"] else None,
        "negative_recall": per_class["negative"]["recall"] if per_class["negative"]["support"] else None,
        "true_mentions": true_mentions,
        "mention_precision": ratio(len(both), predicted_mentions),
        "mention_recall": ratio(len(both), true_mentions),
        # Of the real mentions: how many got the right sentiment (a missed mention counts as wrong).
        "sentiment_accuracy_all_mentions": ratio(sum(t == p for t, p in both), true_mentions),
        "sentiment_accuracy_found_mentions": ratio(sum(t == p for t, p in both), len(both)),
        "per_class": per_class,
    }


def most_common(labels):
    labels = list(labels)
    return max(sorted(set(labels)), key=labels.count)


def majority_baseline(train_labels):
    """Always predict the most common training label."""
    label = most_common(train_labels)
    return lambda rows: [label] * len(rows)


def rating_baseline(train_ratings, train_labels):
    """Predict the most common training label for each star rating."""
    by_star = {}
    for star, label in zip(train_ratings, train_labels):
        by_star.setdefault(star, []).append(label)
    table = {star: most_common(labels) for star, labels in by_star.items()}
    default = most_common(train_labels)
    return lambda ratings: [table.get(r, default) for r in ratings]
