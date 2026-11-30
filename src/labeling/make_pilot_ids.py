"""Pick the pilot reviews: the practice-sheet reviews plus some extra unseen ones.


Usage:
  python src/labeling/make_pilot_ids.py --input data/label_pool/coffee_makers.csv
"""
import argparse
from pathlib import Path

import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[2] / "data" / "labeling"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--extra", type=int, default=20)
    p.add_argument("--seed", type=int, default=303)
    args = p.parse_args()

    pool = pd.read_csv(args.input, dtype={"review_id": str})
    sheets = pd.read_csv(WORK_DIR / "sheet_ids_do_not_edit.csv", dtype=str)
    guide = pd.read_csv(WORK_DIR / "guide_ids.csv", dtype=str)

    practice = sheets.loc[sheets["set"] == "practice_30", "review_id"]
    unseen = pool[~pool.review_id.isin(sheets.review_id) & ~pool.review_id.isin(guide.review_id)]
    extra = unseen.sample(args.extra, random_state=args.seed).review_id

    out = pd.DataFrame({"review_id": list(practice) + list(extra),
                        "group": ["practice"] * len(practice) + ["extra"] * len(extra)})
    assert out.review_id.is_unique
    out.to_csv(WORK_DIR / "pilot_ids.csv", index=False)
    print(out.group.value_counts().to_dict())


if __name__ == "__main__":
    main()
