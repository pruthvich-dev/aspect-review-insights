# Labeling

`label_reviews.py` labels reviews with aspect-level sentiment using Claude. Run commands from the repo root.

## Setup
```bash
python3 -m venv .venv
```
```bash
.venv/bin/python -m pip install -r requirements.txt
```
Copy `.env.example` to `.env` and add your own API key. `.env` is ignored by Git.

Keep review data under `data/`, which is ignored by Git. The repo does not ignore every CSV file.

## Run
Preview (free, no API call, no key needed):
```bash
.venv/bin/python src/labeling/label_reviews.py --product-type coffee_makers --input data/label_pool/coffee_makers.csv --run-name full
```
To make paid calls, add `--run --budget-usd <limit>`. The limit applies to the total in `data/labeling/spend_log.jsonl` on your machine. It is a safeguard based on estimates and the prices in the script, not a billing guarantee.

Each reply is cached, so a rerun only calls reviews that have no usable answer for the same model and prompt. A reply that failed the checks is retried (and billed again) on the next run. Do not run two copies at once.

## Outputs
In `data/labeling/outputs/<product_type>/<run_name>/`: `labels.csv` (one row per review and aspect), `quotes.csv` (supporting quotes, with `quote_found` showing whether the quote is really in the review) and `run_log.jsonl`. Check `reviews still unlabeled` and `quotes not found` after every run.

## Using it for another product type
1. Add the aspect list and a prompt version for your type in `config.json` under `labeling`.
2. Write `prompts/<prompt_version>.md` with a definition and made-up examples for each aspect (see `coffee_makers_v1.md`).
3. Preview, then test on a few reviews before a full run.

`prompts/common_v1.md` holds the rules shared by all product types. Rule 9 lists things that are not aspects unless one of your type's aspects covers them (for example, size comments belong to a capacity or size aspect).

`labels.csv` records only your product's prompt version, not changes to the common rules. After the common rules change, bump your version before relabeling: copy your prompt file to the new name (for example `blenders_v2.md`) and update `prompt_versions` in `config.json`. Keep final training labels from one agreed prompt. A changed prompt does not reuse cached answers, so relabeling costs again.

`make_pilot_ids.py` expects the hand-labeling sheet id files in `data/labeling/`.
