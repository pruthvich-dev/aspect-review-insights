# Evaluation

Run from the repo root. No API calls. Keep all outputs under `data/` (ignored by Git).

| Question | Where |
| --- | --- |
| Does Spark agree with the LLM on held-out reviews? | Training: `table_test_by_aspect.csv` and `table_test_by_class.csv` |
| Do the LLM and Spark agree with people? | `evaluate.py` |
| What do they cost and how long do they take? | `cost_report.py` |
| Does the model hold up on the natural review mix, not just the star-balanced test set? | `natural_check.py` |
| Does the full-scale scored output look right (complete, sensible mention rates, rankings that track star ratings)? | `check_scored.py` |

## 1. Score the answer-key reviews with the saved model
```bash
python src/eval/score_reviews.py --product-type coffee_makers --run-dir data/models/coffee_makers/v1 --input data/label_pool/coffee_makers.csv --ids data/labeling/sheet_ids_do_not_edit.csv --id-set answer_key_120 --output data/scored/coffee_makers/answer_key_v1
```

Add `--probabilities` to also write all four class probabilities to `<output>/probabilities` (not part of the timing; empty for Linear SVC and for classes never seen in training).

## 2. Compare with human labels
Replace `<filled sheet.csv>` with your finished sheet.
```bash
python src/eval/evaluate.py --product-type coffee_makers --human "<filled sheet.csv>" --sheet-ids data/labeling/sheet_ids_do_not_edit.csv --sheet-set answer_key_120 --llm data/labeling/outputs/coffee_makers/full/labels.csv --spark data/scored/coffee_makers/answer_key_v1/scored --output data/eval/coffee_makers/v1
```
Writes `human_comparison.csv` (LLM vs human, Spark vs human, Spark vs LLM on the same reviews) and `human_summary.json`. The sheet uses `pos`, `neg`, `neu`, blank for not mentioned, and `done` = `Y`. All rows must be done. Aspects with fewer than 10 human mentions are flagged `too_few_to_judge` (a rule of thumb, not a statistical test).

The human-check reviews and any accuracy testing must come from `random` rows only (not keyword top-ups). `evaluate.py` does not check this.

Run the final check after all choices are fixed. Use `--note` to record whether any of these reviews influenced the prompt.

## 3. Cost and time
First time Spark on a large file (at least 10,000 reviews; smaller runs are mostly overhead):
```bash
python src/eval/score_reviews.py --product-type coffee_makers --run-dir data/models/coffee_makers/v1 --input <large reviews file or Parquet folder> --output data/scored/coffee_makers/timing_v1
```
Then:
```bash
python src/eval/cost_report.py --llm-logs data/labeling/outputs/coffee_makers/full/run_log.jsonl --training data/models/coffee_makers/v1/summary.json --scoring data/scored/coffee_makers/timing_v1/timing.json --output data/eval/coffee_makers/cost_v1.json
```
- For the speed file, use reviews that were not picked by keyword, such as `dev_sample`.
- `--llm-logs` takes several files: include every run that paid for training labels. Reviews reused from the cache (for example from the pilot) were paid for in the earlier run's log.
- Add `--hourly-rate <USD>` with a rate you can justify to get Spark computing costs, totals for repeated scoring and the break-even point. Without it, no price is assumed.
- Spark's total includes the LLM labels it learned from and training time, including the three-family benchmark (the speed test is left out).
- LLM time depends on simultaneous requests and rate limits, Spark time on hardware. Report both setups. A laptop time does not predict cluster time.

For full-scale scoring, Parquet input is read directly by Spark. CSV input goes through pandas and is only suited to small files.

## 4. Natural-mix check
The label pool is star-balanced, but real reviews are mostly 5-star. This check draws random reviews from the full cleaned data (excluding the label pool and `dev_sample`, seed 303), has the LLM label them, and compares Spark with the LLM next to the test-set score.
```bash
python src/eval/natural_check.py sample --product-type vacuums --reviews <clean>/reviews --output data/natural_check/vacuums_natural200.csv
python src/labeling/label_reviews.py --product-type vacuums --input data/natural_check/vacuums_natural200.csv --run-name natural200 --run --budget-usd <cap>
python src/eval/natural_check.py compare --product-type vacuums --labels data/labeling/outputs/vacuums/natural200/labels.csv --scored data/scored/vacuums/full_v1/scored --run-dir data/models/vacuums/v1 --output data/eval/vacuums/natural200_spark_vs_llm.csv
```
The middle step is paid (a few cents for 200 reviews). The LLM labels are the reference, so this measures agreement with the LLM, not with people. For vacuums, Spark matched the LLM at 0.48 macro F1 on 200 random reviews, against 0.49 on the test set.

## 5. Checks on the full-scale scored output
No labels exist for the full data, so `check_scored.py` looks for problems instead (read-only, no API calls): one row per review and aspect, the model's mention rates next to the LLM's on the label pool, the Spearman correlation between each product's % positive and its average star rating (products with at least 50 mentions of the aspect), and a few random reviews to read.
```bash
python src/eval/check_scored.py --product-type vacuums --reviews <clean>/reviews --output data/eval/vacuums/scored_checks.csv
```
Across the three product types, all 21 aspects correlate positively with star ratings (0.06 to 0.80); the rare aspects are the weakest.
