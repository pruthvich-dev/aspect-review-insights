# Evaluation

Run from the repo root. No API calls. Keep all outputs under `data/` (ignored by Git).

| Question | Where |
| --- | --- |
| Does Spark agree with the LLM on held-out reviews? | Training: `table_test_by_aspect.csv` and `table_test_by_class.csv` |
| Do the LLM and Spark agree with people? | `evaluate.py` |
| What do they cost and how long do they take? | `cost_report.py` |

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
