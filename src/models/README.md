# Training

One multi-label Spark MLlib model: shared TF-IDF features, then one four-class classifier per aspect (positive, negative, neutral, not_mentioned). Trained on the LLM labels. No API calls are made. Run commands from the repo root.

**Status: tested on made-up data only.** See "Status" at the end.

## Shared template: read this before running
Everyone uses this same template for their own product type. Each product is trained and selected **separately**, on its own data and aspects: each gets its own main algorithm (plus any aspect exceptions), which may differ between products. The code does not choose one algorithm across all products. It also does not check that shared settings are unchanged, so follow this table.

| Keep the same for every real run | Yours to set |
| --- | --- |
| The same code version (note your Git commit with your results) | `--product-type`: `coffee_makers`, `vacuums` or `blenders` (exactly these names) |
| `config.json` under `training`: `split`, `features`, `grids`, `selection`, `holdout_mode` | Your aspect list under `labeling.aspects` |
| The three algorithms, 6 settings each per aspect | Your reviews, LLM labels and held-out review ids (file paths, and `holdout_set` if your file's `set` values differ) |
| Splitting method (strict holdout, about 15% test, 3 product-based folds, seed 303). Your reviews and counts will differ | `--run-name` and `--speed-input` |
| Metrics, selection rules and output columns | `--no-mlflow` if you have not installed the MLflow packages |

- **Use the label pool that has the `sample_source` column** (the version with keyword top-ups), and label all its rows, random and top-up. See "Keyword top-up reviews" below.
- Labeling is a separate step: it also needs your own prompt file and prompt version (see `src/labeling/README.md`).
- **Settle any rule change as a team before anyone runs a real benchmark.** Never change rules or settings after seeing test or human results.
- A trial run (to check that the code works) may use fewer settings, the same number for all three algorithms. Mark it as a trial with its own run name, restore the full grid afterwards, do not commit the temporary change, and do not report or tune from its results.
- Speed depends on the computer and the speed file, and can decide a tie. To compare speed across products, use the same computer and Spark settings and similarly sized files, and report differences in review length. Use matching Java, Spark and Python package versions where possible.
- `confidence` is empty for aspects that use Linear SVC.

## What teammates set
- `--product-type` (or `training.product_type` in `config.json`)
- The aspect list under `labeling.aspects` in `config.json`

| Input | Default | Columns |
| --- | --- | --- |
| Reviews: the full label pool | `data/label_pool/<product_type>.csv` | `review_id, parent_asin, rating, title, text, helpful_vote, verified_purchase` |
| LLM labels | `data/labeling/outputs/<product_type>/full/labels.csv` | `review_id, aspect, sentiment, label_source, prompt_version` |
| Held-out ids (answer key) | `data/labeling/sheet_ids_do_not_edit.csv` | `review_id`; if there is a `set` column, only rows matching `holdout_set` are used |
| Speed input (`--speed-input`) | none | Review columns as above; labels are not needed. Use the same large file for every comparison (at least 10,000 reviews) |

Each person needs their own held-out id file. Training reads only the ids, never the human labels.

## Run
Needs Java 17 and PySpark 3.5 (see `requirements.txt`). `SPARK_DRIVER_MEMORY` (default `4g`) and `SPARK_MASTER_URL` can be set in the environment.

Check data and splits (no Spark):
```bash
python src/models/train.py --product-type coffee_makers --run-name v1 --check-data
```
Benchmark, select and train. Replace `<reviews>` with the speed input:
```bash
python src/models/train.py --product-type coffee_makers --run-name v1 --speed-input <reviews>
```
MLflow is on by default and needs the packages under "MLflow" in `requirements.txt`; `--no-mlflow` trains without it. The default store is on your own machine (`data/mlflow/`), so teammates cannot see it unless `training.mlflow.tracking_uri` points to a shared server. The full grid with 7 aspects is 378 cross-validation fits, plus final fits. It can take a long time, especially Linear SVC.

## Data and features
- The held-out reviews are removed first. `holdout_mode: products` (default) also removes every review of those products; `reviews` removes only the listed ones. Repeats of a held-out text are removed in both modes.
- About 15% of the random rows form a locked test set. The rest ("dev") is cut into 3 folds. A product stays in one part, and so does a repeated text.
- TF-IDF of words and two-word phrases from title and text ("not" and "no" are kept, "didn't" becomes "did not"). Learned from training rows only, inside each fold.
- `features.metadata: true` adds length, helpful votes, verified purchase and star rating. `features.ngram_max: 1` uses single words only. These are for later comparisons; the main model is text only.

## Keyword top-up reviews (`sample_source`)
`sample_source` is `random` or `topup_<aspect>`. Top-ups were picked because they match an aspect's keywords, so scoring on them would not reflect the other reviews.

| Use | Random rows | Top-up rows |
| --- | --- | --- |
| Training (features, models, class weights, baselines) | Yes | Yes |
| Cross-validation scoring, which selects the model | Yes | No |
| Test | Yes | No |
| Mention rates and class-count warnings | Yes | No |

- Test and fold sizes are set by the random rows, so adding top-ups does not move random rows between parts (unless a repeated text links two products).
- Top-ups of test products are dropped. A top-up of any other product stays in that product's fold, so it never trains the model validated on that product. Products that only have top-ups are spread over the folds.
- The strict holdout applies to top-ups too.
- A file without the column is treated as all random, with a warning. Do not use a topped-up file that has lost the column.
- `summary.json` reports random and top-up counts separately, and `mention_rates_random_rows` (from the LLM labels, over all labeled random rows). The label pool takes the same number of random reviews for each star rating, so these are rates in a star-balanced sample, **not** natural rates across all reviews.
- Training class counts include top-ups, so they differ from the validation counts.

## Selection rules (fixed before the benchmark; code in `selection.py`)
Logistic Regression (multinomial), Naive Bayes and Linear SVC (OneVsRest) use the same features, folds and **6 settings per aspect each**, including 3 class-weight strengths (0 = none, 0.5, 1 = balanced). Equal settings does not mean equal computing time. 1 point = 0.01 macro-F1.

| Algorithm | Values tried, each with all 3 class-weight strengths |
| --- | --- |
| Logistic Regression | `regParam` 0.01 and 0.1; elastic net 0 (L2 only) |
| Naive Bayes | smoothing 0.5 and 1 |
| Linear SVC | `regParam` 0.01 and 0.1 |

The grid was reduced from 12 settings each to save training time. **Report this as a limitation:** a dropped value might have scored better, and with two strength values, every chosen setting is at one end of its range.

Scores are computed on the pooled out-of-fold predictions. Macro-F1 averages the four classes that have at least one true example, so every model is averaged over the same classes; absent classes are shown in the tables.

1. **Setting, per aspect and family:** start from the top macro-F1. Among settings within 0.005 that are at least as regularized (larger `regParam` or smoothing) and whose neutral and negative recall are both no worse, take the most regularized; then the better average recall; then the higher macro-F1.
2. **Family:** highest mean macro-F1 across aspects (aspects with only one class in dev are left out). Families less than 0.01 below the best are tied. Tie-breakers, each with the same 0.01 margin: worst-aspect macro-F1, average neutral F1, average negative recall. Then scoring time (within 10% is tied), then Logistic Regression. If Logistic Regression is no longer in the tie, the higher mean wins.
3. **Exception:** an aspect switches to another family only if it is at least 0.03 better and strictly higher in at least 2 of 3 folds. If several qualify, the highest.
4. **Baselines:** an aspect passes only if its validation macro-F1 is strictly above both the majority-class and the rating-only baseline. Otherwise it is marked `did_not_pass`.
5. **Linear SVC** has no probabilities. If it is selected for any aspect, registration pauses until the team decides how to fill `confidence`.

`selection.json` (choices and reasons) is written before the test rows are scored. All families are then reported on test. **Do not change rules or settings after seeing test or human results.** Cross-validation scores of chosen settings look somewhat optimistic, because they were used to choose.

## Outputs
In `data/models/<product_type>/<run_name>/`:

| File | Contents |
| --- | --- |
| `model/`, `model_info.json` | The selected combined model, with each aspect's family, classes and status |
| `selection.json` | Rules, family summaries and tie steps, exception checks, speed runs, pass/fail |
| `results_cv.csv` | Every setting's cross-validation scores, with each fold |
| `cv_chosen_settings.csv` | The chosen setting per family and aspect |
| `table_cv_by_aspect.csv`, `table_cv_by_class.csv` | 3 families and 2 baselines: per aspect, and precision, recall, F1 and support per class |
| `table_test_by_aspect.csv`, `table_test_by_class.csv` | The same on test, plus the selected model |
| `test_predictions.csv` | LLM label and every model's prediction |
| `summary.json`, `split_assignments.csv` | Data counts, timings, warnings; sample source, split and fold per review |

With MLflow on, every setting's cross-validation scores are logged, and the final model is logged with a pass/fail tag per aspect. It is registered as `<product_type>_aspects` unless registration is paused or no aspect passed. A registered combined model can still contain a failed aspect: **check the status tags** (also in `model_info.json`) before using an aspect.

## Reading the scores
- Test labels come from the LLM: these scores measure agreement with the LLM, not with people. See `src/eval/`.
- Rare classes (often neutral) can rest on very few examples. Check support.
- Speed is measured on one machine, with the input cached, after one warm-up, as the median of 3 runs in rotating order. It does not include reading input or writing output, and does not predict a cluster.

## Scoring
Use `src/eval/score_reviews.py`. **In your own code, load the saved folder with `spark_pipeline.load_model`, not `PipelineModel.load`.** If you load through MLflow, pass the result through `spark_pipeline.restore_columns(mlflow.spark.load_model(uri))`. PySpark forgets a Linear SVC column name when loading; without this, a Linear SVC model cannot score. `confidence` is the probability of the predicted class (reliability not checked); empty for Linear SVC. PySpark's OneVsRest scores through Python functions, so a model containing Linear SVC needs Python workers.

## Status
Tested on 2026-11-30 on one laptop with PySpark 3.5.8, Python 3.13 and Java 17, using made-up data, 3 aspects and a smaller grid.
- Passed: selection rules, scoring math, strict holdout and folds, test rows kept out of selection, saved-model scoring (including Linear SVC), scored output, evaluation and cost calculations. The Spark checks passed across two runs: the first stopped on a mistake in one test, and the unfinished checks were then run on its saved model, with no change to the code in `src/`.
- Keyword top-up handling was added afterwards. Passed: split-rule checks without Spark, then the real training command on made-up data with top-ups (2 aspects, one setting per algorithm, a 2-core Spark session). The earlier, larger Spark checks were not rerun after this change.
- Memory and disk: on an 8 GB Mac with little free disk, Spark runs using all cores twice came close to filling the disk (likely swap). Check free space before a large run.
- **MLflow (local store only):** tested with `mlflow-skinny` 3.18.0 on made-up data (2 aspects, one setting per algorithm, 2 cores), with the selected algorithm forced to cover both paths. Passed: cross-validation runs and final run recorded; registration with pass status tags; the registered model reloads with the same predictions; with Linear SVC the final model is logged and registration pauses; a Linear SVC model loaded through MLflow works after `restore_columns`. Not tested: a shared tracking server, a `did_not_pass` tag with real MLflow, the full grid, or real data. An earlier attempt stopped for low disk space; the passing run came after listing the model's packages in the code and freeing disk space.
- The code turns MLflow's usage reporting off unless `MLFLOW_DISABLE_TELEMETRY` is already set.
- Not yet run: real labels, the full 6-setting grid, all 7 aspects with the current selection code, or a cluster.
- The automated tests are not in the repo yet.
