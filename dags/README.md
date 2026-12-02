# Airflow DAG

`review_insights_pipeline.py` defines the DAG `aspect_review_insights`, which runs the whole pipeline with the project's own scripts:

```
clean_data -> make_samples -> flatten_label_pool -> keyword_topup
  -> for each product type: llm_label -> check_data -> train -> score_all_reviews
  -> build_summary
```

- **Trigger manually** (no schedule). Set the params when triggering: `repo_dir`, `python` (the 3.11 env with `requirements.txt`), `spark_submit`, `raw_reviews`, `raw_meta`, `clean_dir`, `samples_dir`, `run_name`, `paid_labeling`, `label_budget_usd`.
- **Paid labeling is off by default.** With `paid_labeling` false, `llm_label` runs the free preview and is then marked skipped.
- **Finished steps are skipped.** A step whose output already exists exits with code 99 and is marked skipped, so a rerun does not redo hours of work. Delete an output to rerun that step.
- **Manual step:** training needs the held-out answer-key ids in `data/labeling/sheet_ids_do_not_edit.csv` (see `src/models/README.md`). `check_data` fails with a clear message if the file is missing. `train.py` reads one ids file, so each product type is trained on the machine that holds its own ids file.
- Training uses `--no-mlflow`; model registration in MLflow is handled separately.

## Setup
Point Airflow at this folder (set `AIRFLOW__CORE__DAGS_FOLDER` to `<repo>/dags`, or symlink the file into your `dags/` folder; do not copy it, because it reads `config.json` from the repo). The worker needs Java 17, Spark 3.5 and the project's Python environment.
