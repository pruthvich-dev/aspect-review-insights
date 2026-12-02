"""Airflow DAG: the end-to-end aspect review pipeline.

clean -> samples -> top-up -> (per product type: label -> check data -> train -> score) -> summary

Each step calls the project's own scripts with BashOperator, so the DAG holds no
pipeline logic of its own. Paths are DAG params, set when triggering a run.

Safe by default:
- Labeling runs as a free preview unless paid_labeling is true (then --run --budget-usd).
- Steps whose output already exists are skipped (exit code 99), so rerunning the DAG
  does not redo hours of work. Delete an output to force that step to run again.
- Training needs the held-out answer-key ids (data/labeling/sheet_ids_do_not_edit.csv),
  a manual step; the check task fails with a clear message if the file is missing.

Trigger manually (no schedule). Works on Airflow 2.6+ and 3.x.
"""
import json
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.utils.task_group import TaskGroup

try:  # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
except ImportError:  # Airflow 2
    from airflow.operators.bash import BashOperator

REPO = Path(__file__).resolve().parents[1]
CONFIG = json.loads((REPO / "config.json").read_text())
PRODUCT_TYPES = list(CONFIG["product_types"])
SKIP = 99  # exit code that marks a task as skipped

P = "params"
CD = f"cd '{{{{ {P}.repo_dir }}}}' && "
PY = f"'{{{{ {P}.python }}}}'"
SPARK = f"'{{{{ {P}.spark_submit }}}}' --driver-memory 4g"
CLEAN = f"'{{{{ {P}.clean_dir }}}}'"
SAMPLES = f"'{{{{ {P}.samples_dir }}}}'"


def skip_if_exists(path):
    """Shell prefix: skip the task when its output is already there."""
    return f"if [ -e {path} ]; then echo 'Output exists, skipping: {path}'; exit {SKIP}; fi; "


with DAG(
    dag_id="aspect_review_insights",
    description="Clean, sample, label, train, score and summarize Amazon reviews by aspect",
    start_date=datetime(2026, 11, 1),
    schedule=None,
    catchup=False,
    tags=["data226", "spark", "llm-labeling"],
    # A skipped step (output already there) must not block the steps after it.
    default_args={"trigger_rule": "none_failed"},
    params={
        "repo_dir": Param(str(REPO), type="string"),
        "python": Param("python", type="string", description="Python with the project requirements (3.11)"),
        "spark_submit": Param("spark-submit", type="string"),
        "raw_reviews": Param(CONFIG["paths"]["raw_reviews"], type="string"),
        "raw_meta": Param(CONFIG["paths"]["raw_meta"], type="string"),
        "clean_dir": Param(CONFIG["paths"]["clean_dir"], type="string"),
        "samples_dir": Param("data/samples", type="string"),
        "run_name": Param("v1", type="string", description="training run name"),
        "paid_labeling": Param(False, type="boolean", description="make paid LLM calls"),
        "label_budget_usd": Param(3.0, type="number", description="cap on total recorded LLM spend"),
    },
) as dag:

    clean = BashOperator(
        task_id="clean_data",
        bash_command=CD + skip_if_exists(f"{CLEAN}/reviews")
        + f"{SPARK} src/data/clean_job.py --reviews '{{{{ {P}.raw_reviews }}}}' "
          f"--meta '{{{{ {P}.raw_meta }}}}' --out {CLEAN}",
        skip_on_exit_code=SKIP,
    )

    samples = BashOperator(
        task_id="make_samples",
        bash_command=CD + skip_if_exists(f"{SAMPLES}/dev_sample")
        + f"{SPARK} src/data/make_samples.py --clean {CLEAN} --out {SAMPLES}",
        skip_on_exit_code=SKIP,
    )

    # Spark writes each label pool as a folder of part files; the top-up reads one CSV per type.
    flatten = BashOperator(
        task_id="flatten_label_pool",
        bash_command=CD + f"mkdir -p {SAMPLES}/label_pool_flat && for t in {' '.join(PRODUCT_TYPES)}; do "
        f"cp {SAMPLES}/label_pool/$t/part-*.csv {SAMPLES}/label_pool_flat/$t.csv; done",
    )

    topup = BashOperator(
        task_id="keyword_topup",
        bash_command=CD + skip_if_exists("data/label_pool")
        + f"{SPARK} src/data/make_topup.py --clean {CLEAN} --label-pool {SAMPLES}/label_pool_flat "
          f"--dev-sample {SAMPLES}/dev_sample --out data/label_pool",
        skip_on_exit_code=SKIP,
    )

    clean >> samples >> flatten >> topup

    summary = BashOperator(
        task_id="build_summary",
        bash_command=CD + f"{PY} src/data/build_summary.py --reviews {CLEAN}/reviews --products {CLEAN}/products",
    )

    for t in PRODUCT_TYPES:
        with TaskGroup(group_id=t) as group:
            labels = f"data/labeling/outputs/{t}/full/labels.csv"
            label = BashOperator(
                task_id="llm_label",
                bash_command=CD + skip_if_exists(labels)
                + f"{PY} src/labeling/label_reviews.py --product-type {t} --input data/label_pool/{t}.csv "
                  f"--run-name full {{% if {P}.paid_labeling %}}--run --budget-usd {{{{ {P}.label_budget_usd }}}}"
                  f"{{% else %}}&& echo 'Preview only: set paid_labeling to label' && exit {SKIP}{{% endif %}}",
                skip_on_exit_code=SKIP,
            )
            check = BashOperator(
                task_id="check_data",
                bash_command=CD + "test -f data/labeling/sheet_ids_do_not_edit.csv || "
                "{ echo 'Missing held-out ids (manual step): data/labeling/sheet_ids_do_not_edit.csv'; exit 1; } && "
                f"{PY} src/models/train.py --product-type {t} --run-name '{{{{ {P}.run_name }}}}' --check-data",
            )
            model = f"data/models/{t}/{{{{ {P}.run_name }}}}/model_info.json"
            train = BashOperator(
                task_id="train",
                bash_command=CD + skip_if_exists(model)
                + f"{PY} src/models/train.py --product-type {t} --run-name '{{{{ {P}.run_name }}}}' "
                  f"--speed-input {SAMPLES}/dev_sample/product_type={t} --no-mlflow",
                skip_on_exit_code=SKIP,
            )
            scored = f"data/scored/{t}/full_v1"
            score = BashOperator(
                task_id="score_all_reviews",
                bash_command=CD + skip_if_exists(f"{scored}/timing.json")
                + f"{PY} src/eval/score_reviews.py --product-type {t} "
                  f"--run-dir data/models/{t}/'{{{{ {P}.run_name }}}}' "
                  f"--input {CLEAN}/reviews/product_type={t} --output {scored}",
                skip_on_exit_code=SKIP,
            )
            label >> check >> train >> score
        topup >> group >> summary
