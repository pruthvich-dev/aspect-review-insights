"""Log already-trained Spark models to a local MLflow tracking store."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--products",
        nargs="+",
        default=["blenders", "vacuums", "coffee_makers"],
    )
    parser.add_argument(
        "--tracking-uri",
        default="sqlite:///data/mlflow/mlflow.db",
    )
    args = parser.parse_args()

    os.environ.pop("SPARK_HOME", None)
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

    import mlflow
    import spark_pipeline as sp

    mlflow.set_tracking_uri(args.tracking_uri)
    spark = sp.get_spark("/tmp/aspect-review-mlflow")

    try:
        for product in args.products:
            run_dir = ROOT / "data" / "models" / product / "v1"
            info = json.loads((run_dir / "model_info.json").read_text())

            if not (run_dir / "model").exists():
                raise FileNotFoundError(f"Missing saved model: {run_dir / 'model'}")

            experiment_name = f"aspect-sentiment-{product}"
            mlflow.set_experiment(experiment_name)

            model = sp.load_model(run_dir / "model")

            with mlflow.start_run(run_name="v1-posthoc") as run:
                mlflow.log_params(
                    {
                        "product_type": product,
                        "model_version": info["model_version"],
                        "overall_family": "linear_svc",
                        "aspects": ",".join(info["aspects"]),
                        "source": "existing_saved_model",
                    }
                )

                mlflow.set_tag(
                    "confidence",
                    "unavailable_for_linear_svc",
                )
                mlflow.set_tag(
                    "registration",
                    "logged_existing_model",
                )

                for filename in [
                    "model_info.json",
                    "selection.json",
                    "summary.json",
                ]:
                    metadata_file = run_dir / filename
                    if metadata_file.exists():
                        mlflow.log_artifact(
                            str(metadata_file),
                            artifact_path="metadata",
                        )

                mlflow.spark.log_model(
                    model,
                    artifact_path="model",
                    pip_requirements=[
                        "pyspark==3.5.10",
                        "numpy",
                        "pandas",
                        "pyarrow",
                    ],
                )

                print(f"{product}: MLflow run created")
                print(f"Run ID: {run.info.run_id}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()