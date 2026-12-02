"""MLflow logging and model registration. MLflow is imported only when tracking is on."""
import os
from importlib import metadata
from pathlib import Path

CANDIDATE_METRICS = ["macro_f1", "macro_precision", "macro_recall", "neutral_f1", "neutral_recall",
                     "negative_recall", "mention_precision", "mention_recall", "fit_seconds_all_folds"]


class NoTracking:
    def log_candidate(self, *args, **kwargs):
        pass

    def log_final(self, *args, **kwargs):
        return None


def model_requirements():
    """The packages needed to load the saved model.

    They are listed here on purpose: otherwise MLflow works them out by loading the
    model again in a second process, which starts Spark a second time and uses a
    lot of memory.
    """
    return [f"{name}=={metadata.version(name)}" for name in ["pyspark", "numpy"]]


class MlflowTracking:
    def __init__(self, settings, root, product_type, run_name):
        # MLflow sends usage statistics unless this is set. A value you set yourself is kept.
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        try:
            import mlflow
            import mlflow.spark
        except ImportError:
            raise SystemExit("MLflow is not installed. Install it, or run with --no-mlflow.")
        self.mlflow = mlflow
        self.product_type, self.run_name = product_type, run_name
        uri = settings["tracking_uri"]
        local = uri.startswith("sqlite:///") and not uri.startswith("sqlite:////")
        if local:
            # A relative database path is resolved from the repo root, inside the ignored data/ folder.
            db = root / uri[len("sqlite:///"):]
            db.parent.mkdir(parents=True, exist_ok=True)
            uri = f"sqlite:///{db}"
        mlflow.set_tracking_uri(uri)
        name = f"{settings['experiment']}-{product_type}"
        if local and mlflow.get_experiment_by_name(name) is None:
            artifacts = Path(db).parent / "artifacts"
            mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
        mlflow.set_experiment(name)
        self.register = settings.get("register", True)

    def log_candidate(self, aspect, params, row):
        with self.mlflow.start_run(run_name=f"{self.run_name}-cv-{aspect}-{params['algorithm']}"):
            self.mlflow.log_params({**params, "aspect": aspect, "product_type": self.product_type,
                                    "run_name": self.run_name, "split": "cross_validation"})
            self.mlflow.log_metrics({k: float(row[k]) for k in CANDIDATE_METRICS if row[k] is not None})

    def log_final(self, details, model):
        """Log the final model. It is registered only if it needs no confidence decision.

        The combined model holds every aspect, so each aspect's pass/fail status is
        stored as a tag: an aspect that did not pass is never marked approved.
        """
        chosen = details["selection"]
        paused = bool(chosen["linear_svc_aspects_without_probabilities"])
        with self.mlflow.start_run(run_name=f"{self.run_name}-final"):
            self.mlflow.log_params({"product_type": self.product_type, "run_name": self.run_name,
                                    "overall_family": chosen["overall_family"], **chosen["features"]})
            self.mlflow.set_tags({f"status_{a}": info["status"] for a, info in details["per_aspect"].items()})
            self.mlflow.set_tag("registration", "paused_for_confidence" if paused else "allowed")
            for aspect, info in details["per_aspect"].items():
                self.mlflow.log_params({f"{aspect}_family": info["family"],
                                        f"{aspect}_setting": str(info["setting"])})
                self.mlflow.log_metrics({f"{aspect}_cv_macro_f1": info["cv_macro_f1"],
                                         f"{aspect}_test_macro_f1": info["test"]["macro_f1"]})
            # A model in which no aspect passed is logged but not registered.
            register = self.register and not paused and bool(chosen["passed_aspects"])
            name = f"{self.product_type}_aspects" if register else None
            info = self.mlflow.spark.log_model(model, "model", registered_model_name=name,
                                               pip_requirements=model_requirements())
        if register:
            client = self.mlflow.MlflowClient()
            version = max(int(v.version) for v in client.search_model_versions(f"name='{name}'"))
            for aspect, details_ in details["per_aspect"].items():
                client.set_model_version_tag(name, str(version), f"status_{aspect}", details_["status"])
        return info.model_uri
