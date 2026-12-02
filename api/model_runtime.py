import os
import sys
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "data" / "models"

_SPARK = None
_PIPELINE = None
_MODELS = {}
_MODEL_INFO = {}


def _get_runtime():
    global _SPARK, _PIPELINE

    if _SPARK is None:
        os.environ.pop("SPARK_HOME", None)
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

        models_path = str(ROOT_DIR / "src" / "models")
        if models_path not in sys.path:
            sys.path.insert(0, models_path)

        import spark_pipeline as pipeline

        _PIPELINE = pipeline
        _SPARK = pipeline.get_spark("/tmp/aspect-review-api-spark")

    return _SPARK, _PIPELINE


def _load_model(product_type):
    if product_type not in _MODELS:
        spark, pipeline = _get_runtime()
        run_dir = MODEL_DIR / product_type / "v1"

        info = pd.read_json(run_dir / "model_info.json", typ="series").to_dict()
        model = pipeline.load_model(run_dir / "model")

        _MODELS[product_type] = model
        _MODEL_INFO[product_type] = info

    return _MODELS[product_type], _MODEL_INFO[product_type]


def score_review(product_type, review_text):
    spark, pipeline = _get_runtime()
    model, info = _load_model(product_type)

    row = pd.DataFrame(
        [
            {
                "review_id": "api-review",
                "parent_asin": "api-product",
                "rating": 0.0,
                "title": "",
                "text": review_text,
                "helpful_vote": 0.0,
                "verified_purchase": False,
            }
        ]
    )

    reviews = pipeline.to_spark(spark, row).withColumn(
        "product_type", F.lit(product_type)
    )

    scored = pipeline.to_scored(
        model.transform(reviews),
        info["aspects"],
        info["model_version"],
    )

    predictions = [row.asDict() for row in scored.collect()]

    return {
        "product_type": product_type,
        "review_text": review_text,
        "model_version": info["model_version"],
        "predictions": predictions,
    }