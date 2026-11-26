from pathlib import Path
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


DATA_PATH = Path(__file__).parents[1] / "data" / "mock_products.json"
with DATA_PATH.open() as file:
    PRODUCT_RESULTS = json.load(file)

app = FastAPI(title="Amazon Review Insights API", version="0.1.0")


class ReviewRequest(BaseModel):
    product_type: str = Field(..., examples=["blender"])
    review_text: str = Field(..., min_length=3)


@app.get("/")
def health_check():
    return {"status": "ok", "service": "amazon-review-insights-api"}


@app.get("/products")
def get_products(product_type: str, aspect: str):
    results = [
        row
        for row in PRODUCT_RESULTS
        if row["product_type"] == product_type and row["aspect"] == aspect
    ]

    if not results:
        raise HTTPException(
            status_code=404,
            detail=f"No mock results available for {product_type}/{aspect}",
        )

    return {
        "product_type": product_type,
        "aspect": aspect,
        "results": results,
    }


@app.post("/score-review")
def score_review(request: ReviewRequest):
    text = request.review_text.lower()

    if request.product_type == "blender" and any(
        word in text for word in ["loud", "noise", "noisy"]
    ):
        result = {"aspect": "noise", "sentiment": "negative", "confidence": 0.91}
    elif request.product_type == "vacuum" and any(
        word in text for word in ["suction", "powerful", "strong"]
    ):
        result = {"aspect": "suction", "sentiment": "positive", "confidence": 0.88}
    elif request.product_type == "coffee_maker" and any(
        word in text for word in ["clean", "cleaning", "wash"]
    ):
        result = {
            "aspect": "ease_of_cleaning",
            "sentiment": "positive",
            "confidence": 0.86,
        }
    else:
        result = {"aspect": "unknown", "sentiment": "not_mentioned", "confidence": 0.50}

    return {
        "product_type": request.product_type,
        "review_text": request.review_text,
        **result,
        "model_version": "mock-model-v1",
    }
