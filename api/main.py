from pathlib import Path
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.model_runtime import score_review as score_real_review




DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "summary"
    / "product_aspect_summary.json"
)
with DATA_PATH.open() as file:
    PRODUCT_RESULTS = json.load(file)

app = FastAPI(title="Amazon Review Insights API", version="0.1.0")


class ReviewRequest(BaseModel):
    product_type: str = Field(..., examples=["blenders"])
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
            detail=f"No ranked results available for {product_type}/{aspect}",
        )

    return {
        "product_type": product_type,
        "aspect": aspect,
        "results": results,
    }

@app.post("/score-review")
def score_review(request: ReviewRequest):
    try:
        return score_real_review(
            product_type=request.product_type,
            review_text=request.review_text,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Model scoring failed: {exc}",
        ) from exc