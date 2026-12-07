# Aspect Review Insights

Aspect-level product review insights at scale using Amazon reviews, Claude labeling, Apache Spark, Spark MLlib, Airflow, MLflow, FastAPI, Docker, and Streamlit.

## Project Overview

This project analyzes large-scale Amazon reviews for:

- Blenders
- Vacuums
- Coffee makers

The system identifies product aspects and sentiment, scores large review datasets, ranks products, and displays supporting review excerpts.

The end-to-end pipeline is:

1. Collect and clean review data.
2. Create product-specific aspect labels.
3. Label reviews using Claude.
4. Train Spark MLlib sentiment models.
5. Evaluate and select the best model.
6. Score large review datasets.
7. Aggregate sentiment by product and aspect.
8. Rank products.
9. Serve results through FastAPI and Streamlit.

## Results at a Glance

| | |
| --- | --- |
| Raw data | 67.4M Home and Kitchen reviews (Amazon Reviews 2023) |
| Reviews scored | 2.36M clean reviews across 3 product types |
| Aspect ratings produced | 16.5M (7 aspects per product type) |
| Reviews labeled by the LLM | about 10,500 |
| Scoring time | about 7 minutes on one 8-core laptop (Spark local mode) |
| LLM cost | about $2 of labeling, vs about $385 and 10 days to label every review with the LLM |

Test macro F1 (average across 7 aspects, on products held out from training):

| Product type | Linear SVC (selected) | Majority baseline |
| --- | --- | --- |
| Vacuums | 0.49 | 0.21 |
| Coffee makers | 0.46 | 0.21 |
| Blenders | 0.48 | 0.21 |

Product rankings correlate positively with average star ratings for all 21 aspects (Spearman 0.06 to 0.80).

## Project Components

- `src/data/` - data cleaning and preparation
- `src/labeling/` - Claude-based aspect and sentiment labeling
- `src/models/` - Spark ML training and model selection
- `src/eval/` - evaluation, cost, speed, and scoring checks
- `dags/` - Airflow pipeline
- `api/` - FastAPI service
- `app/` - Streamlit frontend

## Dataset

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UC San Diego), Home and Kitchen category:

- `Home_and_Kitchen.jsonl.gz`: 67.4M reviews (8.3 GB compressed)
- `meta_Home_and_Kitchen.jsonl.gz`: 3.7M products (3.0 GB compressed)

| Product type | Raw reviews | After cleaning |
| --- | --- | --- |
| Vacuums | 1,130,233 | 1,118,589 |
| Coffee makers | 890,318 | 880,985 |
| Blenders | 367,586 | 363,611 |

Raw and processed data are not stored in Git. See [`docs/DATA.md`](docs/DATA.md) for how to download the raw files and [`src/data/README.md`](src/data/README.md) for the cleaning job and samples.

## Setup

- Python 3.11 (PySpark 3.5 does not work on Python 3.14)
- Java 17 (required by Spark)

```bash
python3.11 -m venv .venv311
.venv311/bin/pip install -r requirements.txt
cp .env.example .env   # add ANTHROPIC_API_KEY only if you run LLM labeling
```

The Docker demo below needs only Docker Desktop and the saved model artifacts.

## Demo Artifacts

The large model and summary artifacts are not stored in Git. Download them from the shared project storage and place them in these locations:

```text
data/models/blenders/v1/
data/models/vacuums/v1/
data/models/coffee_makers/v1/
data/summary/product_aspect_summary.json
```

The demo does not require an Anthropic API key because it uses the saved local Spark models.

## Run the Docker Demo

Make sure Docker Desktop is running.

From the repository root, run:

```bash
docker compose up --build
```

Open the Streamlit application:

```text
http://localhost:8501
```

The FastAPI service is available at:

```text
http://localhost:8000
```

To stop the containers:

```bash
docker compose down
```

The Streamlit demo supports:

- Product ranking by product type and aspect
- Aspect-level sentiment scoring for a new review
- Supporting review excerpts
- Model version information

## Local MLflow Tracking

The saved models can be logged to local MLflow without retraining:

```bash
.venv311/bin/python src/models/log_saved_models_mlflow.py
```

This creates local MLflow experiments for each product and stores the tracking database at:

```text
data/mlflow/mlflow.db
```

Start the MLflow dashboard with:

```bash
.venv311/bin/mlflow ui \
  --backend-store-uri sqlite:///data/mlflow/mlflow.db \
  --host 127.0.0.1 \
  --port 5001 \
  --allowed-hosts "*" \
  --cors-allowed-origins "http://localhost:5001,http://127.0.0.1:5001"
```

Open the dashboard at:

```text
http://127.0.0.1:5001
```

The MLflow experiments are:

- `aspect-sentiment-blenders`
- `aspect-sentiment-vacuums`
- `aspect-sentiment-coffee_makers`

Linear SVC models do not provide probability-based confidence, so confidence is left unavailable in the scoring output.

## Model Training

Training uses Apache Spark and Java.

Run a data check:

```bash
.venv311/bin/python src/models/train.py --product-type blenders --run-name v1 --check-data
```

Run a full training process:

```bash
.venv311/bin/python src/models/train.py --product-type blenders --run-name v1 --speed-input data/product_type=blenders --no-mlflow
```

The trained models are saved under:

```text
data/models/<product_type>/v1/
```

The `--no-mlflow` option skips MLflow logging during the long training run. Existing saved models can be logged afterward using:

```text
src/models/log_saved_models_mlflow.py
```

## Airflow Pipeline

The Airflow DAG is located at:

```text
dags/review_insights_pipeline.py
```

It describes the workflow from data preparation through labeling, training, scoring, and summary generation.

The DAG was validated for import and represents the reproducible pipeline design. Full end-to-end execution requires the raw data, Java, Spark, API credentials, and sufficient memory.

## Evaluation

The project evaluates:

- Macro F1
- Precision and recall
- Baseline comparisons
- Human-labeled holdout reviews
- Natural-mix performance
- Training cost and time
- Full-scale scoring speed

The models were compared using Logistic Regression, Naive Bayes, and Linear SVC. Linear SVC was selected for the final product models based on cross-validation performance.

## Project Insights

The system produces aspect-level product rankings based on the percentage of positive reviews that mention each aspect.

The results show that Spark models can provide useful product-level insights at much lower cost and much higher speed than labeling every review with an LLM.

## Limitations

Some aspects are less reliable than others.

In particular:

- Vacuum and blender noise-level rankings are less reliable.
- Blender capacity/size rankings have weaker agreement with star ratings.
- Coffee-maker leaking rankings are less reliable.
- Linear SVC does not provide probability-based confidence.
- The model may miss short or indirect aspect mentions.

These limitations are reported transparently and should be considered when interpreting the rankings.

## Reproducibility

The project uses:

- GitHub for source control and team collaboration
- Apache Spark for large-scale processing
- Airflow for pipeline orchestration
- Docker for the local API and Streamlit demo
- MLflow for local experiment tracking and model artifacts
- Versioned configuration and saved model outputs

The Docker setup reproduces the deployed demo using the saved model artifacts. Reproducing the entire training pipeline requires the original review data, Java, Spark, Python dependencies, API credentials, and sufficient local resources.

## Future Work

Future improvements include:

- Running the complete Airflow pipeline in a containerized environment
- Using a shared MLflow server
- Improving confidence estimates for Linear SVC
- Improving performance for weak aspects
- Adding more product categories
- Deploying the application to a cloud environment

## Team

DATA 226 Big Data and Warehouse, Team 5, San José State University, Fall 2026.

| Member | Work |
| --- | --- |
| Pruthvi Chullikana House ([@pruthvich-dev](https://github.com/pruthvich-dev)) | Data pipeline (Spark cleaning, samples), full-scale scoring, product summary table, checks, Airflow DAG |
| Sayali Rao ([@SayaliiR](https://github.com/SayaliiR)) | LLM labeling and Spark MLlib training tools |
| Divija Puli ([@diviiinity](https://github.com/diviiinity)) | FastAPI service, Streamlit app, Docker and MLflow setup |

Each member also owned one product type end to end, from its aspects and labeling prompt through LLM labeling, model training and the hand check: vacuums (Pruthvi), coffee makers (Sayali) and blenders (Divija).
