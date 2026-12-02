"""Spark MLlib features, classifiers, the combined model and scoring helpers.

A saved model takes the raw review columns. The text processing, Logistic
Regression and Naive Bayes are built-in Spark stages. PySpark's OneVsRest (used
for Linear SVC) scores through Python functions, so it needs Python workers and
that overhead is part of its measured scoring speed.
"""
import os
import statistics
import sys
import time
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (LinearSVC, LogisticRegression, NaiveBayes, OneVsRest,
                                       OneVsRestModel)
from pyspark.ml.feature import (IDF, CountVectorizer, IndexToString, NGram, RegexTokenizer,
                                SQLTransformer, StopWordsRemover, VectorAssembler)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, DoubleType, StringType, StructField, StructType

import prep

KEEP_WORDS = {"no", "not", "nor", "never"}
SENTIMENT_COLUMNS = ["positive", "negative", "neutral", "not_mentioned"]

SCHEMA = StructType(
    [StructField("review_id", StringType()), StructField("parent_asin", StringType()),
     StructField("rating", DoubleType()), StructField("title", StringType()),
     StructField("text", StringType()), StructField("helpful_vote", DoubleType()),
     StructField("verified_purchase", BooleanType())])


def get_spark(local_dir=None):
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = SparkSession.builder.appName("aspect-sentiment").config("spark.ui.enabled", "false")
    if "SPARK_MASTER_URL" not in os.environ:
        builder = (builder.master("local[*]").config("spark.driver.host", "127.0.0.1")
                   .config("spark.driver.bindAddress", "127.0.0.1")
                   .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g")))
    if local_dir:
        builder = builder.config("spark.local.dir", local_dir)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def to_spark(spark, df, label_types=()):
    """pandas -> Spark with an explicit schema. label_types: extra numeric columns."""
    schema = StructType(list(SCHEMA.fields) + [StructField(c, DoubleType()) for c in label_types])
    columns = [f.name for f in schema.fields]
    rows = [tuple(v.item() if hasattr(v, "item") else v for v in row)
            for row in df[columns].itertuples(index=False, name=None)]
    return spark.createDataFrame(rows, schema)


def read_reviews(spark, path, product_type):
    """Parquet is read by Spark itself (works for large data); CSV goes through pandas."""
    path = Path(path)
    if path.is_dir() or path.suffix == ".parquet":
        df = spark.read.parquet(str(path))
        missing = [c for c in prep.REVIEW_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Reviews are missing columns: {missing}")
        if "product_type" in df.columns:
            if df.filter(F.col("product_type") != product_type).limit(1).count():
                raise ValueError("The input has rows of another product type (or spells the name differently).")
        df = df.select(*[F.col(f.name).cast(f.dataType).alias(f.name) for f in SCHEMA.fields])
    else:
        table = prep.read_table(path)
        if "product_type" in table.columns and set(table["product_type"].dropna()) - {product_type}:
            raise ValueError("The input has rows of another product type (or spells the name differently).")
        df = to_spark(spark, prep.load_reviews(path))
    return df.withColumn("product_type", F.lit(product_type))


def clean_sql():
    """Lowercase, drop HTML leftovers and spell out "n't" so negations survive."""
    expr = "lower(concat_ws(' ', coalesce(title, ''), coalesce(text, '')))"
    steps = [
        (r"<br\\s*/?>|\\[\\[videoid:[^\\]]*\\]\\]", " "),
        (r"&#39;|&#x27;|&apos;|’|‘", "'"),
        (r"&#?[a-z0-9]+;", " "),
        (r"\\bcan't\\b", "can not"),
        (r"\\bwon't\\b", "will not"),
        (r"n't\\b", " not"),
        (r"\\bcannot\\b", "can not"),
        (r"'", ""),
    ]
    for pattern, replacement in steps:
        expr = f'regexp_replace({expr}, "{pattern}", "{replacement}")'
    return expr


def feature_stages(text_weighting, ngram_max, metadata, min_df, vocab_size):
    """TF-IDF of title + text. metadata=True adds review features (length, votes, verified, rating)."""
    if text_weighting not in ("tfidf", "binary") or ngram_max not in (1, 2):
        raise ValueError('text_weighting must be "tfidf" or "binary", and ngram_max 1 or 2.')
    stop_words = [w for w in StopWordsRemover.loadDefaultStopWords("english") if w not in KEEP_WORDS]
    stages = [
        SQLTransformer(statement=f"SELECT *, trim({clean_sql()}) AS clean_text FROM __THIS__"),
        RegexTokenizer(inputCol="clean_text", outputCol="tokens", pattern="[^a-z0-9]+"),
        StopWordsRemover(inputCol="tokens", outputCol="words", stopWords=stop_words),
    ]
    columns = ["words"]
    if ngram_max == 2:
        # Phrases are built before filler words are removed, so "not hot" stays intact.
        stages.append(NGram(n=2, inputCol="tokens", outputCol="bigrams"))
        columns.append("bigrams")
    vectors = []
    for column in columns:
        counts = f"{column}_counts"
        stages.append(CountVectorizer(inputCol=column, outputCol=counts, minDF=float(min_df),
                                      vocabSize=vocab_size, binary=text_weighting == "binary"))
        if text_weighting == "tfidf":
            stages.append(IDF(inputCol=counts, outputCol=f"{column}_tfidf"))
            vectors.append(f"{column}_tfidf")
        else:
            vectors.append(counts)
    if metadata:
        # Scaled to 0..1, because Naive Bayes cannot take negative values.
        numeric = {
            "f_length": "least(ln(1 + size(split(clean_text, ' +'))) / 8.0, 1.0)",
            "f_helpful": "least(ln(1 + greatest(coalesce(helpful_vote, 0.0), 0.0)) / 8.0, 1.0)",
            "f_verified": "case when verified_purchase then 1.0 else 0.0 end",
            "f_rating": "least(greatest(coalesce(rating, 0.0) / 5.0, 0.0), 1.0)",
        }
        select = ", ".join(f"{sql} AS {name}" for name, sql in numeric.items())
        stages.append(SQLTransformer(statement=f"SELECT *, {select} FROM __THIS__"))
        vectors += list(numeric)
    stages.append(VectorAssembler(inputCols=vectors, outputCol="features"))
    return stages


def fit_features(df, features):
    """Learn vocabulary and weights. Call with TRAINING rows only."""
    return Pipeline(stages=feature_stages(**features)).fit(df)


def make_classifier(setting, label_col, weight_col, outputs=None):
    algorithm, strength = setting["algorithm"], setting["strength"]
    common = {"featuresCol": "features", "labelCol": label_col, "weightCol": weight_col, **(outputs or {})}
    if algorithm == "logistic_regression":
        return LogisticRegression(family="multinomial", regParam=strength,
                                  elasticNetParam=setting["elastic_net"], maxIter=100, **common)
    if algorithm == "naive_bayes":
        return NaiveBayes(smoothing=strength, modelType="multinomial", **common)
    if algorithm == "linear_svc":
        # Spark's LinearSVC handles two classes; OneVsRest extends it to more.
        # PySpark's OneVsRestModel reads each two-class model's score from a column with the OUTER
        # raw-prediction name, so both must match (otherwise a model with several aspects fails).
        raw = common.get("rawPredictionCol", "rawPrediction")
        binary = LinearSVC(featuresCol="features", regParam=strength, maxIter=50, rawPredictionCol=raw)
        return OneVsRest(classifier=binary, **common)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def output_columns(algorithm, aspect):
    columns = {"predictionCol": f"{aspect}_index", "rawPredictionCol": f"{aspect}_raw"}
    if algorithm != "linear_svc":  # OneVsRest gives no probabilities
        columns["probabilityCol"] = f"{aspect}_probability"
    return columns


def head_stages(aspect, fitted, classes):
    """The stages that add `<aspect>_sentiment` to the combined model."""
    if fitted is None:  # only one class was seen: always predict it
        return [SQLTransformer(statement=f"SELECT *, '{classes[0]}' AS {aspect}_sentiment FROM __THIS__")]
    return [fitted, IndexToString(inputCol=f"{aspect}_index", outputCol=f"{aspect}_sentiment",
                                  labels=list(classes))]


def combine(feature_model, heads):
    """One multi-label model: shared features, then one output per aspect."""
    return PipelineModel(stages=list(feature_model.stages) + [s for head in heads for s in head])


def restore_columns(model):
    """Repair a loaded combined model that contains Linear SVC.

    PySpark (seen in 3.5.8) forgets OneVsRestModel's raw-prediction column name
    when loading, so scoring fails. The name is restored from the two-class
    models, which keep it. Harmless for other models.
    """
    for stage in model.stages:
        if isinstance(stage, OneVsRestModel):
            stage._set(rawPredictionCol=stage.models[0].getRawPredictionCol())
    return model


def load_model(path):
    """Load a saved combined model. Use this instead of PipelineModel.load.

    For a model loaded another way, such as mlflow.spark.load_model, pass the
    result to restore_columns.
    """
    return restore_columns(PipelineModel.load(str(path)))


def to_scored(df, aspects, model_version):
    """The team's scored/ format: one row per review and aspect.

    confidence is the probability of the predicted class (not yet checked for
    reliability). It is empty where a model has no probabilities.
    """
    items = []
    for aspect in aspects:
        column = f"{aspect}_probability"
        confidence = (F.array_max(vector_to_array(F.col(column))) if column in df.columns
                      else F.lit(None).cast("double"))
        items.append(F.struct(F.lit(aspect).alias("aspect"), F.col(f"{aspect}_sentiment").alias("sentiment"),
                              confidence.alias("confidence")))
    return (df.select("review_id", "parent_asin", "product_type", F.explode(F.array(*items)).alias("x"))
            .select("review_id", "parent_asin", "product_type", "x.aspect", "x.sentiment", "x.confidence",
                    F.lit(model_version).alias("model_version")))


def to_probabilities(df, class_lists):
    """Extra output: all four class probabilities per review and aspect.

    A value is empty (not zero) when the model has no probabilities, or never saw
    that class in training.
    """
    items = []
    for aspect, classes in class_lists.items():
        column = f"{aspect}_probability"
        fields = [F.lit(aspect).alias("aspect")]
        for name in SENTIMENT_COLUMNS:
            if column in df.columns and name in classes:
                value = vector_to_array(F.col(column)).getItem(classes.index(name))
            else:
                value = F.lit(None).cast("double")
            fields.append(value.alias(f"p_{name}"))
        items.append(F.struct(*fields))
    return (df.select("review_id", F.explode(F.array(*items)).alias("x"))
            .select("review_id", "x.*"))


def time_scoring(models, reviews, aspects, repeats):
    """Seconds to score the same cached reviews with each model.

    One untimed warm-up each, then `repeats` rounds; the order rotates so no
    model always goes first. Returns family -> list of seconds.
    """
    reviews = reviews.cache()
    count = reviews.count()

    def run(model):
        scored = to_scored(model.transform(reviews), aspects, "benchmark")
        scored.write.format("noop").mode("overwrite").save()  # computes everything, writes nothing

    names = list(models)
    for name in names:
        run(models[name])
    times = {name: [] for name in names}
    for round_number in range(repeats):
        shift = round_number % len(names)
        for name in names[shift:] + names[:shift]:
            started = time.time()
            run(models[name])
            times[name].append(round(time.time() - started, 3))
    reviews.unpersist()
    return count, times, {name: statistics.median(v) for name, v in times.items()}
