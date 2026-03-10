"""
Project 4: Customer Churn Prediction with PySpark MLlib
=========================================================
Builds a binary classification model to predict customer churn
using Logistic Regression and a full ML Pipeline.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField,
                                IntegerType, DoubleType, StringType)
from pyspark.ml import Pipeline
from pyspark.ml.feature import (VectorAssembler, StandardScaler,
                                 StringIndexer, OneHotEncoder)
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_spark_session():
    return SparkSession.builder \
        .appName("ChurnPrediction") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()


def generate_customer_data(spark):
    """Simulate a customer dataset with churn labels."""
    import random
    random.seed(42)

    plans   = ["basic", "standard", "premium"]
    records = []
    for i in range(200):
        plan       = random.choice(plans)
        tenure     = random.randint(1, 72)
        monthly    = {"basic": 29.99, "standard": 59.99, "premium": 99.99}[plan]
        calls      = random.randint(0, 20)
        complaints = random.randint(0, 5)
        # Churn more likely for short tenure + high complaints
        churn_prob = 0.7 if (tenure < 12 and complaints > 2) else 0.15
        churn      = 1 if random.random() < churn_prob else 0
        records.append((i + 1, plan, tenure, monthly,
                        calls, complaints, float(churn)))

    schema = StructType([
        StructField("customer_id",      IntegerType(), True),
        StructField("plan",             StringType(),  True),
        StructField("tenure_months",    IntegerType(), True),
        StructField("monthly_charge",   DoubleType(),  True),
        StructField("support_calls",    IntegerType(), True),
        StructField("complaints",       IntegerType(), True),
        StructField("churn",            DoubleType(),  True),
    ])
    return spark.createDataFrame(records, schema)


def build_pipeline():
    """Construct the ML pipeline."""
    # Encode categorical feature
    plan_indexer = StringIndexer(inputCol="plan", outputCol="plan_idx", handleInvalid="keep")
    plan_ohe     = OneHotEncoder(inputCols=["plan_idx"], outputCols=["plan_vec"])

    # Assemble numeric + encoded features
    num_cols     = ["tenure_months", "monthly_charge", "support_calls", "complaints"]
    assembler    = VectorAssembler(
                        inputCols=num_cols + ["plan_vec"],
                        outputCol="raw_features")
    scaler       = StandardScaler(inputCol="raw_features", outputCol="features",
                                   withMean=True, withStd=True)

    lr = LogisticRegression(featuresCol="features", labelCol="churn",
                            maxIter=100, regParam=0.01)

    return Pipeline(stages=[plan_indexer, plan_ohe, assembler, scaler, lr])


def evaluate_model(predictions):
    binary_eval = BinaryClassificationEvaluator(labelCol="churn", metricName="areaUnderROC")
    multi_eval  = MulticlassClassificationEvaluator(labelCol="churn",
                        predictionCol="prediction", metricName="accuracy")

    auc      = binary_eval.evaluate(predictions)
    accuracy = multi_eval.evaluate(predictions)
    logger.info(f"AUC-ROC : {auc:.4f}")
    logger.info(f"Accuracy: {accuracy:.4f}")
    return auc, accuracy


def show_feature_importance(model, feature_names):
    lr_model = model.stages[-1]
    coefficients = lr_model.coefficients.toArray()
    importance = sorted(zip(feature_names, coefficients),
                        key=lambda x: abs(x[1]), reverse=True)
    logger.info("--- Feature Importances (by |coefficient|) ---")
    for name, coef in importance:
        print(f"  {name:<25} {coef:+.4f}")


def main():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    logger.info("Generating customer churn dataset...")
    df = generate_customer_data(spark)
    df.cache()

    logger.info(f"Dataset size: {df.count()} rows")
    churn_rate = df.filter(F.col("churn") == 1).count() / df.count()
    logger.info(f"Churn rate  : {churn_rate:.1%}")
    df.show(5)

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    logger.info(f"Train: {train_df.count()}, Test: {test_df.count()}")

    logger.info("Building and training pipeline...")
    pipeline = build_pipeline()
    model    = pipeline.fit(train_df)

    logger.info("Evaluating on test set...")
    predictions = model.transform(test_df)
    predictions.select("customer_id", "churn", "prediction", "probability").show(10)

    auc, accuracy = evaluate_model(predictions)

    # Confusion matrix
    logger.info("--- Confusion Matrix ---")
    predictions.groupBy("churn", "prediction") \
               .count() \
               .orderBy("churn", "prediction") \
               .show()

    # Feature importance
    feature_names = ["tenure_months", "monthly_charge",
                     "support_calls",  "complaints", "plan_vec"]
    show_feature_importance(model, feature_names)

    spark.stop()
    logger.info(f"Churn model done. AUC={auc:.4f}, Accuracy={accuracy:.4f}")


if __name__ == "__main__":
    main()
