"""
food_delivery_prediction_spark.py
==================================
PySpark / Spark MLlib version of the food delivery delay prediction pipeline.

Requirements:
  - PySpark (pip install pyspark)
  - Java 8+ on the system PATH

Usage:
  spark-submit food_delivery_prediction_spark.py
  -- or --
  python food_delivery_prediction_spark.py
"""

# ──────────────────────────── Imports ──────────────────────────────────
import math
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import (
    LinearRegression,
    RandomForestRegressor,
    GBTRegressor,
)
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline

# ──────────────────────────── Config ───────────────────────────────────
DATA_FILE = "food_delivery_data.csv"
TARGET_COL = "time_taken_min"
SEED = 42


# ═══════════════════════════════════════════════════════════════════════
# 1. SPARK SESSION
# ═══════════════════════════════════════════════════════════════════════

def create_spark_session() -> SparkSession:
    """Initialise a local Spark session."""
    spark = (
        SparkSession.builder
        .appName("FoodDeliveryDelayPrediction")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    print("✓ Spark session created")
    return spark


# ═══════════════════════════════════════════════════════════════════════
# 2. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════

def load_data(spark: SparkSession, path: str):
    """Load the CSV into a Spark DataFrame."""
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )
    print(f"✓ Loaded {path}  →  {df.count()} rows × {len(df.columns)} columns")
    df.printSchema()
    df.show(5, truncate=False)
    return df


# ═══════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════

def haversine_udf(lat1, lon1, lat2, lon2):
    """Spark-compatible haversine UDF (returns km)."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2 +
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
        math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# Register the UDF with PySpark
haversine_spark = F.udf(haversine_udf, DoubleType())


def engineer_features(df):
    """
    Add computed features:
      - distance_km   : Haversine between restaurant & delivery GPS
      - order_hour     : Extracted from order_time
      - order_day_of_week : Day extracted from order_date
      - order_month    : Month extracted from order_date
    """
    print("\n── Feature Engineering ──")

    # Haversine distance
    df = df.withColumn(
        "distance_km",
        haversine_spark(
            F.col("restaurant_latitude"), F.col("restaurant_longitude"),
            F.col("delivery_latitude"), F.col("delivery_longitude"),
        ),
    )

    # Temporal features
    df = df.withColumn("order_hour", F.split(F.col("order_time"), ":")[0].cast("int"))

    df = df.withColumn(
        "order_date_parsed",
        F.to_date(F.col("order_date"), "dd-MM-yyyy"),
    )
    df = df.withColumn("order_day_of_week", F.dayofweek("order_date_parsed"))
    df = df.withColumn("order_month", F.month("order_date_parsed"))

    # Drop raw GPS / date / time columns
    drop_cols = [
        "order_id", "restaurant_latitude", "restaurant_longitude",
        "delivery_latitude", "delivery_longitude",
        "order_date", "order_time", "order_date_parsed",
    ]
    df = df.drop(*drop_cols)

    print("✓ Features after engineering:")
    df.printSchema()
    return df


# ═══════════════════════════════════════════════════════════════════════
# 4. ENCODE CATEGORICALS & ASSEMBLE FEATURES
# ═══════════════════════════════════════════════════════════════════════

def build_pipeline_stages(df):
    """
    Build Spark ML pipeline stages:
      - StringIndexer for each categorical column
      - VectorAssembler to combine all features into a single vector
    """
    categorical_cols = [
        "weather_conditions", "road_traffic_density",
        "type_of_order", "type_of_vehicle",
        "festival", "city",
    ]
    numeric_cols = [
        "delivery_person_age", "delivery_person_ratings",
        "vehicle_condition", "multiple_deliveries",
        "distance_km", "order_hour", "order_day_of_week", "order_month",
    ]

    stages = []
    indexed_cols = []
    for col in categorical_cols:
        output_col = col + "_index"
        indexer = StringIndexer(inputCol=col, outputCol=output_col, handleInvalid="keep")
        stages.append(indexer)
        indexed_cols.append(output_col)

    feature_cols = numeric_cols + indexed_cols
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")
    stages.append(assembler)

    return stages, feature_cols


# ═══════════════════════════════════════════════════════════════════════
# 5. TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════════════

def evaluate_model(predictions, model_name: str) -> dict:
    """Compute MAE, RMSE, and R² for a set of predictions."""
    evaluator_mae = RegressionEvaluator(
        labelCol=TARGET_COL, predictionCol="prediction", metricName="mae"
    )
    evaluator_rmse = RegressionEvaluator(
        labelCol=TARGET_COL, predictionCol="prediction", metricName="rmse"
    )
    evaluator_r2 = RegressionEvaluator(
        labelCol=TARGET_COL, predictionCol="prediction", metricName="r2"
    )
    mae = evaluator_mae.evaluate(predictions)
    rmse = evaluator_rmse.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)

    print(f"  {model_name:<25} MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")
    return {"MAE": mae, "RMSE": rmse, "R²": r2}


def train_all_models(train_df, test_df, pipeline_stages: list):
    """Train multiple Spark ML regressors and evaluate each."""
    print("\n" + "=" * 70)
    print("  MODEL TRAINING & EVALUATION")
    print("=" * 70)

    regressors = {
        "Linear Regression": LinearRegression(
            featuresCol="features",
            labelCol=TARGET_COL,
            maxIter=100,
        ),
        "Random Forest": RandomForestRegressor(
            featuresCol="features",
            labelCol=TARGET_COL,
            numTrees=200,
            maxDepth=15,
            seed=SEED,
        ),
        "GBT Regressor": GBTRegressor(
            featuresCol="features",
            labelCol=TARGET_COL,
            maxIter=200,
            maxDepth=6,
            seed=SEED,
        ),
    }

    results = {}
    for name, regressor in regressors.items():
        print(f"\n  Training {name} …")
        pipe = Pipeline(stages=pipeline_stages + [regressor])
        model = pipe.fit(train_df)
        predictions = model.transform(test_df)
        metrics = evaluate_model(predictions, name)
        results[name] = metrics

    return results


# ═══════════════════════════════════════════════════════════════════════
# 6. RESULTS SUMMARY
# ═══════════════════════════════════════════════════════════════════════

def print_summary(results: dict):
    """Print a formatted comparison table."""
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 70)
    header = f"  {'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>10}"
    print(header)
    print(f"  {'─' * len(header)}")
    for name, m in results.items():
        print(f"  {name:<25} {m['MAE']:>8.2f} {m['RMSE']:>8.2f} {m['R²']:>10.4f}")

    best = min(results, key=lambda k: results[k]["MAE"])
    print(f"\n  ★ Best model (lowest MAE): {best}")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    spark = create_spark_session()

    # Load data
    df = load_data(spark, DATA_FILE)

    # Feature engineering
    df = engineer_features(df)

    # Build pipeline stages (indexers + assembler)
    stages, feature_cols = build_pipeline_stages(df)

    # Train / test split
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=SEED)
    print(f"\n  Train: {train_df.count()} rows  |  Test: {test_df.count()} rows")

    # Train & evaluate
    results = train_all_models(train_df, test_df, stages)

    # Summary
    print_summary(results)

    spark.stop()
    print("\n✓ Spark session stopped. Pipeline complete.")


if __name__ == "__main__":
    main()
