"""
food_delivery_prediction.py
============================
End-to-end ML pipeline for predicting food delivery times (in minutes).

Pipeline stages:
  1. Data Loading & Exploration
  2. Preprocessing & Feature Engineering
  3. Model Training (Linear Regression, Random Forest, Gradient Boosting, XGBoost)
  4. Evaluation (MAE, RMSE, R2)
  5. Visualization (scatter, residuals, feature importance, model comparison, heatmap)
"""

# ----------------------------- Imports ----------------------------------
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend - plots saved to PNG files
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARN] xgboost not installed - XGBoost model will be skipped.")

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")

# ----------------------------- Configuration ----------------------------
DATA_FILE = "food_delivery_data.csv"
TEST_SIZE = 0.20
RANDOM_STATE = 42
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)


# ========================================================================
# 1. DATA LOADING & EXPLORATION
# ========================================================================

def load_and_explore(filepath: str) -> pd.DataFrame:
    """Load the CSV and print basic statistics."""
    print("=" * 70)
    print("  STEP 1 : DATA LOADING & EXPLORATION")
    print("=" * 70)

    df = pd.read_csv(filepath)
    print(f"\n[OK] Loaded {filepath}  ->  {df.shape[0]} rows x {df.shape[1]} columns\n")

    print("-- Data types --")
    print(df.dtypes.to_string())

    print("\n-- First 5 rows --")
    print(df.head().to_string())

    print("\n-- Statistical summary --")
    print(df.describe().to_string())

    print("\n-- Missing values --")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("  No missing values found.")
    else:
        print(missing.to_string())

    return df


# ========================================================================
# 2. PREPROCESSING & FEATURE ENGINEERING
# ========================================================================

def haversine(lat1, lon1, lat2, lon2):
    """Vectorised haversine distance (km) using NumPy arrays."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the data, engineer features, and encode categoricals.
    Returns a fully numeric DataFrame ready for modelling.
    """
    print("\n" + "=" * 70)
    print("  STEP 2 : PREPROCESSING & FEATURE ENGINEERING")
    print("=" * 70)

    df = df.copy()

    # -- 2a. Handle missing values ----------------------------------------
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Filled {col} NaNs with median ({median_val})")

    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"  Filled {col} NaNs with mode ({mode_val})")

    # -- 2b. Distance feature (Haversine) ---------------------------------
    df["distance_km"] = haversine(
        df["restaurant_latitude"].values, df["restaurant_longitude"].values,
        df["delivery_latitude"].values, df["delivery_longitude"].values,
    )
    print(f"  [OK] Created 'distance_km' (mean = {df['distance_km'].mean():.2f} km)")

    # -- 2c. Temporal features from order_date & order_time ----------------
    df["order_datetime"] = pd.to_datetime(
        df["order_date"] + " " + df["order_time"], format="%d-%m-%Y %H:%M", errors="coerce"
    )
    df["order_hour"] = df["order_datetime"].dt.hour
    df["order_day_of_week"] = df["order_datetime"].dt.dayofweek  # 0=Mon
    df["order_month"] = df["order_datetime"].dt.month
    print("  [OK] Extracted order_hour, order_day_of_week, order_month")

    # -- 2d. Encode categorical features -----------------------------------
    label_encoders: dict[str, LabelEncoder] = {}
    cols_to_encode = [
        "weather_conditions", "road_traffic_density", "type_of_order",
        "type_of_vehicle", "festival", "city",
    ]

    for col in cols_to_encode:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"  [OK] Label-encoded '{col}'  ->  classes: {list(le.classes_)}")

    # -- 2e. Drop columns no longer needed ---------------------------------
    drop_cols = [
        "order_id", "restaurant_latitude", "restaurant_longitude",
        "delivery_latitude", "delivery_longitude",
        "order_date", "order_time", "order_datetime",
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    print(f"\n  [OK] Dropped non-feature columns: {drop_cols}")
    print(f"  Final feature set: {list(df.columns)}")

    return df


# ========================================================================
# 3. MODEL TRAINING
# ========================================================================

def build_models() -> dict:
    """Return a dictionary of model name -> estimator."""
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=RANDOM_STATE, verbosity=0, n_jobs=-1
        )
    return models


def train_and_evaluate(
    X_train: pd.DataFrame, X_test: pd.DataFrame,
    y_train: pd.Series, y_test: pd.Series,
) -> tuple[dict, dict]:
    """
    Train all models and collect metrics.
    Returns:
        results  - {model_name: {MAE, RMSE, R2}}
        trained  - {model_name: fitted estimator}
    """
    print("\n" + "=" * 70)
    print("  STEP 3 : MODEL TRAINING & EVALUATION")
    print("=" * 70)

    models = build_models()
    results: dict[str, dict] = {}
    trained: dict[str, object] = {}

    for name, model in models.items():
        print(f"\n  Training {name} ...", end=" ")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        trained[name] = model
        print(f"MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.4f}")

    return results, trained


# ========================================================================
# 4. EVALUATION SUMMARY
# ========================================================================

def print_evaluation_table(results: dict):
    """Pretty-print a comparison table of model metrics."""
    print("\n" + "=" * 70)
    print("  STEP 4 : MODEL COMPARISON")
    print("=" * 70)

    header = f"{'Model':<25} {'MAE':>8} {'RMSE':>8} {'R2':>10}"
    print(f"\n  {header}")
    print(f"  {'-' * len(header)}")
    for name, m in results.items():
        print(f"  {name:<25} {m['MAE']:>8.2f} {m['RMSE']:>8.2f} {m['R2']:>10.4f}")

    best = min(results, key=lambda k: results[k]["MAE"])
    print(f"\n  * Best model (lowest MAE): {best}")
    return best


# ========================================================================
# 5. VISUALIZATIONS
# ========================================================================

def _save(fig, name: str):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"    Saved -> {path}")


def plot_actual_vs_predicted(y_test, y_pred, model_name: str):
    """Scatter plot of actual vs predicted delivery times."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.35, s=15, color="#4C72B0")
    lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]
    ax.plot(lims, lims, "--", color="#C44E52", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Delivery Time (min)", fontsize=12)
    ax.set_ylabel("Predicted Delivery Time (min)", fontsize=12)
    ax.set_title(f"Actual vs Predicted - {model_name}", fontsize=14, fontweight="bold")
    ax.legend()
    _save(fig, "actual_vs_predicted.png")
    plt.close(fig)


def plot_residuals(y_test, y_pred, model_name: str):
    """Histogram + KDE of residuals (prediction errors)."""
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, kde=True, bins=50, color="#55A868", ax=ax)
    ax.axvline(0, color="#C44E52", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Residual (Actual - Predicted)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Residual Distribution - {model_name}", fontsize=14, fontweight="bold")
    _save(fig, "residual_distribution.png")
    plt.close(fig)


def plot_feature_importance(model, feature_names: list, model_name: str):
    """Bar chart of feature importances (tree-based models only)."""
    if not hasattr(model, "feature_importances_"):
        print(f"    {model_name} does not expose feature_importances_ - skipping.")
        return
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis", len(indices))
    ax.barh(
        [feature_names[i] for i in indices],
        importance[indices],
        color=colors,
    )
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Feature Importances - {model_name}", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    _save(fig, "feature_importance.png")
    plt.close(fig)


def plot_model_comparison(results: dict):
    """Grouped bar chart comparing MAE, RMSE, and R2 across models."""
    model_names = list(results.keys())
    mae_vals = [results[m]["MAE"] for m in model_names]
    rmse_vals = [results[m]["RMSE"] for m in model_names]
    r2_vals = [results[m]["R2"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.25

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(x - width, mae_vals, width, label="MAE", color="#4C72B0")
    ax1.bar(x, rmse_vals, width, label="RMSE", color="#DD8452")
    ax1.set_ylabel("Error (minutes)", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, fontsize=11)
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.bar(x + width, r2_vals, width, label="R2", color="#55A868")
    ax2.set_ylabel("R2 Score", fontsize=12)
    ax2.legend(loc="upper right")

    ax1.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    _save(fig, "model_comparison.png")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame):
    """Heatmap of Pearson correlations for all numeric features."""
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df.corr(numeric_only=True)
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        linewidths=0.5, ax=ax, square=True, cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    _save(fig, "correlation_heatmap.png")
    plt.close(fig)


# ========================================================================
# MAIN PIPELINE
# ========================================================================

def main():
    # 1. Load & explore
    raw_df = load_and_explore(DATA_FILE)

    # 2. Preprocess
    df = preprocess(raw_df)

    # Separate features / target
    TARGET = "time_taken_min"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"\n  Train: {X_train.shape[0]} samples  |  Test: {X_test.shape[0]} samples")

    # 3 & 4. Train & evaluate
    results, trained = train_and_evaluate(X_train, X_test, y_train, y_test)
    best_name = print_evaluation_table(results)

    # 5. Visualize
    print("\n" + "=" * 70)
    print("  STEP 5 : VISUALIZATIONS")
    print("=" * 70)

    best_model = trained[best_name]
    y_pred_best = best_model.predict(X_test)

    plot_actual_vs_predicted(y_test, y_pred_best, best_name)
    plot_residuals(y_test, y_pred_best, best_name)
    plot_feature_importance(best_model, list(X.columns), best_name)
    plot_model_comparison(results)
    plot_correlation_heatmap(df)

    print("\n" + "=" * 70)
    print("  [OK] Pipeline complete. All plots saved to the 'plots/' directory.")
    print("=" * 70)


if __name__ == "__main__":
    main()
