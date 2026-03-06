# 🍔 Food Delivery Delay Prediction System

A comprehensive Machine Learning & Big Data pipeline that **predicts food delivery times** (in minutes) using multiple ML algorithms and rich feature engineering.

---

## 📁 Project Structure

```
food-delivery-prediction/
├── generate_dataset.py              # Synthetic dataset generator (~10k rows)
├── food_delivery_prediction.py      # Main ML pipeline (scikit-learn + XGBoost)
├── food_delivery_prediction_spark.py # PySpark / Spark MLlib version
├── requirements.txt
├── README.md
└── plots/                           # Auto-generated visualizations
    ├── actual_vs_predicted.png
    ├── residual_distribution.png
    ├── feature_importance.png
    ├── model_comparison.png
    └── correlation_heatmap.png
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate the dataset

```bash
python generate_dataset.py
```

This creates `food_delivery_data.csv` with 10,000 synthetic delivery records.

### 3. Run the ML pipeline

```bash
python food_delivery_prediction.py
```

This will:
- Load & explore the data
- Engineer features (Haversine distance, temporal features)
- Train **4 models**: Linear Regression, Random Forest, Gradient Boosting, XGBoost
- Print a comparison table with **MAE**, **RMSE**, and **R²** metrics
- Save 5 plots to the `plots/` directory

### 4. (Optional) Run the PySpark version

> Requires PySpark and Java 8+.

```bash
pip install pyspark
python food_delivery_prediction_spark.py
```

---

## 🧠 Models Trained

| Model | Description |
|---|---|
| Linear Regression | Baseline linear model |
| Random Forest | Ensemble of 200 decision trees |
| Gradient Boosting | Sequential boosting with 200 estimators |
| XGBoost | Optimised gradient boosting (XGBoost library) |

---

## 📊 Visualizations

| Plot | Description |
|---|---|
| Actual vs Predicted | Scatter plot of true vs predicted delivery times |
| Residual Distribution | Histogram of prediction errors |
| Feature Importance | Bar chart of the best model's feature importances |
| Model Comparison | Side-by-side MAE / RMSE / R² across all models |
| Correlation Heatmap | Pearson correlation matrix of all features |

---

## 📝 Key Features Engineered

- **Haversine Distance** – Great-circle distance (km) between restaurant & delivery
- **Order Hour / Day of Week / Month** – Temporal patterns from timestamp
- **Label-Encoded Categoricals** – Weather, traffic, vehicle type, city, etc.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas** / **NumPy** – Data manipulation
- **scikit-learn** – ML models & evaluation
- **XGBoost** – Gradient boosting
- **Matplotlib** / **Seaborn** – Visualization
- **PySpark** (optional) – Distributed training via Spark MLlib
