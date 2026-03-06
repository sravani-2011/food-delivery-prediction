"""
app.py
======
Streamlit dashboard for the Food Delivery Delay Prediction System.
A portfolio-grade, dark-themed, interactive ML showcase.

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import io

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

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

# ----------------------------- Page Config --------------------------------
st.set_page_config(
    page_title="Food Delivery Delay Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Custom CSS ---------------------------------
st.markdown("""
<style>
/* --- Global --- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* --- Hero banner --- */
.hero {
    background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 50%, #FFC947 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(255, 107, 107, 0.25);
}
.hero h1 { color: #fff; font-size: 2.2rem; margin: 0; font-weight: 800; }
.hero p  { color: rgba(255,255,255,0.9); font-size: 1.05rem; margin-top: 0.5rem; }

/* --- Metric cards --- */
.metric-card {
    background: linear-gradient(145deg, #1e2433 0%, #252d3f 100%);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(255, 107, 107, 0.15);
}
.metric-card .label { color: #8892a4; font-size: 0.82rem; text-transform: uppercase;
                       letter-spacing: 0.5px; margin-bottom: 0.3rem; }
.metric-card .value { color: #fff; font-size: 1.8rem; font-weight: 700; }
.metric-card .sub   { color: #FF6B6B; font-size: 0.8rem; margin-top: 0.2rem; }

/* --- Prediction result --- */
.prediction-box {
    background: linear-gradient(135deg, #1a1f2e 0%, #252d3f 100%);
    border: 2px solid #FF6B6B;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 1.5rem 0;
    box-shadow: 0 0 30px rgba(255, 107, 107, 0.15);
}
.prediction-box .time { font-size: 3.5rem; font-weight: 800; color: #FF6B6B; }
.prediction-box .unit { font-size: 1.2rem; color: #8892a4; }

/* --- Section header --- */
.section-header {
    font-size: 1.3rem; font-weight: 700; color: #fff;
    border-left: 4px solid #FF6B6B; padding-left: 12px;
    margin: 1.5rem 0 1rem 0;
}

/* --- Table styling --- */
.dataframe { border-radius: 8px !important; }

/* --- Sidebar --- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1117 0%, #151b28 100%);
}
[data-testid="stSidebar"] .css-1d391kg { padding-top: 1rem; }

/* --- Tabs --- */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #1a1f2e; border-radius: 8px;
    color: #8892a4; font-weight: 600;
    border: 1px solid rgba(255,255,255,0.05);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #FF6B6B, #FF8E53) !important;
    color: #fff !important;
}
</style>
""", unsafe_allow_html=True)


# =================== DATA & MODEL UTILITIES ==============================

DATA_FILE = "food_delivery_data.csv"
RANDOM_STATE = 42

CATEGORICAL_COLS = [
    "weather_conditions", "road_traffic_density", "type_of_order",
    "type_of_vehicle", "festival", "city",
]

CATEGORY_OPTIONS = {
    "weather_conditions": ["Sunny", "Cloudy", "Rainy", "Stormy", "Foggy"],
    "road_traffic_density": ["Low", "Medium", "High", "Jam"],
    "type_of_order": ["Snack", "Meal", "Drinks", "Buffet"],
    "type_of_vehicle": ["Motorcycle", "Scooter", "Electric Scooter", "Bicycle"],
    "festival": ["No", "Yes"],
    "city": ["Metropolitian", "Urban", "Semi-Urban"],
}


def haversine_vec(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def ensure_dataset_exists():
    """Auto-generate the dataset CSV if it doesn't exist (e.g. on Streamlit Cloud)."""
    if not os.path.exists(DATA_FILE):
        from generate_dataset import generate_dataset
        df = generate_dataset()
        df.to_csv(DATA_FILE, index=False)


@st.cache_data(show_spinner=False)
def load_raw_data():
    ensure_dataset_exists()
    return pd.read_csv(DATA_FILE)


@st.cache_resource(show_spinner=False)
def train_all_models():
    """Load data, preprocess, train models, return everything needed."""
    ensure_dataset_exists()
    df = pd.read_csv(DATA_FILE).copy()

    # Feature engineering
    df["distance_km"] = haversine_vec(
        df["restaurant_latitude"].values, df["restaurant_longitude"].values,
        df["delivery_latitude"].values, df["delivery_longitude"].values,
    )
    df["order_datetime"] = pd.to_datetime(
        df["order_date"] + " " + df["order_time"], format="%d-%m-%Y %H:%M", errors="coerce"
    )
    df["order_hour"] = df["order_datetime"].dt.hour
    df["order_day_of_week"] = df["order_datetime"].dt.dayofweek
    df["order_month"] = df["order_datetime"].dt.month

    label_encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    drop = ["order_id", "restaurant_latitude", "restaurant_longitude",
            "delivery_latitude", "delivery_longitude",
            "order_date", "order_time", "order_datetime"]
    df.drop(columns=[c for c in drop if c in df.columns], inplace=True)

    TARGET = "time_taken_min"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    models_def = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE),
    }
    if HAS_XGBOOST:
        models_def["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE, verbosity=0, n_jobs=-1)

    results = {}
    trained = {}
    for name, model in models_def.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "MAE": round(mean_absolute_error(y_test, y_pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
            "R2": round(r2_score(y_test, y_pred), 4),
        }
        trained[name] = model

    best_name = min(results, key=lambda k: results[k]["MAE"])
    return trained, results, best_name, label_encoders, list(X.columns), X_test, y_test, df


# ====================== SIDEBAR NAVIGATION ================================

st.sidebar.markdown("""
<div style="text-align:center; padding: 1rem 0;">
    <span style="font-size: 2.5rem;">🍔</span>
    <h2 style="color:#FF6B6B; margin: 0.3rem 0 0 0; font-size:1.1rem;">Delivery Predictor</h2>
    <p style="color:#8892a4; font-size: 0.75rem; margin:0;">ML-Powered Dashboard</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🔮 Predict", "📊 Model Comparison", "📈 Visualizations", "🧠 SHAP Explainability", "🗂 Dataset Explorer"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit + scikit-learn")


# ====================== LOAD MODELS =======================================

with st.spinner("Training models..."):
    trained, results, best_name, label_encoders, feature_cols, X_test, y_test, processed_df = train_all_models()


# ====================== PAGES =============================================

# ---- HOME PAGE -----------------------------------------------------------
if page == "🏠 Home":
    st.markdown("""
    <div class="hero">
        <h1>🍔 Food Delivery Delay Predictor</h1>
        <p>Machine Learning system that predicts delivery times using distance, weather, traffic & more</p>
    </div>
    """, unsafe_allow_html=True)

    raw_df = load_raw_data()

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Total Orders</div>
            <div class="value">{len(raw_df):,}</div>
            <div class="sub">in dataset</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        avg_time = raw_df["time_taken_min"].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="label">Avg Delivery</div>
            <div class="value">{avg_time:.1f}</div>
            <div class="sub">minutes</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Best Model</div>
            <div class="value">{best_name.split()[0]}</div>
            <div class="sub">{best_name}</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Best R2 Score</div>
            <div class="value">{results[best_name]['R2']}</div>
            <div class="sub">accuracy</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Quick overview
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Delivery Time Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(raw_df["time_taken_min"], kde=True, bins=50, color="#FF6B6B", ax=ax, edgecolor="none", alpha=0.7)
        ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
        ax.tick_params(colors="#8892a4"); ax.xaxis.label.set_color("#8892a4"); ax.yaxis.label.set_color("#8892a4")
        ax.set_xlabel("Delivery Time (min)"); ax.set_ylabel("Count")
        for spine in ax.spines.values(): spine.set_color("#2a2f3e")
        st.pyplot(fig); plt.close(fig)

    with col2:
        st.markdown('<div class="section-header">Orders by Weather</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        weather_counts = raw_df["weather_conditions"].value_counts()
        colors_pal = ["#FF6B6B", "#FF8E53", "#FFC947", "#55A868", "#4C72B0"]
        ax.bar(weather_counts.index, weather_counts.values, color=colors_pal[:len(weather_counts)], edgecolor="none", width=0.6, zorder=3)
        ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
        ax.tick_params(colors="#8892a4"); ax.yaxis.label.set_color("#8892a4")
        ax.set_ylabel("Count")
        for spine in ax.spines.values(): spine.set_color("#2a2f3e")
        ax.grid(axis="y", color="#2a2f3e", linewidth=0.5, zorder=0)
        st.pyplot(fig); plt.close(fig)

    st.markdown("""
    <div style="background:#1a1f2e; border-radius:12px; padding:1.5rem; margin-top:1rem; border:1px solid rgba(255,255,255,0.05);">
        <h4 style="color:#FF6B6B; margin-top:0;">How it works</h4>
        <ol style="color:#c0c6d0; line-height:2;">
            <li><b>Data</b> - 10,000 synthetic delivery records with 18 features</li>
            <li><b>Features</b> - Haversine distance, weather, traffic, vehicle type, time of day</li>
            <li><b>Models</b> - Linear Regression, Random Forest, Gradient Boosting, XGBoost</li>
            <li><b>Best</b> - Gradient Boosting achieves R2 = 0.95 with MAE of ~3.6 minutes</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)


# ---- PREDICT PAGE --------------------------------------------------------
elif page == "🔮 Predict":
    st.markdown("""
    <div class="hero">
        <h1>🔮 Predict Delivery Time</h1>
        <p>Enter delivery parameters to get a real-time prediction</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="section-header">Location & Distance</div>', unsafe_allow_html=True)
            rest_lat = st.number_input("Restaurant Latitude", value=19.07, format="%.4f")
            rest_lon = st.number_input("Restaurant Longitude", value=72.87, format="%.4f")
            del_lat  = st.number_input("Delivery Latitude", value=19.12, format="%.4f")
            del_lon  = st.number_input("Delivery Longitude", value=72.92, format="%.4f")

        with c2:
            st.markdown('<div class="section-header">Delivery Person</div>', unsafe_allow_html=True)
            age = st.slider("Age", 18, 50, 28)
            ratings = st.slider("Ratings", 1.0, 5.0, 4.2, 0.1)
            vehicle_cond = st.slider("Vehicle Condition (0=poor, 3=great)", 0, 3, 2)
            vehicle_type = st.selectbox("Vehicle Type", CATEGORY_OPTIONS["type_of_vehicle"])

        with c3:
            st.markdown('<div class="section-header">Order Details</div>', unsafe_allow_html=True)
            weather = st.selectbox("Weather", CATEGORY_OPTIONS["weather_conditions"])
            traffic = st.selectbox("Traffic Density", CATEGORY_OPTIONS["road_traffic_density"])
            order_type = st.selectbox("Order Type", CATEGORY_OPTIONS["type_of_order"])
            multi = st.slider("Multiple Deliveries", 0, 3, 0)
            festival = st.selectbox("Festival", CATEGORY_OPTIONS["festival"])
            city = st.selectbox("City Type", CATEGORY_OPTIONS["city"])
            order_hour = st.slider("Order Hour", 0, 23, 14)
            order_dow  = st.slider("Day of Week (0=Mon)", 0, 6, 2)
            order_month = st.slider("Month", 1, 12, 6)

        submitted = st.form_submit_button("🚀 Predict Delivery Time", use_container_width=True)

    if submitted:
        distance = haversine_vec(
            np.array([rest_lat]), np.array([rest_lon]),
            np.array([del_lat]), np.array([del_lon]),
        )[0]

        input_data = {
            "delivery_person_age": age,
            "delivery_person_ratings": ratings,
            "vehicle_condition": vehicle_cond,
            "multiple_deliveries": multi,
            "distance_km": distance,
            "order_hour": order_hour,
            "order_day_of_week": order_dow,
            "order_month": order_month,
        }
        for col in CATEGORICAL_COLS:
            val_map = {"weather_conditions": weather, "road_traffic_density": traffic,
                       "type_of_order": order_type, "type_of_vehicle": vehicle_type,
                       "festival": festival, "city": city}
            input_data[col] = label_encoders[col].transform([val_map[col]])[0]

        input_df = pd.DataFrame([input_data])[feature_cols]

        best_model = trained[best_name]
        prediction = best_model.predict(input_df)[0]

        st.markdown(f"""
        <div class="prediction-box">
            <div class="unit">Estimated Delivery Time</div>
            <div class="time">{prediction:.1f}</div>
            <div class="unit">minutes</div>
            <p style="color:#8892a4; margin-top:1rem; font-size:0.85rem;">
                Predicted by <b style="color:#FF6B6B;">{best_name}</b> | Distance: {distance:.2f} km
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Show all model predictions
        st.markdown('<div class="section-header">All Model Predictions</div>', unsafe_allow_html=True)
        cols = st.columns(len(trained))
        for i, (name, model) in enumerate(trained.items()):
            pred = model.predict(input_df)[0]
            with cols[i]:
                highlight = "border:2px solid #FF6B6B;" if name == best_name else ""
                st.markdown(f"""<div class="metric-card" style="{highlight}">
                    <div class="label">{name}</div>
                    <div class="value">{pred:.1f}</div>
                    <div class="sub">minutes</div>
                </div>""", unsafe_allow_html=True)


# ---- MODEL COMPARISON PAGE -----------------------------------------------
elif page == "📊 Model Comparison":
    st.markdown("""
    <div class="hero">
        <h1>📊 Model Comparison</h1>
        <p>Side-by-side evaluation of all trained models</p>
    </div>
    """, unsafe_allow_html=True)

    # Metrics table
    metrics_df = pd.DataFrame(results).T
    metrics_df.index.name = "Model"
    metrics_df = metrics_df.reset_index()

    st.markdown('<div class="section-header">Performance Metrics</div>', unsafe_allow_html=True)
    st.dataframe(
        metrics_df.style.highlight_min(subset=["MAE", "RMSE"], color="#2d4a3e")
                        .highlight_max(subset=["R2"], color="#2d4a3e")
                        .format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.4f}"}),
        use_container_width=True, hide_index=True,
    )

    # Bar charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">MAE & RMSE Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(results))
        names = list(results.keys())
        w = 0.35
        ax.bar(x - w/2, [results[n]["MAE"] for n in names], w, label="MAE", color="#FF6B6B", edgecolor="none", zorder=3)
        ax.bar(x + w/2, [results[n]["RMSE"] for n in names], w, label="RMSE", color="#FF8E53", edgecolor="none", zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
        ax.legend(facecolor="#1a1f2e", edgecolor="#2a2f3e", labelcolor="#c0c6d0")
        ax.set_ylabel("Error (minutes)")
        ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
        ax.tick_params(colors="#8892a4"); ax.yaxis.label.set_color("#8892a4")
        for spine in ax.spines.values(): spine.set_color("#2a2f3e")
        ax.grid(axis="y", color="#2a2f3e", linewidth=0.5, zorder=0)
        st.pyplot(fig); plt.close(fig)

    with col2:
        st.markdown('<div class="section-header">R2 Score Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        r2_vals = [results[n]["R2"] for n in names]
        bars = ax.bar(names, r2_vals, color=["#FF6B6B", "#FF8E53", "#FFC947", "#55A868"][:len(names)],
                       edgecolor="none", width=0.5, zorder=3)
        for bar, val in zip(bars, r2_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f"{val:.4f}",
                    ha="center", va="bottom", color="#c0c6d0", fontsize=10, fontweight="bold")
        ax.set_ylabel("R2 Score"); ax.set_ylim(0, 1.1)
        ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
        ax.tick_params(colors="#8892a4"); ax.yaxis.label.set_color("#8892a4")
        for spine in ax.spines.values(): spine.set_color("#2a2f3e")
        ax.grid(axis="y", color="#2a2f3e", linewidth=0.5, zorder=0)
        st.pyplot(fig); plt.close(fig)

    st.success(f"**Best Model: {best_name}** — MAE: {results[best_name]['MAE']}, RMSE: {results[best_name]['RMSE']}, R2: {results[best_name]['R2']}")


# ---- VISUALIZATIONS PAGE -------------------------------------------------
elif page == "📈 Visualizations":
    st.markdown("""
    <div class="hero">
        <h1>📈 Visualizations</h1>
        <p>In-depth visual analysis of model performance and data patterns</p>
    </div>
    """, unsafe_allow_html=True)

    best_model = trained[best_name]
    y_pred = best_model.predict(X_test)

    tab1, tab2, tab3, tab4 = st.tabs(["Actual vs Predicted", "Residuals", "Feature Importance", "Correlation Heatmap"])

    with tab1:
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.scatter(y_test, y_pred, alpha=0.3, s=12, color="#FF6B6B", edgecolors="none")
        lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]
        ax.plot(lims, lims, "--", color="#FFC947", linewidth=1.5, label="Perfect prediction")
        ax.set_xlabel("Actual (min)"); ax.set_ylabel("Predicted (min)")
        ax.set_title(f"Actual vs Predicted - {best_name}", color="#fff", fontweight="bold")
        ax.legend(facecolor="#1a1f2e", edgecolor="#2a2f3e", labelcolor="#c0c6d0")
        ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
        ax.tick_params(colors="#8892a4"); ax.xaxis.label.set_color("#8892a4"); ax.yaxis.label.set_color("#8892a4")
        for spine in ax.spines.values(): spine.set_color("#2a2f3e")
        st.pyplot(fig); plt.close(fig)

    with tab2:
        residuals = y_test - y_pred
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(residuals, kde=True, bins=50, color="#FF8E53", ax=ax, edgecolor="none", alpha=0.7)
        ax.axvline(0, color="#FFC947", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Residual (Actual - Predicted)"); ax.set_ylabel("Count")
        ax.set_title(f"Residual Distribution - {best_name}", color="#fff", fontweight="bold")
        ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
        ax.tick_params(colors="#8892a4"); ax.xaxis.label.set_color("#8892a4"); ax.yaxis.label.set_color("#8892a4")
        for spine in ax.spines.values(): spine.set_color("#2a2f3e")
        st.pyplot(fig); plt.close(fig)

    with tab3:
        if hasattr(best_model, "feature_importances_"):
            importance = best_model.feature_importances_
            idx = np.argsort(importance)
            fig, ax = plt.subplots(figsize=(9, 6))
            colors_vi = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(idx)))
            ax.barh([feature_cols[i] for i in idx], importance[idx], color=colors_vi, edgecolor="none", height=0.6)
            ax.set_xlabel("Importance"); ax.set_title(f"Feature Importances - {best_name}", color="#fff", fontweight="bold")
            ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
            ax.tick_params(colors="#8892a4"); ax.xaxis.label.set_color("#8892a4")
            for spine in ax.spines.values(): spine.set_color("#2a2f3e")
            st.pyplot(fig); plt.close(fig)
        else:
            st.info("Feature importances not available for this model type.")

    with tab4:
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = processed_df.corr(numeric_only=True)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5,
                    ax=ax, square=True, cbar_kws={"shrink": 0.8},
                    annot_kws={"size": 8, "color": "#fff"})
        ax.set_title("Feature Correlation Heatmap", color="#fff", fontweight="bold")
        ax.tick_params(colors="#8892a4")
        fig.patch.set_facecolor("#0E1117")
        st.pyplot(fig); plt.close(fig)


# ---- SHAP EXPLAINABILITY PAGE ---------------------------------------------
elif page == "🧠 SHAP Explainability":
    st.markdown("""
    <div class="hero">
        <h1>🧠 SHAP Explainability</h1>
        <p>Understand WHY the model makes each prediction using SHapley Additive exPlanations</p>
    </div>
    """, unsafe_allow_html=True)

    if not HAS_SHAP:
        st.error("SHAP is not installed. Run `pip install shap` to enable this feature.")
    else:
        best_model = trained[best_name]

        # Compute SHAP values (cached)
        @st.cache_resource(show_spinner=False)
        def compute_shap_values():
            explainer = shap.TreeExplainer(best_model)
            sv = explainer(X_test)
            return explainer, sv

        with st.spinner("Computing SHAP values (this may take a moment)..."):
            explainer, shap_values = compute_shap_values()

        tab1, tab2, tab3 = st.tabs(["Global Feature Impact", "Individual Prediction", "Feature Dependence"])

        # -- Tab 1: Global summary --
        with tab1:
            st.markdown('<div class="section-header">Mean SHAP Feature Importance</div>', unsafe_allow_html=True)
            st.caption("Shows the average impact of each feature on model output magnitude.")
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.bar(shap_values, max_display=14, show=False, ax=ax)
            ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
            ax.tick_params(colors="#8892a4"); ax.xaxis.label.set_color("#8892a4")
            ax.set_title("Mean |SHAP Value| (Feature Importance)", color="#fff", fontweight="bold")
            for spine in ax.spines.values(): spine.set_color("#2a2f3e")
            st.pyplot(fig); plt.close(fig)

            st.markdown('<div class="section-header">Beeswarm Plot</div>', unsafe_allow_html=True)
            st.caption("Each dot is a data point. Color = feature value (red=high, blue=low). X-axis = SHAP impact on prediction.")
            fig, ax = plt.subplots(figsize=(10, 7))
            shap.plots.beeswarm(shap_values, max_display=14, show=False)
            fig = plt.gcf()
            fig.patch.set_facecolor("#0E1117")
            for a in fig.axes:
                a.set_facecolor("#0E1117")
                a.tick_params(colors="#8892a4")
                a.xaxis.label.set_color("#8892a4")
                for spine in a.spines.values(): spine.set_color("#2a2f3e")
            st.pyplot(fig); plt.close("all")

        # -- Tab 2: Individual prediction explanation --
        with tab2:
            st.markdown('<div class="section-header">Explain a Single Prediction</div>', unsafe_allow_html=True)
            st.caption("See exactly which features pushed the prediction up or down for a specific delivery.")

            sample_idx = st.slider("Select test sample index", 0, len(X_test) - 1, 0)

            col1, col2 = st.columns([2, 1])
            with col2:
                actual = y_test.iloc[sample_idx]
                predicted = best_model.predict(X_test.iloc[[sample_idx]])[0]
                st.markdown(f"""<div class="metric-card">
                    <div class="label">Actual Time</div>
                    <div class="value">{actual:.1f}</div>
                    <div class="sub">minutes</div>
                </div>""", unsafe_allow_html=True)
                st.markdown("")
                st.markdown(f"""<div class="metric-card" style="border:2px solid #FF6B6B;">
                    <div class="label">Predicted Time</div>
                    <div class="value">{predicted:.1f}</div>
                    <div class="sub">minutes</div>
                </div>""", unsafe_allow_html=True)
                st.markdown("")
                st.markdown(f"""<div class="metric-card">
                    <div class="label">Error</div>
                    <div class="value">{abs(actual - predicted):.1f}</div>
                    <div class="sub">minutes</div>
                </div>""", unsafe_allow_html=True)

            with col1:
                fig, ax = plt.subplots(figsize=(9, 6))
                shap.plots.waterfall(shap_values[sample_idx], max_display=14, show=False)
                fig = plt.gcf()
                fig.patch.set_facecolor("#0E1117")
                for a in fig.axes:
                    a.set_facecolor("#0E1117")
                    a.tick_params(colors="#8892a4")
                    for spine in a.spines.values(): spine.set_color("#2a2f3e")
                st.pyplot(fig); plt.close("all")

            # Show the feature values for this sample
            st.markdown('<div class="section-header">Feature Values for This Sample</div>', unsafe_allow_html=True)
            sample_features = X_test.iloc[sample_idx].to_frame().T
            st.dataframe(sample_features, use_container_width=True, hide_index=True)

        # -- Tab 3: Feature dependence --
        with tab3:
            st.markdown('<div class="section-header">Feature Dependence Plot</div>', unsafe_allow_html=True)
            st.caption("Shows how a single feature's value affects the SHAP value (prediction impact). Color shows interaction with the most dependent feature.")

            selected_feature = st.selectbox("Select feature", feature_cols, index=feature_cols.index("distance_km") if "distance_km" in feature_cols else 0)
            feat_idx = feature_cols.index(selected_feature)

            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.scatter(shap_values[:, feat_idx], color=shap_values, show=False, ax=ax)
            ax.set_facecolor("#0E1117"); fig.patch.set_facecolor("#0E1117")
            ax.tick_params(colors="#8892a4")
            ax.xaxis.label.set_color("#8892a4"); ax.yaxis.label.set_color("#8892a4")
            ax.set_title(f"SHAP Dependence: {selected_feature}", color="#fff", fontweight="bold")
            for spine in ax.spines.values(): spine.set_color("#2a2f3e")
            st.pyplot(fig); plt.close(fig)

            st.markdown(f"""
            <div style="background:#1a1f2e; border-radius:12px; padding:1.5rem; margin-top:1rem; border:1px solid rgba(255,255,255,0.05);">
                <h4 style="color:#FF6B6B; margin-top:0;">What is SHAP?</h4>
                <p style="color:#c0c6d0; line-height:1.8;">
                    <b>SHAP (SHapley Additive exPlanations)</b> uses game theory to explain model predictions.
                    Each feature gets a SHAP value showing how much it pushed the prediction up or down from the average.
                    This makes complex ML models <b>transparent and interpretable</b> - critical for real-world deployment.
                </p>
            </div>
            """, unsafe_allow_html=True)


# ---- DATASET EXPLORER PAGE -----------------------------------------------
elif page == "🗂 Dataset Explorer":
    st.markdown("""
    <div class="hero">
        <h1>🗂 Dataset Explorer</h1>
        <p>Browse, filter, and understand the underlying data</p>
    </div>
    """, unsafe_allow_html=True)

    raw_df = load_raw_data()

    # Filters
    st.markdown('<div class="section-header">Filters</div>', unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        sel_weather = st.multiselect("Weather", raw_df["weather_conditions"].unique(), default=raw_df["weather_conditions"].unique())
    with fc2:
        sel_traffic = st.multiselect("Traffic", raw_df["road_traffic_density"].unique(), default=raw_df["road_traffic_density"].unique())
    with fc3:
        time_range = st.slider("Delivery Time Range (min)", float(raw_df["time_taken_min"].min()), float(raw_df["time_taken_min"].max()),
                               (float(raw_df["time_taken_min"].min()), float(raw_df["time_taken_min"].max())))

    filtered = raw_df[
        (raw_df["weather_conditions"].isin(sel_weather)) &
        (raw_df["road_traffic_density"].isin(sel_traffic)) &
        (raw_df["time_taken_min"].between(time_range[0], time_range[1]))
    ]

    st.markdown(f'<div class="section-header">Results ({len(filtered):,} rows)</div>', unsafe_allow_html=True)
    st.dataframe(filtered, use_container_width=True, height=400)

    # Summary stats
    st.markdown('<div class="section-header">Summary Statistics</div>', unsafe_allow_html=True)
    st.dataframe(filtered.describe().round(2), use_container_width=True)
