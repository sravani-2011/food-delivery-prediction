"""
generate_dataset.py
====================
Generates a realistic synthetic dataset for food delivery delay prediction.
The output CSV (food_delivery_data.csv) contains ~10,000 rows with features
that influence delivery time such as distance, weather, traffic, and more.
"""

import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2

# ──────────────────────────── Configuration ────────────────────────────
NUM_ROWS = 10_000
RANDOM_SEED = 42
OUTPUT_FILE = "food_delivery_data.csv"

np.random.seed(RANDOM_SEED)


# ──────────────────────────── Helpers ──────────────────────────────────

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in km between two GPS points."""
    R = 6371  # Earth's radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def generate_delivery_time(row: pd.Series, distance_km: float) -> float:
    """
    Compute a realistic delivery time (minutes) from feature values.
    Base time is driven by distance; penalties are added for bad weather,
    heavy traffic, festivals, multiple deliveries, etc.
    """
    # Base time ~ 5 min prep + 2.5 min per km
    base = 5.0 + 2.5 * distance_km

    # Weather penalty
    weather_penalty = {
        "Sunny": 0, "Cloudy": 2, "Foggy": 5, "Rainy": 8, "Stormy": 14
    }
    base += weather_penalty.get(row["weather_conditions"], 0)

    # Traffic penalty
    traffic_penalty = {"Low": 0, "Medium": 5, "High": 12, "Jam": 22}
    base += traffic_penalty.get(row["road_traffic_density"], 0)

    # Vehicle speed factor (bicycle is slowest)
    vehicle_factor = {
        "Motorcycle": 1.0, "Scooter": 1.1,
        "Electric Scooter": 1.15, "Bicycle": 1.45,
    }
    base *= vehicle_factor.get(row["type_of_vehicle"], 1.0)

    # Multiple-delivery penalty: +6 min per extra delivery
    base += row["multiple_deliveries"] * 6

    # Festival penalty
    if row["festival"] == "Yes":
        base += 10

    # City factor
    city_factor = {"Metropolitian": 1.05, "Urban": 1.0, "Semi-Urban": 0.90}
    base *= city_factor.get(row["city"], 1.0)

    # Experienced / higher-rated riders are slightly faster
    base -= (row["delivery_person_ratings"] - 3.0) * 1.5

    # Vehicle condition bonus (better condition → slightly faster)
    base -= row["vehicle_condition"] * 0.8

    # Add Gaussian noise (±4 min)
    base += np.random.normal(0, 4)

    return round(max(base, 8.0), 1)  # minimum 8 min


# ──────────────────────────── Main Generator ───────────────────────────

def generate_dataset(n: int = NUM_ROWS) -> pd.DataFrame:
    """Create a DataFrame with *n* synthetic food-delivery records."""

    # ----- Categorical pools -----
    weather_options = ["Sunny", "Cloudy", "Rainy", "Stormy", "Foggy"]
    traffic_options = ["Low", "Medium", "High", "Jam"]
    order_types = ["Snack", "Meal", "Drinks", "Buffet"]
    vehicle_types = ["Motorcycle", "Scooter", "Electric Scooter", "Bicycle"]
    cities = ["Urban", "Semi-Urban", "Metropolitian"]
    festival_options = ["Yes", "No"]

    # ----- Generate columns -----
    data = {
        "order_id": np.arange(1, n + 1),
        "restaurant_latitude": np.round(np.random.uniform(12.8, 28.7, n), 6),
        "restaurant_longitude": np.round(np.random.uniform(75.0, 88.5, n), 6),
        "delivery_person_age": np.random.randint(18, 51, n),
        "delivery_person_ratings": np.round(np.random.uniform(1.0, 5.0, n), 1),
        "weather_conditions": np.random.choice(weather_options, n, p=[0.35, 0.25, 0.20, 0.08, 0.12]),
        "road_traffic_density": np.random.choice(traffic_options, n, p=[0.20, 0.35, 0.30, 0.15]),
        "vehicle_condition": np.random.randint(0, 4, n),
        "type_of_order": np.random.choice(order_types, n),
        "type_of_vehicle": np.random.choice(vehicle_types, n, p=[0.40, 0.30, 0.15, 0.15]),
        "multiple_deliveries": np.random.randint(0, 4, n),
        "festival": np.random.choice(festival_options, n, p=[0.10, 0.90]),
        "city": np.random.choice(cities, n, p=[0.35, 0.25, 0.40]),
    }

    df = pd.DataFrame(data)

    # Delivery location: offset from restaurant by 1-20 km randomly
    df["delivery_latitude"] = df["restaurant_latitude"] + np.random.uniform(-0.15, 0.15, n)
    df["delivery_longitude"] = df["restaurant_longitude"] + np.random.uniform(-0.15, 0.15, n)

    # Order date & time (random dates in 2024)
    random_dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(np.random.randint(0, 365, n), unit="D")
    df["order_date"] = random_dates.strftime("%d-%m-%Y")
    random_hours = np.random.randint(8, 23, n)
    random_minutes = np.random.randint(0, 60, n)
    df["order_time"] = [f"{h:02d}:{m:02d}" for h, m in zip(random_hours, random_minutes)]

    # ----- Compute target: delivery time in minutes -----
    distances = [
        haversine(row.restaurant_latitude, row.restaurant_longitude,
                  row.delivery_latitude, row.delivery_longitude)
        for _, row in df.iterrows()
    ]
    df["distance_km"] = np.round(distances, 2)
    df["time_taken_min"] = [
        generate_delivery_time(row, dist) for (_, row), dist in zip(df.iterrows(), distances)
    ]

    # Drop helper column before saving
    df.drop(columns=["distance_km"], inplace=True)

    return df


# ──────────────────────────── Entry Point ──────────────────────────────

if __name__ == "__main__":
    print(f"Generating {NUM_ROWS} synthetic delivery records ...")
    df = generate_dataset()
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"[OK] Saved to {OUTPUT_FILE}  ({len(df)} rows x {len(df.columns)} columns)")
    print(df.head())
