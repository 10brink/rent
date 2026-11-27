#!/usr/bin/env python3
"""
Train a pooled Single Family model for Lansing + East Lansing.

Uses existing clustered data from data/<city>/rentals_with_stats.csv and
saves a pooled CatBoost model under models/pools/lansing_east_lansing_sfh/.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import GroupKFold, cross_validate

from city_config import CityConfig
from inference import add_engineered_features, normalize_property_type
from rental_price_model import remove_outliers_iqr


DEFAULT_CITIES = ["lansing", "east_lansing"]
DEFAULT_OUTPUT_DIR = Path("models/pools/lansing_east_lansing_sfh")
FEATURE_COLS = [
    "Beds",
    "Baths",
    "SqFt",
    "Property Type",
    "Cluster_ID",
    "City_Slug",
    "Latitude",
    "Longitude",
    "Distance_To_Center",
    "Distance_To_Campus",
    "SqFt_Per_Bed",
    "Baths_Per_Bed",
]
CAT_FEATURES = ["Property Type", "Cluster_ID", "City_Slug"]


def load_city_data(city_slug: str) -> pd.DataFrame:
    path = Path("data") / city_slug / "rentals_with_stats.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing processed data for {city_slug}: {path}")
    config = CityConfig(city_slug)
    df = pd.read_csv(path)
    df["City_Slug"] = city_slug
    df = add_engineered_features(
        df,
        center_lat=config.center_lat,
        center_lon=config.center_lon,
        campus_lat=config.campus_lat,
        campus_lon=config.campus_lon,
    )
    return df


def prepare_data(cities: List[str]) -> pd.DataFrame:
    frames = [load_city_data(city) for city in cities]
    df = pd.concat(frames, ignore_index=True)

    if "Property Type" not in df.columns:
        raise ValueError("Missing 'Property Type' column in input data")

    df["Property Type"] = df["Property Type"].map(normalize_property_type)
    df = df[df["Property Type"] == "Single Family"].copy()

    for col in ["Price", "Beds", "Baths", "SqFt", "Cluster_ID", "Latitude", "Longitude"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    required = [
        "Price",
        "Beds",
        "Baths",
        "SqFt",
        "Property Type",
        "Cluster_ID",
        "City_Slug",
        "Latitude",
        "Longitude",
        "Distance_To_Center",
        "Distance_To_Campus",
        "SqFt_Per_Bed",
        "Baths_Per_Bed",
    ]
    df = df.dropna(subset=required).copy()
    # Namespace Cluster_ID by city so cluster "0" in Lansing never collides with East Lansing
    df["Cluster_ID"] = df["City_Slug"].astype(str) + ":" + df["Cluster_ID"].astype(int).astype(str)
    return df


def _building_group_key(df: pd.DataFrame) -> pd.Series:
    if "Address" in df.columns:
        addr = df["Address"].fillna("").astype(str).str.strip().str.lower()
        fallback = df["Latitude"].round(4).astype(str) + "," + df["Longitude"].round(4).astype(str)
        return np.where(addr != "", df["City_Slug"].astype(str) + "|" + addr, fallback)
    return df["Latitude"].round(4).astype(str) + "," + df["Longitude"].round(4).astype(str)


def train_and_save(
    df: pd.DataFrame,
    output_dir: Path,
    cities: List[str],
    min_samples: int = 20,
    verbose: bool = False,
) -> None:
    if df.empty:
        raise ValueError("No data available after filtering to Single Family")

    groups_all = pd.Series(_building_group_key(df), index=df.index)
    X_raw = df[FEATURE_COLS].copy()
    X_raw["_group"] = groups_all
    y_raw = df["Price"].copy()

    X_clean, y, outlier_stats = remove_outliers_iqr(X_raw, y_raw)
    groups = X_clean.pop("_group")
    X = X_clean

    if len(X) < min_samples:
        raise ValueError(f"Only {len(X)} samples after outlier removal (min {min_samples})")

    cat_features = [c for c in CAT_FEATURES if c in X.columns]

    if verbose:
        counts = df.groupby("City_Slug").size().to_dict()
        print(f"City counts (SFH): {counts}")
        print(f"Samples after outlier removal: {len(X)}")
        print(f"Features: {list(X.columns)}")
        print(f"Categorical features: {cat_features}")

    y_log = np.log1p(y)
    model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=5,
        cat_features=cat_features,
        random_state=42,
        verbose=100 if verbose else 0,
    )
    model.fit(X, y_log)

    cv_rmse = None
    cv_rmse_log = None

    def _log_rmse(y_true, y_pred) -> float:
        y_pred = np.maximum(y_pred, 0)
        return float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))))

    n_unique_groups = int(groups.nunique())
    cv_folds = min(5, n_unique_groups)
    if cv_folds >= 2:
        reg = TransformedTargetRegressor(
            regressor=CatBoostRegressor(
                iterations=500,
                learning_rate=0.05,
                depth=5,
                cat_features=cat_features,
                random_state=42,
                verbose=0,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        splitter = GroupKFold(n_splits=cv_folds)
        cv_results = cross_validate(
            reg,
            X,
            y,
            cv=splitter.split(X, y, groups=groups),
            scoring={
                "neg_mse": "neg_mean_squared_error",
                "neg_log_rmse": make_scorer(_log_rmse, greater_is_better=False),
            },
        )
        cv_rmse = float(np.sqrt(-cv_results["test_neg_mse"]).mean())
        cv_rmse_log = float((-cv_results["test_neg_log_rmse"]).mean())
        print(f"Pooled SFH GroupKFold CV RMSE: ${cv_rmse:,.2f} (log RMSE: {cv_rmse_log:.3f})")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "rental_price_model.cbm"
    model.save_model(str(model_path))

    metadata = {
        "feature_names": list(X.columns),
        "categorical_features": cat_features,
        "cluster_id_prefixed": True,
        "model_type": "CatBoostRegressor",
        "model_file": str(model_path),
        "target_transform": "log1p",
        "cv_rmse": float(cv_rmse) if cv_rmse is not None else None,
        "cv_rmse_log": float(cv_rmse_log) if cv_rmse_log is not None else None,
        "training_date": datetime.now().isoformat(),
        "n_samples": int(len(X)),
        "n_outliers_removed": int(outlier_stats["n_removed"]),
        "pooled_cities": cities,
        "property_type_filter": "Single Family",
    }
    metadata_path = output_dir / "rental_price_model_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Model saved to: {model_path}")
    print(f"Metadata saved to: {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train pooled Single Family model for Lansing + East Lansing"
    )
    parser.add_argument(
        "--cities",
        type=str,
        default=",".join(DEFAULT_CITIES),
        help="Comma-separated list of city slugs to pool (default: lansing,east_lansing)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for pooled model files",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=20,
        help="Minimum samples required after outlier removal",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose training logs",
    )
    args = parser.parse_args()

    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    df = prepare_data(cities)
    train_and_save(
        df,
        Path(args.output_dir),
        cities,
        min_samples=args.min_samples,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
