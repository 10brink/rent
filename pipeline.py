"""
pipeline.py - The Big Red Button

Automates the complete data collection and model training workflow.
Run this every 2-3 months to refresh the model with current rental data.

Steps:
  1. Backup existing model to models/{city}/backups/
  2. Fetch fresh listings from RentCast API (or load latest raw snapshot via --from-local)
  3. Clean listings, normalize property types, cluster neighborhoods via K-Means, and name them
  4. Engineer shared geo/ratio features, run leakage-safe building-grouped CV + time split,
     precompute comps metrics, and save CatBoost model + metadata

Usage:
  python3 pipeline.py --city ypsilanti               # Full pipeline for Ypsilanti
  python3 pipeline.py --city ann_arbor --from-local  # Retrain from latest raw CSV (offline)
  python3 pipeline.py --dry-run --city ann_arbor     # Fetch/clean data only, don't train
  python3 pipeline.py --skip-backup --city ypsilanti # Don't backup previous model
  python3 pipeline.py --append --city ann_arbor      # Add new listings to existing data
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
import urllib.request
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import requests
from catboost import CatBoostRegressor
from dotenv import load_dotenv
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.model_selection import GroupKFold

from city_config import CityConfig
from evaluate_comps_knn import compute_comps_metrics_from_df
from inference import (
    CAT_FEATURE_COLS,
    MODEL_FEATURE_COLS,
    VALID_PROPERTY_TYPES,
    add_engineered_features,
    haversine_distance,
    normalize_property_type,
)
from rental_price_model import clean_outliers, compute_city_medians, impute_missing_values

load_dotenv(".env.local")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\.(utils\.extmath|cluster\._kmeans)")


def get_timestamp() -> str:
    """Return current timestamp in YYYYMMDD format."""
    return datetime.now().strftime("%Y%m%d")


def get_catboost_params(n_samples: int, cat_features: List[str], verbose: int = 0) -> dict:
    """Select CatBoost hyperparameters scaled to dataset size to prevent small-N overfitting."""
    if n_samples < 40:
        return {
            "iterations": 180,
            "learning_rate": 0.04,
            "depth": 3,
            "l2_leaf_reg": 12.0,
            "cat_features": cat_features,
            "random_state": 42,
            "verbose": verbose,
        }
    if n_samples < 300:
        return {
            "iterations": 250,
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 8.0,
            "cat_features": cat_features,
            "random_state": 42,
            "verbose": verbose,
        }
    return {
        "iterations": 500,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 4.0,
        "cat_features": cat_features,
        "random_state": 42,
        "verbose": verbose,
    }


def reverse_geocode(lat: float, lon: float) -> Optional[str]:
    """
    Reverse geocode coordinates to get neighborhood/suburb name via Nominatim (OSM).
    Returns the most specific locality name found.
    """
    url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}&format=json&zoom=14"
    req = urllib.request.Request(url, headers={"User-Agent": "MichiganRentalPricePredictor/1.1"})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode())
    except HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode(errors="replace")
        except Exception:
            body = ""
        raise RuntimeError(
            f"Nominatim HTTP {exc.code} for lat={lat}, lon={lon}. {body}".strip()
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            f"Nominatim request failed for lat={lat}, lon={lon}: {exc.reason}"
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(
            f"Failed to decode Nominatim response for lat={lat}, lon={lon}"
        ) from exc

    address = data.get("address", {})
    for key in ["neighbourhood", "suburb", "hamlet", "village", "town", "city_district"]:
        if key in address:
            return address[key]

    return address.get("city", address.get("county", "Unknown"))


def find_optimal_clusters(
    coords: np.ndarray,
    min_k: int = 3,
    max_k: int = 15,
    min_cluster_size: int = 3,
    verbose: bool = False,
) -> int:
    """
    Find optimal number of clusters using silhouette score while avoiding
    degenerate tiny clusters on datasets with >= 30 listings.
    """
    n_samples = len(coords)
    max_k = min(max_k, max(2, n_samples // 5))
    min_k = max(min_k, 2)

    if max_k < min_k:
        return min(min_k, max(2, n_samples // 2))

    scores = {}
    fallback_scores = {}
    for k in range(min_k, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(coords)
        _, counts = np.unique(labels, return_counts=True)
        score = float(silhouette_score(coords, labels))
        fallback_scores[k] = score
        if n_samples < 30 or int(counts.min()) >= min_cluster_size:
            scores[k] = score
        if verbose:
            print(f"    k={k}: silhouette={score:.3f} (min_cluster={int(counts.min())})")

    if scores:
        return max(scores, key=scores.get)
    return max(fallback_scores, key=fallback_scores.get)


def choose_cluster_count(coords: np.ndarray, config_k: int) -> int:
    """
    Choose a balanced neighborhood cluster count from unique building coordinates.

    Caps k by config_k and requires at least ~10 unique buildings per cluster
    so small cities (e.g., East Lansing) don't over-fragment while large cities
    (e.g., Ann Arbor, Detroit) retain neighborhood granularity.
    """
    uniq_coords = np.unique(np.round(coords, 5), axis=0)
    n_uniq = len(uniq_coords)
    if n_uniq < 6:
        return max(1, min(2, n_uniq))
    return max(3, min(int(config_k), max(3, n_uniq // 10)))


class KMeansClusterer(BaseEstimator, TransformerMixin):
    """Fit KMeans on unique building lat/lon in the training fold and assign Cluster_ID."""

    def __init__(
        self,
        n_clusters: int = 8,
        random_state: int = 42,
        n_init: int = 10,
        auto_detect: bool = True,
    ) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.auto_detect = auto_detect
        self.kmeans_ = None
        self.effective_n_clusters_ = 0

    def fit(self, X: pd.DataFrame, y=None):
        coords = X[["Latitude", "Longitude"]].copy()
        coords["Latitude"] = pd.to_numeric(coords["Latitude"], errors="coerce")
        coords["Longitude"] = pd.to_numeric(coords["Longitude"], errors="coerce")
        coords = coords.dropna()
        if len(coords) < 6:
            self.kmeans_ = None
            self.effective_n_clusters_ = 0
            return self

        uniq_coords = np.unique(np.round(coords.values, 5), axis=0)
        self.effective_n_clusters_ = choose_cluster_count(coords.values, self.n_clusters)
        self.kmeans_ = KMeans(
            n_clusters=self.effective_n_clusters_,
            random_state=self.random_state,
            n_init=self.n_init,
        )
        self.kmeans_.fit(uniq_coords)
        return self

    def transform(self, X: pd.DataFrame):
        X = X.copy()
        if self.kmeans_ is None:
            X["Cluster_ID"] = 0
            return X
        coords = X[["Latitude", "Longitude"]].copy()
        coords["Latitude"] = pd.to_numeric(coords["Latitude"], errors="coerce")
        coords["Longitude"] = pd.to_numeric(coords["Longitude"], errors="coerce")
        X["Cluster_ID"] = self.kmeans_.predict(coords.values)
        return X


def _load_existing_centroids(city_config: CityConfig) -> dict:
    """Load previously saved cluster centroids for name reuse if available."""
    if not city_config.metadata_path.exists():
        return {}
    try:
        with open(city_config.metadata_path, "r") as f:
            meta = json.load(f)
        return meta.get("cluster_centroids") or {}
    except Exception:
        return {}


def _directional_name(lat: float, lon: float, city_config: CityConfig, used_names: set) -> str:
    """Generate a unique directional fallback name relative to city center."""
    lat_diff = lat - city_config.center_lat
    lon_diff = lon - city_config.center_lon

    if abs(lat_diff) > abs(lon_diff):
        direction = "North" if lat_diff > 0 else "South"
    else:
        direction = "East" if lon_diff > 0 else "West"

    dist = ((lat_diff ** 2) + (lon_diff ** 2)) ** 0.5
    if dist > 0.05:
        direction = f"Far {direction}"

    fallback_name = f"{direction} {city_config.display_name}"
    counter = 1
    unique_name = fallback_name
    while unique_name in used_names:
        counter += 1
        unique_name = f"{fallback_name} {counter}"
    return unique_name


def get_neighborhood_names(
    kmeans,
    df: pd.DataFrame,
    city_config: CityConfig,
    skip_geocode: bool = False,
) -> dict:
    """
    Get descriptive names for each cluster centroid.

    Reuses verified names from existing metadata centroids within 1.5 miles first
    (fast & offline-safe), then queries Nominatim unless skip_geocode=True, and
    gracefully falls back to directional names if Nominatim is unreachable.
    """
    centers = kmeans.cluster_centers_
    existing_centroids = _load_existing_centroids(city_config)
    cluster_names = {}
    used_names = set()

    print("Naming cluster centroids...")

    for cluster_id in range(len(centers)):
        lat, lon = float(centers[cluster_id][0]), float(centers[cluster_id][1])
        name = None

        # 1. Try matching nearest previously named centroid within 1.5 miles
        best_dist = 1.5
        for old_c in existing_centroids.values():
            old_name = old_c.get("name")
            if not old_name or old_name in used_names:
                continue
            if "latitude" in old_c and "longitude" in old_c:
                d = haversine_distance(lat, lon, float(old_c["latitude"]), float(old_c["longitude"]))
                if d < best_dist:
                    best_dist = d
                    name = old_name

        # 2. Fall back to Nominatim reverse geocoding if needed and allowed
        if name is None and not skip_geocode:
            try:
                candidate = reverse_geocode(lat, lon)
                if candidate and candidate not in used_names:
                    name = candidate
                time.sleep(1)
            except RuntimeError as exc:
                print(f"  Reverse geocode skipped for cluster {cluster_id}: {exc}")

        # 3. Directional fallback
        if not name or name in used_names:
            name = _directional_name(lat, lon, city_config, used_names)

        cluster_names[cluster_id] = name
        used_names.add(name)

    return cluster_names


def backup_model(city_config: CityConfig, skip_backup: bool = False) -> dict:
    """
    Backup existing model and metadata files to models/<city>/backups/.

    Returns dict with backup info or empty dict if no backup made.
    """
    if skip_backup:
        print("Skipping model backup (--skip-backup)")
        return {}

    model_path = city_config.model_path
    metadata_path = city_config.metadata_path

    if not model_path.exists():
        print("No existing model found, skipping backup")
        return {}

    timestamp = get_timestamp()
    backup_dir = city_config.backup_dir
    backup_dir.mkdir(parents=True, exist_ok=True)

    backup_model_path = backup_dir / f"rental_price_model_{timestamp}.cbm"
    backup_metadata_path = backup_dir / f"rental_price_model_metadata_{timestamp}.json"

    old_cv_rmse = None
    if metadata_path.exists():
        with open(metadata_path) as f:
            old_meta = json.load(f)
            old_cv_rmse = old_meta.get("cv_rmse")

    if backup_model_path.exists():
        print(f"Backup already exists for today: {backup_model_path}")
        return {
            "model": str(backup_model_path),
            "metadata": str(backup_metadata_path),
            "old_cv_rmse": old_cv_rmse,
        }

    print(f"Backing up model to {backup_model_path}")
    shutil.copy2(model_path, backup_model_path)

    if metadata_path.exists():
        shutil.copy2(metadata_path, backup_metadata_path)
        print(f"Backed up metadata to {backup_metadata_path}")

    return {
        "model": str(backup_model_path),
        "metadata": str(backup_metadata_path),
        "old_cv_rmse": old_cv_rmse,
    }


def load_latest_local_raw(city_config: CityConfig) -> Tuple[pd.DataFrame, dict]:
    """Load the most recent immutable raw snapshot from data/<city>/raw/."""
    raw_files = sorted(city_config.raw_data_dir.glob("rentals_raw_*.csv"))
    if not raw_files:
        raise FileNotFoundError(
            f"No raw CSV snapshots found in {city_config.raw_data_dir}. "
            "Run without --from-local to fetch from RentCast."
        )
    latest_path = raw_files[-1]
    print(f"Loading local raw snapshot: {latest_path}")
    df = pd.read_csv(latest_path)
    df = df.replace({"N/A": np.nan, "": np.nan})
    for col in ["Price", "Beds", "Baths", "SqFt", "Latitude", "Longitude", "Year Built"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    fetch_metadata = {
        "fetch_date": datetime.fromtimestamp(latest_path.stat().st_mtime).isoformat(),
        "source": str(latest_path),
        "city": city_config.display_name,
        "state": city_config.state,
        "total_listings": len(df),
        "pages_fetched": "local",
        "append_mode": False,
    }
    return df, fetch_metadata


def fetch_rentcast_data(city_config: CityConfig, max_pages: int = 10, append: bool = False) -> tuple:
    """
    Fetch rental listings from RentCast API with pagination and retry/backoff.

    Saves immutable timestamped snapshot to data/{city}/raw/ and returns (DataFrame, metadata).
    """
    api_key = os.getenv("RENTCAST_API_KEY")
    if not api_key:
        raise ValueError("RENTCAST_API_KEY environment variable not set")

    url = "https://api.rentcast.io/v1/listings/rental/long-term"
    headers = {"accept": "application/json", "X-Api-Key": api_key}

    city_config.ensure_directories()

    request_timeout = (5, 30)
    max_retries = 5
    backoff_base = 1.0
    backoff_max = 30.0
    retryable_statuses = {429, 500, 502, 503, 504}

    print(f"\nFetching listings from RentCast API for {city_config.display_name}, {city_config.state}...")
    print(f"  Max pages: {max_pages} (up to {max_pages * 500} listings)")

    all_listings = []
    pages_fetched = 0

    for page in range(1, max_pages + 1):
        params = {
            "city": city_config.display_name,
            "state": city_config.state,
            "status": "Active",
            "limit": 500,
            "offset": (page - 1) * 500,
        }

        attempt = 0
        while True:
            try:
                response = requests.get(url, headers=headers, params=params, timeout=request_timeout)
                if response.status_code in retryable_statuses:
                    raise requests.exceptions.HTTPError(
                        f"Retryable HTTP {response.status_code}",
                        response=response,
                    )
                response.raise_for_status()
                break
            except requests.exceptions.HTTPError as e:
                status_code = e.response.status_code if e.response is not None else None
                if status_code not in retryable_statuses:
                    raise
                attempt += 1
                if attempt > max_retries:
                    raise RuntimeError(
                        f"RentCast request failed for page {page} after {max_retries} retries "
                        f"(last status: {status_code})"
                    ) from e
                retry_after = None
                if status_code == 429 and e.response is not None:
                    header_value = e.response.headers.get("Retry-After")
                    if header_value:
                        try:
                            retry_after = int(header_value)
                        except ValueError:
                            retry_after = None
                sleep_seconds = (
                    retry_after
                    if retry_after is not None
                    else min(backoff_base * (2 ** (attempt - 1)), backoff_max)
                ) + random.random()
                print(
                    f"  Page {page}: HTTP {status_code}, retrying in {sleep_seconds:.1f}s "
                    f"(attempt {attempt}/{max_retries})"
                )
                time.sleep(sleep_seconds)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                attempt += 1
                if attempt > max_retries:
                    raise RuntimeError(
                        f"RentCast request failed for page {page} after {max_retries} retries "
                        f"({e.__class__.__name__})"
                    ) from e
                sleep_seconds = min(backoff_base * (2 ** (attempt - 1)), backoff_max) + random.random()
                print(
                    f"  Page {page}: {e.__class__.__name__}, retrying in {sleep_seconds:.1f}s "
                    f"(attempt {attempt}/{max_retries})"
                )
                time.sleep(sleep_seconds)

        data = response.json()
        listings = data if isinstance(data, list) else data.get("listings", [])

        if not listings:
            print(f"  Page {page}: No more listings")
            break

        all_listings.extend(listings)
        pages_fetched = page
        print(f"  Page {page}: {len(listings)} listings (total: {len(all_listings)})")

        if len(listings) < 500:
            break

    if not all_listings:
        raise ValueError(f"No listings found from RentCast API for {city_config.display_name}")

    print(f"Found {len(all_listings)} total listings across {pages_fetched} pages")

    def _norm_part(value) -> str:
        if pd.isna(value):
            return ""
        return str(value).strip().lower()

    def _dedupe_key_from_row(row: pd.Series) -> str:
        listing_id = row.get("Listing ID")
        if listing_id is not None and not pd.isna(listing_id) and str(listing_id).strip() != "":
            return f"id:{str(listing_id).strip().lower()}"

        parts = [
            _norm_part(row.get("Address")),
            _norm_part(row.get("Address 2")),
            _norm_part(row.get("City")),
            _norm_part(row.get("State")),
            _norm_part(row.get("Zip")),
        ]
        if not any(parts):
            parts = [_norm_part(row.get("Formatted Address"))]
        return "addr:" + "|".join(parts)

    processed_data = []
    for item in all_listings:
        listing_id = item.get("id") or item.get("listingId") or item.get("listing_id")
        address_line2 = (
            item.get("addressLine2")
            or item.get("unit")
            or item.get("unitNumber")
            or item.get("apartment")
        )
        processed_data.append(
            {
                "Listing ID": listing_id,
                "Address": item.get("addressLine1", "N/A"),
                "Address 2": address_line2,
                "City": item.get("city") or item.get("addressCity") or city_config.display_name,
                "State": item.get("state") or item.get("addressState") or city_config.state,
                "Zip": item.get("zipCode") or item.get("postalCode") or item.get("zip"),
                "Formatted Address": item.get("formattedAddress"),
                "Listed Date": item.get("listedDate"),
                "Removed Date": item.get("removedDate"),
                "Created Date": item.get("createdDate"),
                "Last Seen Date": item.get("lastSeenDate"),
                "Days On Market": item.get("daysOnMarket"),
                "Days Old": item.get("daysOld"),
                "Price": item.get("price", "N/A"),
                "Beds": item.get("bedrooms", "N/A"),
                "Baths": item.get("bathrooms", "N/A"),
                "SqFt": item.get("squareFootage", "N/A"),
                "Latitude": item.get("latitude", "N/A"),
                "Longitude": item.get("longitude", "N/A"),
                "Property Type": item.get("propertyType", "N/A"),
                "Year Built": item.get("yearBuilt", "N/A"),
                "Amenities": ", ".join(item.get("features", [])) or "N/A",
            }
        )

    df = pd.DataFrame(processed_data)
    df = df.replace({"N/A": np.nan, "": np.nan})
    for col in ["Price", "Beds", "Baths", "SqFt", "Latitude", "Longitude", "Year Built"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    timestamp = get_timestamp()
    timestamped_path = city_config.raw_data_dir / f"rentals_raw_{timestamp}.csv"
    df.to_csv(timestamped_path, index=False)
    print(f"Saved timestamped data to {timestamped_path}")

    if append and city_config.data_path.exists():
        existing_df = pd.read_csv(city_config.data_path)
        existing_keys = set(existing_df.apply(_dedupe_key_from_row, axis=1))
        incoming_keys = df.apply(_dedupe_key_from_row, axis=1)
        new_rows = df[~incoming_keys.isin(existing_keys)]
        print(
            f"Append mode: {len(new_rows)} new listings "
            f"(skipping {len(df) - len(new_rows)} duplicates)"
        )
        df = pd.concat([existing_df, new_rows], ignore_index=True)
        for col in ["Price", "Beds", "Baths", "SqFt", "Latitude", "Longitude", "Year Built"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    fetch_metadata = {
        "fetch_date": datetime.now().isoformat(),
        "city": city_config.display_name,
        "state": city_config.state,
        "total_listings": len(df),
        "pages_fetched": pages_fetched,
        "append_mode": append,
    }
    return df, fetch_metadata


def clean_raw_listings(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """
    Standardize raw listings prior to clustering, CV, and training.

    - Coerces numeric columns & normalizes N/A strings
    - Deduplicates on Listing ID when present
    - Normalizes Property Type and drops non-residential types (e.g., Land, Manufactured)
    - Drops missing coordinates and non-positive/missing prices
    - Applies SqFt sanity filter via clean_outliers()
    """
    out = df.copy().replace({"N/A": np.nan, "": np.nan})
    for col in ["Price", "Beds", "Baths", "SqFt", "Latitude", "Longitude", "Year Built"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    initial_len = len(out)

    if "Listing ID" in out.columns:
        has_id = out["Listing ID"].notna() & (out["Listing ID"].astype(str).str.strip() != "")
        if has_id.any():
            deduped_ids = out[has_id].drop_duplicates(subset=["Listing ID"], keep="first")
            out = pd.concat([deduped_ids, out[~has_id]], ignore_index=True)

    if "Property Type" in out.columns:
        out["Property Type"] = out["Property Type"].map(normalize_property_type)
        before_type = len(out)
        out = out[out["Property Type"].isin(VALID_PROPERTY_TYPES)].copy()
        dropped_types = before_type - len(out)
        if dropped_types > 0 and verbose:
            print(f"Filtered out {dropped_types} non-residential property type rows")

    out = out.dropna(subset=["Latitude", "Longitude", "Price"]).copy()
    out = out[out["Price"] > 0].copy()
    out = clean_outliers(out, verbose=verbose).reset_index(drop=True)

    if verbose:
        print(f"Cleaned listings: {len(out)}/{initial_len} retained")
    return out


def add_clusters(
    df: pd.DataFrame,
    city_config: CityConfig,
    verbose: bool = False,
    skip_geocode: bool = False,
) -> tuple:
    """
    Clean listings, cluster into neighborhoods via K-Means, name clusters,
    impute missing Beds/Baths/SqFt with city medians, and save processed CSV.
    """
    df_clean = clean_raw_listings(df, verbose=verbose)

    print(
        f"\nClustering {len(df_clean)} cleaned records for {city_config.display_name} "
        f"(dropped {len(df) - len(df_clean)} invalid/non-residential rows)"
    )

    if len(df_clean) < 6:
        raise ValueError(f"Not enough data points ({len(df_clean)}) for clustering (need at least 6)")

    coords = df_clean[["Latitude", "Longitude"]].values
    uniq_coords = np.unique(np.round(coords, 5), axis=0)
    config_k = city_config.n_clusters
    n_clusters = choose_cluster_count(coords, config_k)
    print(
        f"Selected {n_clusters} clusters across {len(uniq_coords)} unique locations "
        f"(config hint: {config_k})"
    )

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(uniq_coords)
    df_clean["Cluster_ID"] = kmeans.predict(coords)

    neighborhood_names = get_neighborhood_names(
        kmeans, df_clean, city_config, skip_geocode=skip_geocode
    )
    df_clean["Neighborhood"] = df_clean["Cluster_ID"].apply(
        lambda x: neighborhood_names.get(x, f"Neighborhood {x + 1}")
    )

    city_medians = compute_city_medians(df_clean)
    if verbose:
        medians_display = ", ".join(
            f"{beds}:{sqft}" for beds, sqft in sorted(city_medians.items())
        )
        print(f"City medians (Beds->SqFt): {medians_display}")
    df_clean = impute_missing_values(df_clean, city_medians=city_medians, verbose=verbose)

    city_config.ensure_directories()
    df_clean.to_csv(city_config.data_path, index=False)
    print(f"Saved clustered data to {city_config.data_path}")

    print("\nCluster distribution:")
    for cluster_id, name in sorted(neighborhood_names.items()):
        count = int((df_clean["Cluster_ID"] == cluster_id).sum())
        print(f"  {name}: {count} listings")

    return df_clean, neighborhood_names


def compute_iqr_bounds_by_type(
    df: pd.DataFrame,
    multiplier: float = 1.5,
    min_group_size: int = 15,
) -> Dict[str, Tuple[float, float]]:
    """
    Compute IQR price bounds per Property Type (falling back to global IQR for rare types).

    Prevents apartment-dominated cities like Ann Arbor from clipping higher-rent
    Single Family Homes as outliers.
    """
    q1 = float(df["Price"].quantile(0.25))
    q3 = float(df["Price"].quantile(0.75))
    iqr = q3 - q1
    global_bounds = (q1 - multiplier * iqr, q3 + multiplier * iqr)
    bounds: Dict[str, Tuple[float, float]] = {"__global__": global_bounds}

    if "Property Type" in df.columns:
        for ptype, grp in df.groupby("Property Type"):
            if len(grp) >= min_group_size:
                p1 = float(grp["Price"].quantile(0.25))
                p3 = float(grp["Price"].quantile(0.75))
                piqr = p3 - p1
                bounds[str(ptype)] = (p1 - multiplier * piqr, p3 + multiplier * piqr)
            else:
                bounds[str(ptype)] = global_bounds
    return bounds


def apply_iqr_bounds_mask(df: pd.DataFrame, bounds: Dict[str, Tuple[float, float]]) -> pd.Series:
    """Return boolean mask of rows within per-property-type IQR bounds."""
    g_lo, g_hi = bounds["__global__"]
    if "Property Type" not in df.columns:
        return (df["Price"] >= g_lo) & (df["Price"] <= g_hi)
    lo = df["Property Type"].map(lambda pt: bounds.get(str(pt), (g_lo, g_hi))[0])
    hi = df["Property Type"].map(lambda pt: bounds.get(str(pt), (g_lo, g_hi))[1])
    return (df["Price"] >= lo) & (df["Price"] <= hi)


def remove_outliers_iqr(
    X: pd.DataFrame,
    y: pd.Series,
    multiplier: float = 1.5,
    by_property_type: bool = True,
) -> tuple:
    """Remove price outliers using per-property-type IQR bounds when Property Type is present."""
    if by_property_type and "Property Type" in X.columns:
        tmp = pd.DataFrame({"Price": y.values, "Property Type": X["Property Type"].values}, index=X.index)
        bounds = compute_iqr_bounds_by_type(tmp, multiplier=multiplier)
        mask = apply_iqr_bounds_mask(tmp, bounds)
        lower_bound, upper_bound = bounds["__global__"]
    else:
        Q1 = y.quantile(0.25)
        Q3 = y.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = float(Q1 - multiplier * IQR)
        upper_bound = float(Q3 + multiplier * IQR)
        mask = (y >= lower_bound) & (y <= upper_bound)
        bounds = {"__global__": (lower_bound, upper_bound)}

    n_removed = int((~mask).sum())
    stats = {
        "n_original": int(len(y)),
        "n_removed": n_removed,
        "n_remaining": int(mask.sum()),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "bounds_by_type": {k: [float(v[0]), float(v[1])] for k, v in bounds.items()},
    }

    return X[mask].reset_index(drop=True), y[mask].reset_index(drop=True), stats


def compute_cluster_centroids(df: pd.DataFrame, neighborhood_names: Optional[dict] = None) -> dict:
    """Compute cluster centroids from the processed dataset, including neighborhood names."""
    centroids = {}
    for cid in sorted(df["Cluster_ID"].unique()):
        subset = df[df["Cluster_ID"] == cid]
        cluster_id = int(cid)
        centroids[cluster_id] = {
            "latitude": float(subset["Latitude"].mean()),
            "longitude": float(subset["Longitude"].mean()),
            "count": int(len(subset)),
            "name": (
                neighborhood_names.get(cluster_id, f"Neighborhood {cluster_id + 1}")
                if neighborhood_names
                else f"Neighborhood {cluster_id + 1}"
            ),
        }
    return centroids


def _building_groups(df: pd.DataFrame) -> pd.Series:
    """Create building-level grouping keys so sibling apartment units stay in one CV fold."""
    fallback = df["Latitude"].round(4).astype(str) + "," + df["Longitude"].round(4).astype(str)
    if "Address" in df.columns:
        addr = df["Address"].fillna("").astype(str).str.strip().str.lower()
        return pd.Series(np.where(addr != "", addr, fallback), index=df.index)
    return fallback


def _log_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    return float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))))


def _run_building_grouped_cv(
    df_clean: pd.DataFrame,
    city_config: CityConfig,
    feature_cols: List[str],
    cat_features: List[str],
) -> dict:
    """
    Run leakage-safe 5-fold GroupKFold CV grouped by building address.

    Inside each fold:
      1. Computes IQR outlier bounds on the training fold ONLY and trims training rows.
      2. Fits K-Means clustering and city-median imputation on the training fold ONLY.
      3. Engineers geo/ratio features identically on train and validation folds.
      4. Evaluates in one pass on both typical-market (within training IQR bounds)
         and full-range validation rows.
    """
    groups = _building_groups(df_clean)
    n_splits = min(5, int(groups.nunique()))
    if n_splits < 2:
        return {}

    gkf = GroupKFold(n_splits=n_splits)

    preds_in, trues_in, types_in = [], [], []
    preds_all, trues_all = [], []

    for train_idx, val_idx in gkf.split(df_clean, df_clean["Price"], groups=groups):
        tr_df = df_clean.iloc[train_idx].copy()
        va_df = df_clean.iloc[val_idx].copy()

        bounds = compute_iqr_bounds_by_type(tr_df, multiplier=1.5)
        tr_filtered = tr_df[apply_iqr_bounds_mask(tr_df, bounds)].copy()
        if len(tr_filtered) < 10:
            tr_filtered = tr_df

        clusterer = KMeansClusterer(n_clusters=city_config.n_clusters, random_state=42, n_init=10)
        clusterer.fit(tr_filtered)
        tr_filtered = clusterer.transform(tr_filtered)
        va_df = clusterer.transform(va_df)

        meds = compute_city_medians(tr_filtered)
        tr_filtered = impute_missing_values(tr_filtered, city_medians=meds)
        va_df = impute_missing_values(va_df, city_medians=meds)

        tr_filtered = add_engineered_features(
            tr_filtered,
            center_lat=city_config.center_lat,
            center_lon=city_config.center_lon,
            campus_lat=city_config.campus_lat,
            campus_lon=city_config.campus_lon,
        )
        va_df = add_engineered_features(
            va_df,
            center_lat=city_config.center_lat,
            center_lon=city_config.center_lon,
            campus_lat=city_config.campus_lat,
            campus_lon=city_config.campus_lon,
        )

        tr_filtered["Cluster_ID"] = tr_filtered["Cluster_ID"].astype(str)
        va_df["Cluster_ID"] = va_df["Cluster_ID"].astype(str)

        params = get_catboost_params(len(tr_filtered), cat_features, verbose=0)
        fold_model = CatBoostRegressor(**params)
        fold_model.fit(tr_filtered[feature_cols], np.log1p(tr_filtered["Price"]))

        va_preds = np.maximum(np.expm1(fold_model.predict(va_df[feature_cols])), 0.0)
        va_true = va_df["Price"].to_numpy(dtype=float)

        preds_all.extend(va_preds.tolist())
        trues_all.extend(va_true.tolist())

        in_mask = apply_iqr_bounds_mask(va_df, bounds).to_numpy(dtype=bool)
        if np.any(in_mask):
            preds_in.extend(va_preds[in_mask].tolist())
            trues_in.extend(va_true[in_mask].tolist())
            if "Property Type" in va_df.columns:
                types_in.extend(va_df["Property Type"].astype(str).to_numpy()[in_mask].tolist())

    y_all = np.asarray(trues_all, dtype=float)
    p_all = np.asarray(preds_all, dtype=float)
    y_in = np.asarray(trues_in if trues_in else trues_all, dtype=float)
    p_in = np.asarray(preds_in if preds_in else preds_all, dtype=float)

    metrics_by_type = {}
    if types_in and len(types_in) == len(y_in):
        t_arr = np.asarray(types_in)
        for ptype in sorted(set(types_in)):
            pmask = t_arr == ptype
            if int(pmask.sum()) >= 10:
                metrics_by_type[ptype] = {
                    "n": int(pmask.sum()),
                    "cv_rmse": float(np.sqrt(mean_squared_error(y_in[pmask], p_in[pmask]))),
                    "cv_mae": float(mean_absolute_error(y_in[pmask], p_in[pmask])),
                    "cv_rmse_log": _log_rmse(y_in[pmask], p_in[pmask]),
                }

    return {
        "cv_strategy": f"GroupKFold({n_splits}, by=building, iqr=by_property_type)",
        "cv_rmse": float(np.sqrt(mean_squared_error(y_in, p_in))),
        "cv_rmse_log": _log_rmse(y_in, p_in),
        "cv_mae": float(mean_absolute_error(y_in, p_in)),
        "cv_rmse_all": float(np.sqrt(mean_squared_error(y_all, p_all))),
        "cv_rmse_log_all": _log_rmse(y_all, p_all),
        "cv_metrics_by_type": metrics_by_type,
        "cv_n_typical": int(len(y_in)),
        "cv_n_total": int(len(y_all)),
    }


def _run_time_split_eval(
    df_clean: pd.DataFrame,
    city_config: CityConfig,
    feature_cols: List[str],
    cat_features: List[str],
) -> dict:
    """Chronological 80/20 Listed Date holdout using the same leakage-safe fold steps."""
    if "Listed Date" not in df_clean.columns:
        return {}

    df_time = df_clean.copy()
    df_time["Listed Date"] = pd.to_datetime(df_time["Listed Date"], errors="coerce", utc=True)
    df_time = df_time.dropna(subset=["Listed Date"]).sort_values("Listed Date").reset_index(drop=True)
    if len(df_time) < 20:
        return {}

    split_idx = int(len(df_time) * 0.8)
    if not (0 < split_idx < len(df_time)):
        return {}

    split_date = df_time["Listed Date"].iloc[split_idx]
    tr_df = df_time.iloc[:split_idx].copy()
    va_df = df_time.iloc[split_idx:].copy()

    bounds = compute_iqr_bounds_by_type(tr_df, multiplier=1.5)
    tr_filtered = tr_df[apply_iqr_bounds_mask(tr_df, bounds)].copy()
    if len(tr_filtered) < 10:
        tr_filtered = tr_df

    clusterer = KMeansClusterer(n_clusters=city_config.n_clusters, random_state=42, n_init=10)
    clusterer.fit(tr_filtered)
    tr_filtered = clusterer.transform(tr_filtered)
    va_df = clusterer.transform(va_df)

    meds = compute_city_medians(tr_filtered)
    tr_filtered = impute_missing_values(tr_filtered, city_medians=meds)
    va_df = impute_missing_values(va_df, city_medians=meds)

    tr_filtered = add_engineered_features(
        tr_filtered,
        center_lat=city_config.center_lat,
        center_lon=city_config.center_lon,
        campus_lat=city_config.campus_lat,
        campus_lon=city_config.campus_lon,
    )
    va_df = add_engineered_features(
        va_df,
        center_lat=city_config.center_lat,
        center_lon=city_config.center_lon,
        campus_lat=city_config.campus_lat,
        campus_lon=city_config.campus_lon,
    )

    tr_filtered["Cluster_ID"] = tr_filtered["Cluster_ID"].astype(str)
    va_df["Cluster_ID"] = va_df["Cluster_ID"].astype(str)

    params = get_catboost_params(len(tr_filtered), cat_features, verbose=0)
    time_model = CatBoostRegressor(**params)
    time_model.fit(tr_filtered[feature_cols], np.log1p(tr_filtered["Price"]))

    va_preds = np.maximum(np.expm1(time_model.predict(va_df[feature_cols])), 0.0)
    va_true = va_df["Price"].to_numpy(dtype=float)

    in_mask = apply_iqr_bounds_mask(va_df, bounds).to_numpy(dtype=bool)
    y_in = va_true[in_mask] if np.any(in_mask) else va_true
    p_in = va_preds[in_mask] if np.any(in_mask) else va_preds

    return {
        "time_rmse": float(np.sqrt(mean_squared_error(y_in, p_in))),
        "time_rmse_log": _log_rmse(y_in, p_in),
        "time_rmse_all": float(np.sqrt(mean_squared_error(va_true, va_preds))),
        "time_split_date": split_date.isoformat(),
    }


def train_and_save_model(
    df: pd.DataFrame,
    city_config: CityConfig,
    neighborhood_names: Optional[dict] = None,
    dry_run: bool = False,
    df_for_cv: Optional[pd.DataFrame] = None,
    verbose: bool = False,
) -> dict:
    """Train CatBoost model with engineered features, run GroupKFold CV, and save artifacts."""
    print(f"\nPreparing training data for {city_config.display_name}...")

    def _fmt_price(value: float) -> str:
        return "N/A" if pd.isna(value) else f"${value:,.0f}"

    def _skip_training(reason: str, outlier_stats: dict, sample_count: int) -> dict:
        print(f"[SKIP] {reason}")
        return {
            "n_samples": sample_count,
            "n_outliers_removed": outlier_stats["n_removed"],
            "cv_rmse": None,
            "dry_run": dry_run,
            "skipped_training": True,
            "skip_reason": reason,
        }

    df_feat = add_engineered_features(
        df,
        center_lat=city_config.center_lat,
        center_lon=city_config.center_lon,
        campus_lat=city_config.campus_lat,
        campus_lon=city_config.campus_lon,
    )
    available_cols = [col for col in MODEL_FEATURE_COLS if col in df_feat.columns]

    X = df_feat[available_cols].copy()
    y_raw = df_feat["Price"].copy()

    if "Cluster_ID" in X.columns:
        X["Cluster_ID"] = X["Cluster_ID"].astype(str)

    X, y_raw, outlier_stats = remove_outliers_iqr(X, y_raw)
    print(f"Removed {outlier_stats['n_removed']} price outliers (kept {outlier_stats['n_remaining']})")
    print(
        f"Price bounds: {_fmt_price(outlier_stats['lower_bound'])} - "
        f"{_fmt_price(outlier_stats['upper_bound'])}"
    )

    n_remaining = int(outlier_stats["n_remaining"])
    min_training_samples = 15
    if n_remaining == 0 or y_raw.isna().all():
        return _skip_training("no valid prices remain after outlier removal", outlier_stats, n_remaining)
    if n_remaining < min_training_samples:
        return _skip_training(
            f"only {n_remaining} samples after outlier removal (min {min_training_samples})",
            outlier_stats,
            n_remaining,
        )

    cat_features = [f for f in CAT_FEATURE_COLS if f in X.columns]
    cb_params = get_catboost_params(len(X), cat_features, verbose=100 if verbose else 0)

    print("\nTraining CatBoost model...")
    print(f"  Features ({len(X.columns)}): {list(X.columns)}")
    print(f"  Samples: {len(X)}")
    print(f"  Price range: {_fmt_price(y_raw.min())} - {_fmt_price(y_raw.max())}")
    print(
        f"  Hyperparameters: depth={cb_params['depth']}, iterations={cb_params['iterations']}, "
        f"lr={cb_params['learning_rate']}, l2={cb_params['l2_leaf_reg']}"
    )
    print("  Target transform: log1p(price)")

    if dry_run:
        print("\n[DRY RUN] Skipping model training and saving")
        return {
            "n_samples": len(X),
            "n_outliers_removed": outlier_stats["n_removed"],
            "cv_rmse": None,
            "dry_run": True,
        }

    model = CatBoostRegressor(**cb_params)
    model.fit(X, np.log1p(y_raw))

    # Leakage-safe building-grouped CV on cleaned raw listings
    print("\nRunning building-grouped 5-fold cross-validation (leakage-safe)...")
    df_cv_clean = clean_raw_listings(df_for_cv if df_for_cv is not None else df, verbose=False)
    cv_stats = _run_building_grouped_cv(df_cv_clean, city_config, available_cols, cat_features)
    cv_rmse = cv_stats.get("cv_rmse")
    cv_rmse_log = cv_stats.get("cv_rmse_log")
    if cv_rmse is not None:
        print(
            f"  Typical-market CV RMSE: ${cv_rmse:,.2f} | MAE: ${cv_stats['cv_mae']:,.2f} | "
            f"Log RMSE: {cv_rmse_log:.3f} (all-rows RMSE: ${cv_stats['cv_rmse_all']:,.2f})"
        )

    # Chronological holdout split
    time_stats = _run_time_split_eval(df_cv_clean, city_config, available_cols, cat_features)
    if time_stats.get("time_rmse") is not None:
        print(
            f"  Time-split RMSE: ${time_stats['time_rmse']:,.2f} | "
            f"Log RMSE: {time_stats['time_rmse_log']:.3f} (cutoff: {time_stats['time_split_date'][:10]})"
        )

    # Precompute leave-one-out comps metrics for instant /methodology rendering
    print("Precomputing comparable-properties metrics (k=5)...")
    comps_metrics = compute_comps_metrics_from_df(df, k=5, property_type_filter=True, min_comps=1)
    if comps_metrics:
        print(
            f"  Comps LOO RMSE: ${comps_metrics['rmse']:,.2f} | "
            f"MAE: ${comps_metrics['mae']:,.2f} (n={comps_metrics['n_predictions']})"
        )

    centroids = compute_cluster_centroids(df, neighborhood_names)

    city_config.ensure_directories()
    model.save_model(str(city_config.model_path))
    print(f"\nModel saved to: {city_config.model_path}")

    metadata = {
        "feature_names": list(X.columns),
        "categorical_features": cat_features,
        "model_type": "CatBoostRegressor",
        "model_file": str(city_config.model_path),
        "hyperparameters": {
            "iterations": cb_params["iterations"],
            "learning_rate": cb_params["learning_rate"],
            "depth": cb_params["depth"],
            "l2_leaf_reg": cb_params["l2_leaf_reg"],
        },
        "cluster_centroids": centroids,
        "cv_strategy": cv_stats.get("cv_strategy"),
        "cv_rmse": cv_rmse,
        "cv_rmse_log": cv_rmse_log,
        "cv_mae": cv_stats.get("cv_mae"),
        "cv_rmse_all": cv_stats.get("cv_rmse_all"),
        "cv_rmse_log_all": cv_stats.get("cv_rmse_log_all"),
        "cv_metrics_by_type": cv_stats.get("cv_metrics_by_type", {}),
        "target_transform": "log1p",
        "time_rmse": time_stats.get("time_rmse"),
        "time_rmse_log": time_stats.get("time_rmse_log"),
        "time_rmse_all": time_stats.get("time_rmse_all"),
        "time_split_date": time_stats.get("time_split_date"),
        "comps_metrics": comps_metrics,
        "training_date": get_timestamp(),
        "n_samples": int(len(X)),
        "n_outliers_removed": int(outlier_stats["n_removed"]),
        "city": city_config.slug,
        "city_display_name": city_config.display_name,
        "city_state": city_config.state,
        "city_center": {
            "lat": city_config.center_lat,
            "lon": city_config.center_lon,
        },
        "city_campus": {
            "lat": city_config.campus_lat,
            "lon": city_config.campus_lon,
        },
        "city_radius_miles": city_config.radius_miles,
    }

    tmp_metadata_path = city_config.metadata_path.with_suffix(".json.tmp")
    with open(tmp_metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    os.replace(tmp_metadata_path, city_config.metadata_path)
    print(f"Metadata saved to: {city_config.metadata_path}")

    return {
        "n_samples": len(X),
        "n_outliers_removed": outlier_stats["n_removed"],
        "cv_rmse": cv_rmse,
        "cv_rmse_log": cv_rmse_log,
        "cv_mae": cv_stats.get("cv_mae"),
        "dry_run": False,
    }


def print_summary(
    city_config: CityConfig,
    backup_info: dict,
    fetch_count: int,
    cluster_count: int,
    training_stats: dict,
    fetch_metadata: Optional[dict] = None,
) -> None:
    """Print pipeline execution summary."""
    print("\n" + "=" * 60)
    print(f"PIPELINE SUMMARY - {city_config.display_name}, {city_config.state}")
    print("=" * 60)

    print("\nData Collection:")
    print(f"  Records loaded: {fetch_count}")
    print(f"  Records clustered: {cluster_count}")
    if fetch_metadata:
        print(f"  Pages/Source: {fetch_metadata.get('source', fetch_metadata.get('pages_fetched', 'N/A'))}")
        print(f"  Data date: {fetch_metadata.get('fetch_date', 'N/A')}")

    print("\nModel Training:")
    print(f"  Training samples: {training_stats['n_samples']}")
    print(f"  Outliers removed: {training_stats['n_outliers_removed']}")

    if training_stats.get("skipped_training"):
        reason = training_stats.get("skip_reason", "insufficient data")
        print(f"  [SKIPPED - {reason}]")
    elif training_stats.get("dry_run"):
        print("  [DRY RUN - No model saved]")
    else:
        print(f"  New CV RMSE: ${training_stats['cv_rmse']:,.2f}")
        if training_stats.get("cv_rmse_log") is not None:
            print(f"  New Log CV RMSE: {training_stats['cv_rmse_log']:.3f}")

        if backup_info.get("old_cv_rmse") and training_stats.get("cv_rmse") is not None:
            old_rmse = backup_info["old_cv_rmse"]
            new_rmse = training_stats["cv_rmse"]
            diff = new_rmse - old_rmse
            direction = "worse" if diff > 0 else "better"
            print(f"  Old CV RMSE: ${old_rmse:,.2f}")
            print(f"  Change: ${abs(diff):,.2f} ({direction})")

        print(f"\n  Model saved: {city_config.model_path}")
        if backup_info.get("model"):
            print(f"  Backup saved: {backup_info['model']}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Rental Data Collection & Model Training Pipeline"
    )
    parser.add_argument(
        "--city",
        type=str,
        default="ypsilanti",
        help="City to process (e.g., ypsilanti, ann_arbor, detroit)",
    )
    parser.add_argument(
        "--from-local",
        action="store_true",
        help="Retrain from latest local raw snapshot in data/<city>/raw/ instead of calling RentCast API",
    )
    parser.add_argument(
        "--skip-geocode",
        action="store_true",
        help="Skip Nominatim reverse geocoding (reuse saved cluster names or directional fallback)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch/process data but do not train/save model",
    )
    parser.add_argument(
        "--skip-backup",
        action="store_true",
        help="Do not backup existing model",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append new listings to existing data instead of replacing",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show extra data quality and training logs",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=10,
        help="Maximum number of API pages to fetch (default: 10)",
    )
    parser.add_argument(
        "--list-cities",
        action="store_true",
        help="List all available cities and exit",
    )
    args = parser.parse_args()

    if args.list_cities:
        print("Available cities:")
        for slug in CityConfig.list_cities():
            config = CityConfig(slug)
            trained = " (trained)" if config.has_trained_model() else ""
            print(f"  {slug}: {config.display_name}, {config.state}{trained}")
        return

    try:
        city_config = CityConfig(args.city)
    except ValueError as e:
        print(f"Error: {e}")
        return

    print("=" * 60)
    print("RENTAL DATA COLLECTION & MODEL TRAINING PIPELINE")
    print(f"City: {city_config.display_name}, {city_config.state}")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\n[Step 1/4] Backing up existing model...")
    backup_info = backup_model(city_config, skip_backup=args.skip_backup)

    print("\n[Step 2/4] Loading raw rental listings...")
    if args.from_local:
        df_raw, fetch_metadata = load_latest_local_raw(city_config)
    else:
        df_raw, fetch_metadata = fetch_rentcast_data(
            city_config, max_pages=args.max_pages, append=args.append
        )
    fetch_count = len(df_raw)

    print("\n[Step 3/4] Cleaning data & clustering neighborhoods...")
    df_clustered, neighborhood_names = add_clusters(
        df_raw,
        city_config,
        verbose=args.verbose,
        skip_geocode=args.skip_geocode or args.from_local,
    )
    cluster_count = len(df_clustered)

    print("\n[Step 4/4] Training and evaluating model...")
    training_stats = train_and_save_model(
        df_clustered,
        city_config,
        neighborhood_names=neighborhood_names,
        dry_run=args.dry_run,
        df_for_cv=df_raw,
        verbose=args.verbose,
    )

    print_summary(
        city_config,
        backup_info,
        fetch_count,
        cluster_count,
        training_stats,
        fetch_metadata,
    )


if __name__ == "__main__":
    main()
