"""
inference.py - Lightweight runtime inference, geocoding, feature parity, and comps utilities.

Kept free of heavy training/plotting dependencies (matplotlib, xgboost, scikit-learn)
so app.py stays fast and lean in production.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


VALID_PROPERTY_TYPES = [
    "Apartment",
    "Single Family",
    "Condo",
    "Townhouse",
    "Multi-Family",
]

PROPERTY_TYPE_ORDER = [
    "Apartment",
    "Condo",
    "Townhouse",
    "Single Family",
    "Multi-Family",
]

_PROPERTY_TYPE_CANONICAL = {
    "apartment": "Apartment",
    "apt": "Apartment",
    "condo": "Condo",
    "condominium": "Condo",
    "single family": "Single Family",
    "single-family": "Single Family",
    "singlefamily": "Single Family",
    "multi family": "Multi-Family",
    "multi-family": "Multi-Family",
    "multifamily": "Multi-Family",
    "duplex": "Multi-Family",
    "duplex-triplex": "Multi-Family",
    "townhouse": "Townhouse",
    "townhome": "Townhouse",
}

BASE_FEATURE_COLS = ["Beds", "Baths", "SqFt", "Property Type", "Cluster_ID"]
ENGINEERED_FEATURE_COLS = [
    "Latitude",
    "Longitude",
    "Distance_To_Center",
    "Distance_To_Campus",
    "SqFt_Per_Bed",
    "Baths_Per_Bed",
]
MODEL_FEATURE_COLS = BASE_FEATURE_COLS + ENGINEERED_FEATURE_COLS
CAT_FEATURE_COLS = ["Property Type", "Cluster_ID"]

# Soft geographic comparable-property scoring weights (validated via LOO CV)
COMPS_GEO_WEIGHT = 60.0
COMPS_SAME_CLUSTER_BONUS = 10.0

# Polite Nominatim geocoding cache + rate limiter
_GEOCODE_CACHE: Dict[str, Tuple[float, float]] = {}
_GEOCODE_CACHE_MAX_SIZE = 2048
_GEOCODE_LOCK = threading.Lock()
_LAST_NOMINATIM_REQUEST = 0.0
_NOMINATIM_MIN_INTERVAL_SEC = 1.05


def normalize_property_type(value: Any) -> Optional[str]:
    """Normalize property type text to canonical values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if pd.isna(value):
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return _PROPERTY_TYPE_CANONICAL.get(cleaned.lower(), cleaned)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two coordinates in miles using the Haversine formula."""
    earth_radius_mi = 3959.0
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return earth_radius_mi * c


def haversine_distance_vec(
    lat1: float,
    lon1: float,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Vectorized Haversine distance in miles from one point to arrays of coordinates."""
    earth_radius_mi = 3959.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(np.asarray(lat2, dtype=float))
    lon2_rad = np.radians(np.asarray(lon2, dtype=float))

    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad

    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return earth_radius_mi * c


def add_engineered_features(
    df: pd.DataFrame,
    center_lat: Optional[float] = None,
    center_lon: Optional[float] = None,
    campus_lat: Optional[float] = None,
    campus_lon: Optional[float] = None,
) -> pd.DataFrame:
    """
    Add derived features shared identically by training and inference.

    Adds:
      - Distance_To_Center (miles from city center)
      - Distance_To_Campus (miles from local university/campus anchor; defaults to center if omitted)
      - SqFt_Per_Bed (SqFt / max(Beds, 1))
      - Baths_Per_Bed (Baths / max(Beds, 1))
    """
    out = df.copy()
    for col in ("Beds", "Baths", "SqFt", "Latitude", "Longitude"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "Beds" in out.columns and "SqFt" in out.columns:
        effective_beds = np.maximum(out["Beds"].fillna(1.0).to_numpy(dtype=float), 1.0)
        out["SqFt_Per_Bed"] = out["SqFt"].to_numpy(dtype=float) / effective_beds

    if "Beds" in out.columns and "Baths" in out.columns:
        effective_beds = np.maximum(out["Beds"].fillna(1.0).to_numpy(dtype=float), 1.0)
        out["Baths_Per_Bed"] = out["Baths"].to_numpy(dtype=float) / effective_beds

    if (
        center_lat is not None
        and center_lon is not None
        and "Latitude" in out.columns
        and "Longitude" in out.columns
    ):
        out["Distance_To_Center"] = haversine_distance_vec(
            center_lat,
            center_lon,
            out["Latitude"].to_numpy(dtype=float),
            out["Longitude"].to_numpy(dtype=float),
        )

    eff_campus_lat = campus_lat if campus_lat is not None else center_lat
    eff_campus_lon = campus_lon if campus_lon is not None else center_lon
    if (
        eff_campus_lat is not None
        and eff_campus_lon is not None
        and "Latitude" in out.columns
        and "Longitude" in out.columns
    ):
        out["Distance_To_Campus"] = haversine_distance_vec(
            eff_campus_lat,
            eff_campus_lon,
            out["Latitude"].to_numpy(dtype=float),
            out["Longitude"].to_numpy(dtype=float),
        )

    return out


def find_nearest_cluster(lat: float, lon: float, centroids: dict) -> int:
    """Find nearest cluster ID using Euclidean distance on lat/lon (matching K-Means)."""
    min_dist = float("inf")
    nearest_cluster = 0
    for cid, centroid in centroids.items():
        dist = (lat - centroid["latitude"]) ** 2 + (lon - centroid["longitude"]) ** 2
        if dist < min_dist:
            min_dist = dist
            nearest_cluster = int(cid)
    return nearest_cluster


def normalize_address(address: str) -> List[str]:
    """Generate address variations to improve geocoding match rate."""
    raw_clean = re.sub(r"\s+", " ", address).strip()
    variations: List[str] = [raw_clean]

    def add_variation(value: str) -> None:
        cleaned = re.sub(r"\s+", " ", value).strip().rstrip(",")
        if cleaned and cleaned not in variations:
            variations.append(cleaned)

    # If the user omitted the state and ZIP (e.g. "3249 may apple ct, ann arbor"),
    # add a ", MI" variant early since this app serves Michigan cities.
    has_state_or_zip = bool(
        re.search(r"\b(MI|Michigan|OH|Ohio|IN|Indiana)\b", raw_clean, flags=re.IGNORECASE)
        or re.search(r"\b\d{5}(-\d{4})?\b", raw_clean)
    )
    if not has_state_or_zip and raw_clean:
        add_variation(f"{raw_clean}, MI")

    abbreviations = {
        r"\bSt\b\.?": "Street",
        r"\bRd\b\.?": "Road",
        r"\bAve\b\.?": "Avenue",
        r"\bBlvd\b\.?": "Boulevard",
        r"\bDr\b\.?": "Drive",
        r"\bLn\b\.?": "Lane",
        r"\bCt\b\.?": "Court",
        r"\bPl\b\.?": "Place",
        r"\bCir\b\.?": "Circle",
        r"\bPkwy\b\.?": "Parkway",
        r"\bHwy\b\.?": "Highway",
        r"\bApt\b\.?\s*#?\w*": "",
        r"\bUnit\b\.?\s*#?\w*": "",
        r"\b#\w+": "",
    }
    state_abbrevs = {
        r"\bMI\b": "Michigan",
        r"\bOH\b": "Ohio",
        r"\bIN\b": "Indiana",
    }

    stripped = re.sub(r"[.,]", "", raw_clean).strip()
    tokens = re.split(r"\s+", stripped)
    suffixes = {
        "st", "street", "rd", "road", "ave", "avenue", "blvd", "boulevard",
        "dr", "drive", "ln", "lane", "ct", "court", "pl", "place",
        "cir", "circle", "pkwy", "parkway", "hwy", "highway",
    }
    for idx, token in enumerate(tokens):
        if token.lower() in suffixes and idx >= 3:
            merged = tokens[:]
            merged[idx - 2 : idx] = ["".join(tokens[idx - 2 : idx])]
            merged_str = " ".join(merged)
            add_variation(merged_str)
            if not has_state_or_zip:
                add_variation(f"{merged_str}, MI")
            break

    expanded = raw_clean
    for abbrev, full in abbreviations.items():
        expanded = re.sub(abbrev, full, expanded, flags=re.IGNORECASE)
    add_variation(expanded)
    if not has_state_or_zip:
        add_variation(f"{expanded}, MI")

    state_expanded = raw_clean
    for abbrev, full in state_abbrevs.items():
        state_expanded = re.sub(abbrev, full, state_expanded, flags=re.IGNORECASE)
    add_variation(state_expanded)

    both_expanded = expanded
    for abbrev, full in state_abbrevs.items():
        both_expanded = re.sub(abbrev, full, both_expanded, flags=re.IGNORECASE)
    add_variation(both_expanded)

    no_zip = re.sub(r"\b\d{5}(-\d{4})?\b", "", raw_clean).strip().rstrip(",")
    add_variation(no_zip)

    comma_pattern = (
        r"^\s*(.+?)\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,2})\s+"
        r"(MI|Michigan|OH|Ohio|IN|Indiana)\s*$"
    )
    for addr in list(variations):
        if "," in addr:
            continue
        match = re.match(comma_pattern, addr, flags=re.IGNORECASE)
        if match:
            street, city, state = match.groups()
            add_variation(f"{street}, {city}, {state}")
        with_state_comma = re.sub(
            r"\s+(MI|Michigan|OH|Ohio|IN|Indiana)\b",
            r", \1",
            addr,
            flags=re.IGNORECASE,
        )
        add_variation(with_state_comma)

    add_variation(re.sub(r"[.,]", "", raw_clean))

    no_suffix = re.sub(
        r"\b(St|Street|Rd|Road|Ave|Avenue|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|Pl|Place|Cir|Circle)\b\.?",
        "",
        raw_clean,
        flags=re.IGNORECASE,
    )
    add_variation(no_suffix)

    return variations


def clear_geocode_cache() -> None:
    """Clear the in-memory geocode cache (useful for testing)."""
    with _GEOCODE_LOCK:
        _GEOCODE_CACHE.clear()


def _wait_for_nominatim_slot() -> None:
    """Respect Nominatim's 1 request/second rate limit across concurrent callers."""
    global _LAST_NOMINATIM_REQUEST
    with _GEOCODE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_NOMINATIM_REQUEST
        if _LAST_NOMINATIM_REQUEST > 0 and elapsed < _NOMINATIM_MIN_INTERVAL_SEC:
            time.sleep(_NOMINATIM_MIN_INTERVAL_SEC - elapsed)
        _LAST_NOMINATIM_REQUEST = time.monotonic()


def _cache_geocode_result(cache_key: str, coords: Tuple[float, float]) -> None:
    with _GEOCODE_LOCK:
        if len(_GEOCODE_CACHE) >= _GEOCODE_CACHE_MAX_SIZE:
            _GEOCODE_CACHE.pop(next(iter(_GEOCODE_CACHE)))
        _GEOCODE_CACHE[cache_key] = coords


def _geocode_via_census(address: str) -> Optional[Tuple[float, float]]:
    """
    Fallback geocoder using the free US Census Bureau TIGER/Line Geocoder.
    Covers newer residential subdivisions and cul-de-sacs missing from OpenStreetMap.
    """
    params = urllib.parse.urlencode(
        {
            "address": address,
            "benchmark": "Public_AR_Current",
            "format": "json",
        }
    )
    url = f"https://geocoding.geo.census.gov/geocoder/locations/onelineaddress?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MichiganRentalPricePredictor/1.1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as response:
            payload = json.loads(response.read().decode())
        matches = (payload.get("result") or {}).get("addressMatches") or []
        if matches:
            coords = matches[0].get("coordinates") or {}
            if "y" in coords and "x" in coords:
                return float(coords["y"]), float(coords["x"])
    except Exception:
        return None
    return None


def geocode_address(address: str, use_cache: bool = True, max_attempts: int = 4) -> Tuple[float, float]:
    """
    Convert an address to (lat, lon) via Nominatim with US Census Geocoder fallback,
    caching, and polite rate limiting.

    Raises ValueError if the address cannot be geocoded.
    """
    cache_key = re.sub(r"\s+", " ", address.strip().lower())
    if use_cache:
        with _GEOCODE_LOCK:
            if cache_key in _GEOCODE_CACHE:
                return _GEOCODE_CACHE[cache_key]

    variations = normalize_address(address)

    # 1. Try Nominatim (OSM) on top variations
    for addr in variations[:max_attempts]:
        _wait_for_nominatim_slot()
        encoded_address = urllib.parse.quote(addr)
        url = f"https://nominatim.openstreetmap.org/search?q={encoded_address}&format=json&limit=1"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "MichiganRentalPricePredictor/1.1"},
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as response:
                data = json.loads(response.read().decode())
            if data:
                coords = (float(data[0]["lat"]), float(data[0]["lon"]))
                if use_cache:
                    _cache_geocode_result(cache_key, coords)
                return coords
        except Exception:
            continue

    # 2. Fallback to US Census Bureau Geocoder (prioritizing variants with state/ZIP)
    census_candidates = sorted(
        variations[:6],
        key=lambda v: (
            0
            if re.search(r"\b(MI|Michigan|OH|Ohio|IN|Indiana)\b|\b\d{5}\b", v, flags=re.IGNORECASE)
            else 1
        ),
    )
    for addr in census_candidates[:3]:
        coords = _geocode_via_census(addr)
        if coords is not None:
            if use_cache:
                _cache_geocode_result(cache_key, coords)
            return coords

    raise ValueError(f"Could not geocode address: {address}")


def load_saved_model(
    model_path: Optional[str] = None,
    city: Optional[str] = None,
) -> Tuple[CatBoostRegressor, dict]:
    """Load a saved CatBoost model and its companion metadata JSON."""
    if model_path is None and city is None:
        model_path = "rental_price_model.cbm"

    if city is not None:
        from city_config import CityConfig

        config = CityConfig(city)
        model_path = str(config.model_path)
        metadata_path = str(config.metadata_path)
    else:
        metadata_path = str(model_path).replace(".cbm", "_metadata.json")

    model = CatBoostRegressor()
    model.load_model(str(model_path))

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    return model, metadata


def compute_prediction_interval(
    prediction: float,
    metadata: Optional[dict],
    property_type: Optional[str] = None,
) -> Tuple[float, float]:
    """
    Compute (low, high) expected rent range.

    Uses multiplicative log-RMSE bands when the model was trained on log1p(price).
    Prefers property-type-calibrated log-RMSE (when available with sufficient samples)
    so SFHs and Apartments each receive honest uncertainty bands.
    """
    if metadata and metadata.get("target_transform") == "log1p":
        cv_rmse_log = None
        if property_type and isinstance(metadata.get("cv_metrics_by_type"), dict):
            canonical = normalize_property_type(property_type) or property_type
            type_stats = metadata["cv_metrics_by_type"].get(canonical)
            if isinstance(type_stats, dict):
                candidate = type_stats.get("cv_rmse_log")
                if isinstance(candidate, (int, float)) and candidate > 0:
                    cv_rmse_log = float(candidate)

        if cv_rmse_log is None:
            city_log = metadata.get("cv_rmse_log")
            if isinstance(city_log, (int, float)) and city_log > 0:
                cv_rmse_log = float(city_log)

        if cv_rmse_log is not None:
            log_pred = math.log1p(max(0.0, float(prediction)))
            low = max(0.0, math.expm1(max(0.0, log_pred - cv_rmse_log)))
            high = math.expm1(log_pred + cv_rmse_log)
            return low, high

    cv_rmse = metadata.get("cv_rmse", 242.0) if metadata else 242.0
    if not isinstance(cv_rmse, (int, float)):
        cv_rmse = 242.0
    return max(0.0, float(prediction) - float(cv_rmse)), float(prediction) + float(cv_rmse)


def predict_price(
    model: CatBoostRegressor,
    beds: int,
    baths: float,
    sqft: int,
    property_type: str,
    cluster_id: Optional[int] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    address: Optional[str] = None,
    metadata: Optional[dict] = None,
    extra_features: Optional[dict] = None,
    distance_from_center: Optional[float] = None,
    distance_from_campus: Optional[float] = None,
) -> float:
    """
    Make a single rental price prediction using a loaded CatBoost model.

    Maintains feature parity for both legacy 5-feature models and enriched
    geo/ratio/campus models by selecting columns dynamically from metadata['feature_names'].
    """
    if address is not None and (lat is None or lon is None):
        lat, lon = geocode_address(address)

    if cluster_id is None:
        if metadata is None or "cluster_centroids" not in metadata:
            raise ValueError("metadata with cluster_centroids required when not providing cluster_id")
        if lat is None or lon is None:
            raise ValueError("Must provide cluster_id, (lat, lon), or address")
        centroids = {int(k): v for k, v in metadata["cluster_centroids"].items()}
        cluster_id = find_nearest_cluster(lat, lon, centroids)

    if distance_from_center is None and lat is not None and lon is not None and metadata:
        city_center = metadata.get("city_center")
        if isinstance(city_center, dict) and "lat" in city_center and "lon" in city_center:
            distance_from_center = haversine_distance(
                lat, lon, float(city_center["lat"]), float(city_center["lon"])
            )

    if distance_from_campus is None and lat is not None and lon is not None and metadata:
        city_campus = metadata.get("city_campus") or metadata.get("city_center")
        if isinstance(city_campus, dict) and "lat" in city_campus and "lon" in city_campus:
            distance_from_campus = haversine_distance(
                lat, lon, float(city_campus["lat"]), float(city_campus["lon"])
            )

    effective_beds = max(float(beds), 1.0)
    canonical_type = normalize_property_type(property_type) or property_type

    row: Dict[str, Any] = {
        "Beds": beds,
        "Baths": baths,
        "SqFt": sqft,
        "Property Type": canonical_type,
        "Cluster_ID": str(cluster_id),
        "SqFt_Per_Bed": float(sqft) / effective_beds,
        "Baths_Per_Bed": float(baths) / effective_beds,
    }
    if lat is not None:
        row["Latitude"] = float(lat)
    if lon is not None:
        row["Longitude"] = float(lon)
    if distance_from_center is not None:
        row["Distance_To_Center"] = float(distance_from_center)
    if distance_from_campus is not None:
        row["Distance_To_Campus"] = float(distance_from_campus)
    if extra_features:
        row.update(extra_features)

    feature_names = metadata.get("feature_names") if metadata else None
    if feature_names:
        missing = [name for name in feature_names if name not in row]
        if missing:
            raise ValueError(f"Missing features for prediction: {missing}")
        X = pd.DataFrame([[row[name] for name in feature_names]], columns=feature_names)
    else:
        X = pd.DataFrame([[row[c] for c in BASE_FEATURE_COLS]], columns=BASE_FEATURE_COLS)

    pred = float(model.predict(X)[0])
    if metadata and metadata.get("target_transform") == "log1p":
        pred = float(np.expm1(pred))
        pred = max(pred, 0.0)
    return pred


def find_comparable_properties(
    lat: float,
    lon: float,
    beds: float,
    baths: float,
    sqft: float,
    cluster_id: int,
    comps_df: pd.DataFrame,
    n_comps: int = 5,
    property_type: Optional[str] = None,
    fallback_any_type: bool = True,
) -> List[dict]:
    """
    Find the N most similar comparable rentals using vectorized scoring.

    Matches within the same Property Type when available (falling back to all types
    only when fallback_any_type=True and no same-type listings exist).
    Prioritizes same neighborhood cluster, then similarity on beds, baths, sqft, and distance.
    """
    if comps_df is None or comps_df.empty:
        return []

    df = comps_df.copy()
    if property_type:
        target_type = normalize_property_type(property_type)
        if target_type and "Property Type" in df.columns:
            normalized_col = df["Property Type"].map(normalize_property_type)
            same_type = df[normalized_col == target_type]
            if not same_type.empty:
                df = same_type.copy()
            elif not fallback_any_type:
                return []

    if df.empty:
        return []

    same_cluster = (df["Cluster_ID"] == cluster_id).astype(float).to_numpy()
    beds_diff = np.abs(df["Beds"].to_numpy(dtype=float) - float(beds)) * 100.0
    baths_diff = np.abs(df["Baths"].to_numpy(dtype=float) - float(baths)) * 50.0
    sqft_diff = np.abs(df["SqFt"].to_numpy(dtype=float) - float(sqft)) / 10.0
    geo_dist = haversine_distance_vec(
        lat,
        lon,
        df["Latitude"].to_numpy(dtype=float),
        df["Longitude"].to_numpy(dtype=float),
    )

    df["geo_dist"] = geo_dist
    # Smooth geographic weighting with a mild same-cluster bonus avoids excluding
    # closer comparables sitting just across a K-Means cluster boundary.
    df["similarity"] = (
        beds_diff
        + baths_diff
        + sqft_diff
        + geo_dist * COMPS_GEO_WEIGHT
        - same_cluster * COMPS_SAME_CLUSTER_BONUS
    )

    df = df.sort_values("similarity", ascending=True)
    if "Address" in df.columns:
        df = df.drop_duplicates(subset=["Address"], keep="first")

    top_comps = df.head(n_comps)

    comps = []
    for _, row in top_comps.iterrows():
        comps.append(
            {
                "address": row.get("Address", "Unknown"),
                "price": int(round(float(row["Price"]))),
                "beds": int(round(float(row["Beds"]))),
                "baths": float(row["Baths"]),
                "sqft": int(round(float(row["SqFt"]))),
                "property_type": normalize_property_type(row.get("Property Type")),
                "neighborhood": row.get("Neighborhood", f"Cluster {row['Cluster_ID']}"),
                "distance_mi": round(float(row["geo_dist"]), 2),
            }
        )

    return comps
