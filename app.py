"""
app.py - Flask API Server for Rental Price Predictions

The user-facing interface. Loads trained CatBoost models for each city on demand
and serves predictions via REST API. Auto-detects which city a given address is in.

Endpoints:
  GET  /            - Web form UI for manual predictions
  GET  /methodology - Model overview and per-city error metrics
  GET  /averages    - Average rents by city, property type, and bedrooms
  POST /api/predict - JSON API for programmatic access
  GET  /api/cities  - List available cities with trained models

Run with: python3 app.py (starts on port 5001)
"""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.middleware.proxy_fix import ProxyFix

from city_config import CityConfig
from evaluate_comps_knn import compute_comps_metrics
from inference import (
    PROPERTY_TYPE_ORDER,
    VALID_PROPERTY_TYPES,
    compute_prediction_interval,
    find_comparable_properties,
    find_nearest_cluster,
    geocode_address,
    haversine_distance,
    load_saved_model,
    normalize_property_type,
    predict_price,
)
from str_inference import (
    find_str_comparable_properties,
    list_upcoming_events,
    load_str_models,
    predict_str_annualized,
    predict_str_horizon,
)

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

DEFAULT_ALLOWED_ORIGINS = (
    "https://ntenbrink.com,https://www.ntenbrink.com,"
    "https://10brink.github.io,http://localhost:4321,http://127.0.0.1:4321"
)


def _get_allowed_origins() -> set[str]:
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return {origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()}


def _is_cors_path(path: str) -> bool:
    return path == "/health" or path.startswith("/api/")


def _resolve_cors_origin(origin: Optional[str]) -> Optional[str]:
    if not origin:
        return None
    allowed = _get_allowed_origins()
    normalized = origin.strip().rstrip("/")
    if "*" in allowed:
        return "*"
    if normalized in allowed:
        return normalized
    return None


@app.before_request
def handle_cors_preflight():
    if request.method == "OPTIONS" and _is_cors_path(request.path):
        return Response(status=204)


@app.after_request
def add_cors_headers(response):
    if _is_cors_path(request.path):
        allow_origin = _resolve_cors_origin(request.headers.get("Origin"))
        if allow_origin:
            response.headers["Access-Control-Allow-Origin"] = allow_origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers.add("Vary", "Origin")
    return response


@app.route("/health", methods=["GET"])
def health():
    """Lightweight health check endpoint for container and frontend status."""
    return jsonify(
        {
            "status": "ok",
            "cities": CityConfig.list_trained_cities(),
            "str_cities": CityConfig.list_trained_str_cities(),
        }
    )

# Cache for loaded models and data (loaded on first request for each city)
_model_cache = {}
_comps_cache = {}
_metadata_cache = {}
_comps_metrics_cache = {}
_avg_rents_cache = {}
_str_model_cache = {}
_str_metadata_cache = {}
_str_comps_cache = {}

POOLED_SFH_CITIES = {"east_lansing", "lansing"}
POOLED_SFH_MODEL_KEY = "__pooled_sfh_lansing_east_lansing"
POOLED_SFH_MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "pools"
    / "lansing_east_lansing_sfh"
    / "rental_price_model.cbm"
)

VALID_PREDICTION_MODES = ["auto", "model", "comps"]
DEFAULT_COMPS_K = 5
MIN_COMPS_K = 3
MAX_COMPS_K = 10


@app.route("/")
def index():
    display_order = ["Ann Arbor", "Brighton", "Ypsilanti", "Detroit", "East Lansing", "Lansing"]
    city_names = []
    for slug in CityConfig.list_trained_cities():
        config = CityConfig(slug)
        city_names.append(config.display_name)
    order_index = {name: idx for idx, name in enumerate(display_order)}
    city_names.sort(key=lambda name: (order_index.get(name, 999), name))
    return render_template("index.html", city_names=city_names)


@app.route("/methodology")
def methodology():
    comps_k = DEFAULT_COMPS_K
    cities = []
    for slug in CityConfig.list_trained_cities():
        config = CityConfig(slug)
        metadata = get_city_metadata(slug)
        cv_rmse = metadata.get("cv_rmse")
        cv_rmse_log = metadata.get("cv_rmse_log")
        cv_rmse_display = f"${cv_rmse:,.0f}" if isinstance(cv_rmse, (int, float)) else "n/a"
        cv_pct_display = (
            f"±{(math.exp(cv_rmse_log) - 1) * 100:.0f}%"
            if isinstance(cv_rmse_log, (int, float)) and cv_rmse_log > 0
            else None
        )
        comps_metrics = get_comps_metrics(slug, k=comps_k, metadata=metadata)
        comps_rmse = comps_metrics.get("rmse") if comps_metrics else None
        comps_n = comps_metrics.get("n_predictions") if comps_metrics else None
        comps_rmse_display = f"${comps_rmse:,.0f}" if isinstance(comps_rmse, (int, float)) else "n/a"
        cities.append(
            {
                "slug": slug,
                "name": config.display_name,
                "state": config.state,
                "model_type": metadata.get("model_type", "CatBoostRegressor"),
                "cv_rmse": cv_rmse,
                "cv_rmse_display": cv_rmse_display,
                "cv_pct_display": cv_pct_display,
                "n_samples": metadata.get("n_samples"),
                "comps_rmse_display": comps_rmse_display,
                "comps_n": comps_n,
                "target_transform": metadata.get("target_transform"),
            }
        )
    cities.sort(key=lambda c: c["name"])

    str_cities = []
    for slug in CityConfig.list_trained_str_cities():
        config = CityConfig(slug)
        try:
            with open(config.str_metadata_path, "r") as f:
                smeta = json.load(f)
        except Exception:
            continue
        vm = smeta.get("validation_metrics") or {}
        ds = smeta.get("data_source", "calibrated_synthetic")
        source_badge = (
            "Real AirROI Data"
            if ds == "airroi_api"
            else (
                "Real AirROI Market & Comps"
                if ds == "airroi_market_calibrated"
                else ("External CSV" if ds == "external_csv" else "Calibrated Synthetic")
            )
        )
        str_cities.append(
            {
                "slug": slug,
                "name": config.display_name,
                "state": config.state,
                "data_source": ds,
                "source_badge": source_badge,
                "n_listings": smeta.get("n_listings"),
                "n_rows": smeta.get("n_rows"),
                "p50_mape": vm.get("adr_p50_mape_pct"),
                "p50_mae": vm.get("adr_p50_mae"),
                "band_80_pct": round(vm["interval_80_coverage"] * 100, 1)
                if isinstance(vm.get("interval_80_coverage"), (int, float))
                else None,
                "occ_auc": vm.get("occ_roc_auc"),
                "training_date": smeta.get("training_date"),
            }
        )
    str_cities.sort(key=lambda c: (0 if c["data_source"].startswith("airroi") else 1, c["name"]))

    return render_template("methodology.html", cities=cities, str_cities=str_cities, comps_k=comps_k)


@app.route("/averages")
def averages():
    city_tables, updated_date = get_avg_rent_tables()
    return render_template("averages.html", city_tables=city_tables, updated_date=updated_date)


@app.route("/str")
def str_pricing_page():
    """Interactive Short-Term Rental (STR) dynamic pricing & occupancy UI."""
    display_order = ["Ann Arbor", "Brighton", "Ypsilanti", "Detroit", "East Lansing", "Lansing"]
    trained_slugs = CityConfig.list_trained_str_cities()
    city_names = [CityConfig(slug).display_name for slug in trained_slugs]
    order_index = {name: idx for idx, name in enumerate(display_order)}
    city_names.sort(key=lambda name: (order_index.get(name, 999), name))

    default_check_in = (date.today() + timedelta(days=14)).isoformat()
    featured_events = list_upcoming_events("ann_arbor", from_date=date(2026, 4, 1), limit=8)
    return render_template(
        "str.html",
        city_names=city_names,
        default_check_in=default_check_in,
        featured_events=featured_events,
    )


def get_city_str_models(city_slug: str) -> tuple:
    """Load and cache STR MultiQuantile ADR + Monotonic Occupancy models for a city."""
    if city_slug in _str_model_cache:
        adr_model, occ_model = _str_model_cache[city_slug]
        return adr_model, occ_model, _str_metadata_cache[city_slug]

    adr_model, occ_model, metadata = load_str_models(city_slug)
    _str_model_cache[city_slug] = (adr_model, occ_model)
    _str_metadata_cache[city_slug] = metadata
    return adr_model, occ_model, metadata


def get_city_str_comps(city_slug: str) -> pd.DataFrame:
    """Load and cache real AirROI STR listing comps for a city if available."""
    if city_slug in _str_comps_cache:
        return _str_comps_cache[city_slug]

    cfg = CityConfig(city_slug)
    if cfg.str_comps_path.exists():
        _str_comps_cache[city_slug] = pd.read_csv(cfg.str_comps_path)
    else:
        _str_comps_cache[city_slug] = pd.DataFrame()
    return _str_comps_cache[city_slug]


def validate_str_input(data: dict) -> tuple:
    """Validate input payload for POST /api/str/predict."""
    validated, error = validate_input(data)
    if error:
        return None, error

    errors = []

    check_in_raw = data.get("check_in_date")
    if check_in_raw is None or str(check_in_raw).strip() == "":
        validated["check_in_date"] = date.today() + timedelta(days=14)
    else:
        try:
            validated["check_in_date"] = date.fromisoformat(str(check_in_raw).strip())
        except ValueError:
            errors.append("check_in_date must be a valid YYYY-MM-DD date")

    horizon_raw = data.get("horizon_days", 30)
    try:
        horizon_days = int(horizon_raw)
        if horizon_days < 1 or horizon_days > 90:
            errors.append("horizon_days must be between 1 and 90")
        validated["horizon_days"] = horizon_days
    except (ValueError, TypeError):
        errors.append("horizon_days must be a valid integer")

    lead_raw = data.get("lead_time_days")
    if lead_raw is None or str(lead_raw).strip() == "":
        validated["lead_time_days"] = None
    else:
        try:
            lead_time_days = int(lead_raw)
            if lead_time_days < 0 or lead_time_days > 365:
                errors.append("lead_time_days must be between 0 and 365")
            validated["lead_time_days"] = lead_time_days
        except (ValueError, TypeError):
            errors.append("lead_time_days must be a valid integer")

    cost_raw = data.get("marginal_cost", 18.0)
    try:
        marginal_cost = float(cost_raw)
        if marginal_cost < 0 or marginal_cost > 300:
            errors.append("marginal_cost must be between 0 and 300")
        validated["marginal_cost"] = marginal_cost
    except (ValueError, TypeError):
        errors.append("marginal_cost must be a valid number")

    wf_raw = data.get("is_waterfront", False)
    if isinstance(wf_raw, bool):
        validated["is_waterfront"] = wf_raw
    elif isinstance(wf_raw, (int, float)):
        validated["is_waterfront"] = bool(wf_raw)
    elif isinstance(wf_raw, str):
        validated["is_waterfront"] = wf_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        validated["is_waterfront"] = False

    if errors:
        return None, "; ".join(errors)

    return validated, None


def get_city_model(city_slug: str) -> tuple:
    """
    Get model and metadata for a city, loading and caching if needed.

    Returns (model, metadata, comps_df) tuple.
    Raises ValueError if city has no trained model.
    """
    if city_slug in _model_cache:
        return _model_cache[city_slug], _metadata_cache[city_slug], _comps_cache[city_slug]

    config = CityConfig(city_slug)

    if not config.has_trained_model():
        raise ValueError(f"No trained model for {config.display_name}")

    model, metadata = load_saved_model(city=city_slug)
    _model_cache[city_slug] = model
    _metadata_cache[city_slug] = metadata

    if config.data_path.exists():
        _comps_cache[city_slug] = pd.read_csv(config.data_path)
    else:
        _comps_cache[city_slug] = pd.DataFrame()

    return model, metadata, _comps_cache[city_slug]


def get_city_metadata(city_slug: str) -> dict:
    """Load metadata JSON for a city without loading the full model."""
    if city_slug in _metadata_cache:
        return _metadata_cache[city_slug]

    config = CityConfig(city_slug)
    if not config.metadata_path.exists():
        raise ValueError(f"Missing metadata for {config.display_name}")

    with open(config.metadata_path, "r") as f:
        metadata = json.load(f)
    _metadata_cache[city_slug] = metadata
    return metadata


def get_comps_metrics(
    city_slug: str,
    k: int = DEFAULT_COMPS_K,
    metadata: Optional[dict] = None,
) -> Optional[dict]:
    """
    Retrieve precomputed comps-average CV metrics from metadata when available,
    falling back to fast vectorized leave-one-out computation if missing.
    """
    if metadata and isinstance(metadata.get("comps_metrics"), dict):
        precomputed = metadata["comps_metrics"]
        if precomputed.get("k", k) == k and "rmse" in precomputed:
            return precomputed

    cache_key = f"{city_slug}:{k}"
    if cache_key in _comps_metrics_cache:
        return _comps_metrics_cache[cache_key]
    try:
        metrics = compute_comps_metrics(city_slug, k=k, property_type_filter=True, min_comps=1)
    except Exception:
        metrics = None
    _comps_metrics_cache[cache_key] = metrics
    return metrics


def format_beds_value(beds: float) -> Optional[str]:
    """Format beds for display while keeping numeric grouping."""
    if beds is None or pd.isna(beds):
        return None
    if abs(beds - round(beds)) < 1e-6:
        return str(int(round(beds)))
    return f"{beds:g}"


def build_avg_rent_tables(rows: list) -> list:
    """Shape average-rent rows into per-city tables."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["city"], []).append(row)

    order_index = {name: idx for idx, name in enumerate(PROPERTY_TYPE_ORDER)}
    tables = []

    for city_name, city_rows in grouped.items():
        property_types = sorted(
            {row["property_type"] for row in city_rows},
            key=lambda name: (order_index.get(name, 999), name),
        )
        beds_map = {}
        for row in city_rows:
            label = row["beds"]
            value = row.get("_beds_sort")
            if value is None:
                try:
                    value = float(label)
                except (TypeError, ValueError):
                    continue
            beds_map.setdefault(label, value)

        bed_labels = [label for label, _ in sorted(beds_map.items(), key=lambda item: item[1])]

        cells = {}
        for row in city_rows:
            cells.setdefault(row["property_type"], {})[row["beds"]] = {
                "avg_price": row["avg_price"],
                "listings": row["listings"],
            }

        tables.append(
            {
                "city": city_name,
                "slug": city_rows[0].get("city_slug"),
                "property_types": property_types,
                "beds": bed_labels,
                "cells": cells,
            }
        )

    tables.sort(key=lambda item: item["city"])
    return tables


def get_avg_rent_rows() -> tuple:
    """Build table rows of average rents by city, property type, and beds."""
    mtimes = {}
    for slug in CityConfig.list_trained_cities():
        config = CityConfig(slug)
        mtimes[slug] = config.data_path.stat().st_mtime if config.data_path.exists() else None

    cache_key = json.dumps(mtimes, sort_keys=True)
    if _avg_rents_cache.get("key") == cache_key:
        return _avg_rents_cache["rows"], _avg_rents_cache.get("updated_date")

    rows = []
    latest_mtime = None

    for slug in CityConfig.list_trained_cities():
        config = CityConfig(slug)
        data_path = config.data_path
        if not data_path.exists():
            continue

        try:
            df = pd.read_csv(data_path, usecols=["Price", "Beds", "Property Type"])
        except ValueError:
            df = pd.read_csv(data_path)

        required_cols = {"Price", "Beds", "Property Type"}
        if not required_cols.issubset(df.columns):
            continue

        df = df[["Price", "Beds", "Property Type"]].copy()
        df = df.rename(
            columns={
                "Price": "price",
                "Beds": "beds",
                "Property Type": "property_type",
            }
        )

        if df["price"].dtype == object:
            df["price"] = df["price"].astype(str).str.replace(r"[$,]", "", regex=True)

        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df["beds"] = pd.to_numeric(df["beds"], errors="coerce")
        df["property_type"] = df["property_type"].map(normalize_property_type)

        df = df.dropna(subset=["price", "beds", "property_type"])
        df = df[(df["price"] > 0) & (df["beds"] >= 0) & (df["property_type"].isin(VALID_PROPERTY_TYPES))]

        if df.empty:
            continue

        grouped = (
            df.groupby(["property_type", "beds"])
            .agg(avg_price=("price", "mean"), listings=("price", "size"))
            .reset_index()
        )

        for row in grouped.itertuples(index=False):
            beds_value = float(row.beds)
            rows.append(
                {
                    "city": f"{config.display_name}, {config.state}",
                    "city_slug": slug,
                    "property_type": row.property_type,
                    "beds": format_beds_value(beds_value),
                    "avg_price": round(row.avg_price),
                    "listings": int(row.listings),
                    "_city_sort": config.display_name.lower(),
                    "_beds_sort": beds_value,
                }
            )

        file_mtime = data_path.stat().st_mtime
        latest_mtime = file_mtime if latest_mtime is None else max(latest_mtime, file_mtime)

    rows.sort(key=lambda r: (r["_city_sort"], r["property_type"], r["_beds_sort"]))
    for row in rows:
        row.pop("_city_sort", None)
        row.pop("_beds_sort", None)

    updated_date = (
        datetime.fromtimestamp(latest_mtime).strftime("%B %d, %Y") if latest_mtime else None
    )

    tables = build_avg_rent_tables(rows)

    _avg_rents_cache.update(
        {
            "key": cache_key,
            "rows": rows,
            "tables": tables,
            "updated_date": updated_date,
        }
    )
    return rows, updated_date


def get_avg_rent_tables() -> tuple:
    """Return per-city tables and updated date for average rents."""
    rows, updated_date = get_avg_rent_rows()
    tables = _avg_rents_cache.get("tables")
    if tables is None:
        tables = build_avg_rent_tables(rows)
        _avg_rents_cache["tables"] = tables
    return tables, updated_date


def get_pooled_sfh_model() -> tuple:
    """
    Load pooled Single Family model for Lansing + East Lansing.

    Returns (model, metadata) tuple.
    Raises ValueError if the pooled model is missing.
    """
    if POOLED_SFH_MODEL_KEY in _model_cache:
        return _model_cache[POOLED_SFH_MODEL_KEY], _metadata_cache[POOLED_SFH_MODEL_KEY]

    if not POOLED_SFH_MODEL_PATH.exists():
        raise ValueError(
            f"Pooled SFH model not found. Train it at {POOLED_SFH_MODEL_PATH}"
        )

    model, metadata = load_saved_model(model_path=str(POOLED_SFH_MODEL_PATH))
    _model_cache[POOLED_SFH_MODEL_KEY] = model
    _metadata_cache[POOLED_SFH_MODEL_KEY] = metadata
    return model, metadata


def detect_city(lat: float, lon: float) -> tuple:
    """
    Find nearest supported city based on coordinates.

    Returns (city_slug, CityConfig) for the nearest city within range.
    Raises ValueError if address is not within any supported city.
    """
    best_city = None
    best_config = None
    best_distance = float("inf")

    trained_cities = CityConfig.list_trained_cities()

    if not trained_cities:
        raise ValueError("No trained models available. Run pipeline.py to train a model first.")

    for city_slug in trained_cities:
        config = CityConfig(city_slug)
        distance = haversine_distance(lat, lon, config.center_lat, config.center_lon)

        if distance < config.radius_miles and distance < best_distance:
            best_city = city_slug
            best_config = config
            best_distance = distance

    if best_city is None:
        available = [f"{CityConfig(s).display_name}" for s in trained_cities]
        raise ValueError(
            f"Address is not within any supported city. "
            f"Available cities: {', '.join(available)}"
        )

    return best_city, best_config


def validate_input(data: dict) -> tuple:
    """
    Validate and sanitize input data.

    Returns (validated_data, error_message).
    If error_message is not None, validation failed.
    """
    errors = []
    validated = {}

    required_fields = ["address", "sqft", "beds", "baths", "property_type"]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return None, f"Missing required fields: {missing}"

    address = str(data.get("address", "")).strip()
    if not address:
        errors.append("Address cannot be empty")
    elif len(address) < 5:
        errors.append("Address is too short")
    validated["address"] = address

    try:
        beds = int(data["beds"])
        if beds < 0:
            errors.append("Beds cannot be negative")
        elif beds > 10:
            errors.append("Beds cannot exceed 10")
        validated["beds"] = beds
    except (ValueError, TypeError):
        errors.append("Beds must be a valid integer")

    try:
        baths = float(data["baths"])
        if baths < 0:
            errors.append("Baths cannot be negative")
        elif baths > 10:
            errors.append("Baths cannot exceed 10")
        validated["baths"] = baths
    except (ValueError, TypeError):
        errors.append("Baths must be a valid number")

    try:
        sqft = int(data["sqft"])
        if sqft < 100:
            errors.append("SqFt must be at least 100")
        elif sqft > 10000:
            errors.append("SqFt cannot exceed 10,000")
        validated["sqft"] = sqft
    except (ValueError, TypeError):
        errors.append("SqFt must be a valid integer")

    property_type = normalize_property_type(data.get("property_type"))
    if property_type not in VALID_PROPERTY_TYPES:
        errors.append(f"Invalid property_type. Must be one of: {VALID_PROPERTY_TYPES}")
    validated["property_type"] = property_type

    prediction_mode_raw = data.get("prediction_mode", "auto")
    prediction_mode = (
        "auto" if prediction_mode_raw is None else str(prediction_mode_raw).strip().lower()
    )
    if prediction_mode not in VALID_PREDICTION_MODES:
        errors.append(f"Invalid prediction_mode. Must be one of: {VALID_PREDICTION_MODES}")
    validated["prediction_mode"] = prediction_mode

    comps_k_raw = data.get("comps_k", DEFAULT_COMPS_K)
    try:
        comps_k = int(comps_k_raw)
        if comps_k < MIN_COMPS_K or comps_k > MAX_COMPS_K:
            errors.append(f"comps_k must be between {MIN_COMPS_K} and {MAX_COMPS_K}")
        validated["comps_k"] = comps_k
    except (ValueError, TypeError):
        errors.append("comps_k must be a valid integer")

    if errors:
        return None, "; ".join(errors)

    return validated, None


@app.route("/api/cities", methods=["GET"])
def api_cities():
    """List available cities with trained status."""
    cities = []
    for slug in CityConfig.list_cities():
        config = CityConfig(slug)
        cities.append(
            {
                "slug": slug,
                "name": config.display_name,
                "state": config.state,
                "trained": config.has_trained_model(),
                "str_trained": config.has_trained_str_model(),
            }
        )
    return jsonify({"cities": cities})


@app.route("/api/str/events", methods=["GET"])
def api_str_events():
    """List configured local demand spike events for a Michigan city."""
    city_slug = str(request.args.get("city", "ann_arbor")).strip().lower()
    from_date_raw = request.args.get("from_date")
    limit_raw = request.args.get("limit", "15")

    try:
        cfg = CityConfig(city_slug)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    from_date_obj = None
    if from_date_raw:
        try:
            from_date_obj = date.fromisoformat(from_date_raw)
        except ValueError:
            return jsonify({"error": "from_date must be YYYY-MM-DD"}), 400

    try:
        limit = max(1, min(int(limit_raw), 50))
    except ValueError:
        limit = 15

    events = list_upcoming_events(city_slug, from_date=from_date_obj, limit=limit)
    return jsonify(
        {
            "city": city_slug,
            "city_name": cfg.display_name,
            "state": cfg.state,
            "events": events,
        }
    )


def _sanitize_json(value):
    """Recursively replace NaN/Inf/pd.NA with None so JSON is strictly RFC 8259 valid."""
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if value is not None and not isinstance(value, (str, bytes, bool, int)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
    return value


@app.route("/api/str/predict", methods=["POST"])
def api_str_predict():
    """Predict optimal STR nightly pricing, ADR quantiles, occupancy, and LTR comparison."""
    data = request.get_json(silent=True)
    if not data or not isinstance(data, dict):
        return jsonify({"error": "Request body must be valid JSON"}), 400

    validated, error = validate_str_input(data)
    if error:
        return jsonify({"error": error}), 400

    try:
        lat, lon = geocode_address(validated["address"])
        city_slug, city_config = detect_city(lat, lon)

        # Predict LTR monthly baseline via existing city model
        city_model, city_metadata, comps_df = get_city_model(city_slug)
        distance_from_center = haversine_distance(
            lat, lon, city_config.center_lat, city_config.center_lon
        )
        distance_from_campus = haversine_distance(
            lat, lon, city_config.campus_lat, city_config.campus_lon
        )
        centroids = {int(k): v for k, v in city_metadata["cluster_centroids"].items()}
        cluster_id = find_nearest_cluster(lat, lon, centroids)
        neighborhood_name = centroids[cluster_id].get("name") or f"Cluster {cluster_id}"

        ltr_monthly = predict_price(
            model=city_model,
            beds=validated["beds"],
            baths=validated["baths"],
            sqft=validated["sqft"],
            property_type=validated["property_type"],
            cluster_id=cluster_id,
            lat=lat,
            lon=lon,
            distance_from_center=distance_from_center,
            distance_from_campus=distance_from_campus,
            metadata=city_metadata,
        )

        adr_model, occ_model, str_metadata = get_city_str_models(city_slug)
        str_comps_df = get_city_str_comps(city_slug)

        allow_weather_network = bool(data.get("fetch_weather", True))
        forecast = predict_str_horizon(
            city_config=city_config,
            adr_model=adr_model,
            occ_model=occ_model,
            str_metadata=str_metadata,
            lat=lat,
            lon=lon,
            beds=validated["beds"],
            baths=validated["baths"],
            sqft=validated["sqft"],
            property_type=validated["property_type"],
            cluster_id=cluster_id,
            ltr_monthly_baseline=ltr_monthly,
            start_date=validated["check_in_date"],
            horizon_days=validated["horizon_days"],
            lead_time_days=validated["lead_time_days"],
            marginal_cost_per_booked_night=validated["marginal_cost"],
            allow_weather_network=allow_weather_network,
            is_waterfront=validated["is_waterfront"],
        )

        annualized = predict_str_annualized(
            city_config=city_config,
            adr_model=adr_model,
            occ_model=occ_model,
            str_metadata=str_metadata,
            lat=lat,
            lon=lon,
            beds=validated["beds"],
            baths=validated["baths"],
            sqft=validated["sqft"],
            property_type=validated["property_type"],
            cluster_id=cluster_id,
            ltr_monthly_baseline=ltr_monthly,
            start_date=validated["check_in_date"],
            marginal_cost_per_booked_night=validated["marginal_cost"],
            is_waterfront=validated["is_waterfront"],
        )

        str_comps = find_str_comparable_properties(
            lat=lat,
            lon=lon,
            beds=validated["beds"],
            baths=validated["baths"],
            property_type=validated["property_type"],
            comps_df=str_comps_df,
            n_comps=5,
            is_waterfront=validated["is_waterfront"],
        )

        return jsonify(
            _sanitize_json(
                {
                    "city": city_slug,
                    "city_name": city_config.display_name,
                    "state": city_config.state,
                    "neighborhood": neighborhood_name,
                    "is_waterfront": validated["is_waterfront"],
                    "coordinates": {"lat": round(lat, 4), "lon": round(lon, 4)},
                    "distance_from_center_mi": round(distance_from_center, 2),
                    "distance_from_campus_mi": round(distance_from_campus, 2),
                    "data_source": str_metadata.get("data_source", "unknown"),
                    "validation_metrics": str_metadata.get("validation_metrics", {}),
                    "check_in_night": forecast["check_in_night"],
                    "horizon_days": forecast["horizon_days"],
                    "summary": forecast["summary"],
                    "annualized": annualized,
                    "comparable_str_listings": str_comps,
                    "calendar": forecast["calendar"],
                }
            )
        )

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"STR prediction failed: {str(exc)}"}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for rental price predictions."""
    data = request.get_json(silent=True)

    if not data or not isinstance(data, dict):
        return jsonify({"error": "Request body must be valid JSON"}), 400

    validated, error = validate_input(data)
    if error:
        return jsonify({"error": error}), 400

    try:
        lat, lon = geocode_address(validated["address"])
        city_slug, city_config = detect_city(lat, lon)
        city_model, city_metadata, comps_df = get_city_model(city_slug)

        prediction_mode = validated.get("prediction_mode", "auto")
        comps_k = validated.get("comps_k", DEFAULT_COMPS_K)

        use_comps_knn = prediction_mode == "comps" or (
            prediction_mode == "auto"
            and validated["property_type"] == "Single Family"
            and city_slug == "east_lansing"
        )

        use_pooled_sfh = (
            validated["property_type"] == "Single Family"
            and city_slug in POOLED_SFH_CITIES
            and not use_comps_knn
        )
        model = city_model
        model_metadata = city_metadata
        extra_features = None
        if use_pooled_sfh:
            try:
                model, model_metadata = get_pooled_sfh_model()
                extra_features = {"City_Slug": city_slug}
            except ValueError:
                model = city_model
                model_metadata = city_metadata
                extra_features = None

        distance_from_center = haversine_distance(
            lat, lon, city_config.center_lat, city_config.center_lon
        )
        distance_from_campus = haversine_distance(
            lat, lon, city_config.campus_lat, city_config.campus_lon
        )

        centroids = {int(k): v for k, v in city_metadata["cluster_centroids"].items()}
        cluster_id = find_nearest_cluster(lat, lon, centroids)

        if extra_features is not None and model_metadata.get("cluster_id_prefixed"):
            extra_features["Cluster_ID"] = f"{city_slug}:{cluster_id}"

        neighborhood_name = centroids[cluster_id].get("name")
        if not neighborhood_name:
            if not comps_df.empty:
                cluster_rows = comps_df[comps_df["Cluster_ID"] == cluster_id]
                if len(cluster_rows) > 0 and "Neighborhood" in cluster_rows.columns:
                    neighborhood_name = cluster_rows["Neighborhood"].iloc[0]
                else:
                    neighborhood_name = f"Cluster {cluster_id}"
            else:
                neighborhood_name = f"Cluster {cluster_id}"

        # Always match same property type when available; only fail if explicit comps mode has none
        comps = find_comparable_properties(
            lat=lat,
            lon=lon,
            beds=validated["beds"],
            baths=validated["baths"],
            sqft=validated["sqft"],
            cluster_id=cluster_id,
            comps_df=comps_df,
            n_comps=comps_k,
            property_type=validated["property_type"],
            fallback_any_type=(prediction_mode != "comps"),
        )

        comp_prices = [c["price"] for c in comps if isinstance(c.get("price"), (int, float))]
        comps_avg = None
        comps_low = None
        comps_high = None
        comps_count = 0
        if comp_prices:
            comps_count = len(comp_prices)
            comps_avg = sum(comp_prices) / comps_count
            comps_low = min(comp_prices)
            comps_high = max(comp_prices)
        elif prediction_mode == "comps":
            return (
                jsonify(
                    {
                        "error": "No comparable properties found for comps-average mode. Try model mode."
                    }
                ),
                400,
            )

        model_prediction = predict_price(
            model=model,
            beds=validated["beds"],
            baths=validated["baths"],
            sqft=validated["sqft"],
            property_type=validated["property_type"],
            cluster_id=cluster_id,
            lat=lat,
            lon=lon,
            distance_from_center=distance_from_center,
            distance_from_campus=distance_from_campus,
            metadata=model_metadata,
            extra_features=extra_features,
        )

        model_low, model_high = compute_prediction_interval(
            model_prediction,
            model_metadata,
            property_type=validated["property_type"],
        )

        comps_only_rule_applied = (
            prediction_mode == "auto"
            and validated["property_type"] == "Single Family"
            and city_slug == "east_lansing"
        )

        used_comps_average = use_comps_knn and comps_avg is not None
        primary_mode = "comps" if used_comps_average else "model"

        if primary_mode == "comps":
            predicted_price = comps_avg
            price_low = comps_low
            price_high = comps_high
        else:
            predicted_price = model_prediction
            price_low = model_low
            price_high = model_high

        prediction_order = ["model", "comps"]
        if comps_only_rule_applied and comps_avg is not None:
            prediction_order = ["comps", "model"]
        if comps_avg is None:
            prediction_order = [mode for mode in prediction_order if mode != "comps"]

        return jsonify(
            {
                "predicted_price": round(predicted_price),
                "price_range": {
                    "low": round(price_low),
                    "high": round(price_high),
                },
                "model_prediction": {
                    "price": round(model_prediction),
                    "price_range": {
                        "low": round(model_low),
                        "high": round(model_high),
                    },
                },
                "comps_prediction": None
                if comps_avg is None
                else {
                    "price": round(comps_avg),
                    "price_range": {
                        "low": round(comps_low),
                        "high": round(comps_high),
                    },
                    "count": comps_count,
                },
                "prediction_order": prediction_order,
                "city": city_slug,
                "city_name": city_config.display_name,
                "state": city_config.state,
                "comps_k": comps_k,
                "prediction_mode_requested": prediction_mode,
                "prediction_mode_used": primary_mode,
                "neighborhood": neighborhood_name,
                "coordinates": {
                    "lat": round(lat, 4),
                    "lon": round(lon, 4),
                },
                "distance_from_center_mi": round(distance_from_center, 2),
                "comparable_properties": comps,
            }
        )

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_mode, host="0.0.0.0", port=int(os.getenv("PORT", "5001")))
