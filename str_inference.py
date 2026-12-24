"""
str_inference.py - Lightweight runtime inference, Michigan event/weather features,
CatBoost MultiQuantile ADR prediction, monotonic occupancy curves, and RevPAN optimization.

Shared identically by training (str_pipeline.py) and serving (app.py) to guarantee
strict feature parity while staying free of heavy training/plotting dependencies.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from city_config import CityConfig
from inference import (
    find_nearest_cluster,
    haversine_distance,
    haversine_distance_vec,
    normalize_property_type,
)

EVENTS_CONFIG_PATH = Path(__file__).parent / "config" / "events_mi.json"

STR_QUANTILES = (0.1, 0.5, 0.9)

STR_ADR_FEATURE_COLS = [
    # Property & spatial features
    "Beds",
    "Baths",
    "SqFt",
    "Property Type",
    "Cluster_ID",
    "Latitude",
    "Longitude",
    "Distance_To_Center",
    "Distance_To_Campus",
    "SqFt_Per_Bed",
    "Baths_Per_Bed",
    "Is_Waterfront",
    "LTR_Monthly_Baseline",
    "LTR_Daily_Equiv",
    # Seasonality & calendar
    "Day_Of_Week",
    "Is_Weekend",
    "Month",
    "Day_Of_Year_Sin",
    "Day_Of_Year_Cos",
    "DOW_Sin",
    "DOW_Cos",
    "Is_Holiday_Weekend",
    # Booking window / lead time
    "Lead_Time_Days",
    "Log_Lead_Time",
    # Local demand spikes (U-M football, graduation, Art Fair, move-in, etc.)
    "Event_Tier",
    "Event_Category",
    "Is_Event_Eve",
    "Days_To_Major_Event",
    "Distance_To_Event_Venue",
    "Event_Proximity_Intensity",
    "Event_x_Lead_Time",
    # Weather
    "Temp_Max_F",
    "Temp_Anomaly_F",
    "Precip_In",
    "Is_Snow_Or_Storm",
]

STR_ADR_CAT_COLS = ["Property Type", "Cluster_ID", "Event_Category"]

STR_OCC_EXTRA_COLS = [
    "Market_ADR_P50",
    "Price_To_Market_Ratio",
    "Log_Price_Ratio",
]

STR_OCC_FEATURE_COLS = STR_ADR_FEATURE_COLS + STR_OCC_EXTRA_COLS
STR_OCC_CAT_COLS = list(STR_ADR_CAT_COLS)

# Monotonic constraints for CatBoostClassifier:
# Price_To_Market_Ratio and Log_Price_Ratio are constrained strictly non-increasing (-1)
# so higher asked prices never increase predicted booking probability.
STR_OCC_MONOTONE_CONSTRAINTS = [
    -1 if col in ("Price_To_Market_Ratio", "Log_Price_Ratio") else 0
    for col in STR_OCC_FEATURE_COLS
]

# Southern Michigan (Ann Arbor / Detroit / Lansing) monthly climate normals
# (mean daily high °F, daily avg precip inches, storm/snow base probability)
MI_MONTHLY_NORMALS: Dict[int, Tuple[float, float, float]] = {
    1: (31.0, 0.08, 0.28),
    2: (34.5, 0.08, 0.24),
    3: (46.0, 0.09, 0.14),
    4: (59.5, 0.11, 0.06),
    5: (71.0, 0.12, 0.04),
    6: (80.0, 0.13, 0.05),
    7: (83.5, 0.11, 0.05),
    8: (81.5, 0.11, 0.04),
    9: (74.5, 0.10, 0.03),
    10: (61.5, 0.09, 0.04),
    11: (48.0, 0.10, 0.10),
    12: (36.0, 0.09, 0.22),
}

_EVENTS_CACHE: Optional[dict] = None
_WEATHER_CACHE: Dict[Tuple[float, float, str], Tuple[float, Dict[str, Any]]] = {}
_WEATHER_CACHE_TTL_SEC = 3600.0
_WEATHER_LOCK = threading.Lock()


def load_events_config(path: Optional[Path] = None) -> dict:
    """Load and cache the Michigan local demand spike calendar."""
    global _EVENTS_CACHE
    if path is None and _EVENTS_CACHE is not None:
        return _EVENTS_CACHE

    target = path or EVENTS_CONFIG_PATH
    if not target.exists():
        return {"us_holiday_weekends": [], "cities": {}}

    with open(target, "r") as f:
        data = json.load(f)

    if path is None:
        _EVENTS_CACHE = data
    return data


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th occurrence (1-based; -1 for last) of weekday (0=Mon..6=Sun)."""
    if n > 0:
        first = date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + timedelta(days=offset + 7 * (n - 1))
    # Last weekday of month
    next_month = date(year + (1 if month == 12 else 0), (month % 12) + 1, 1)
    last_day = next_month - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _expand_holiday_dates(year: int, config: dict) -> Dict[date, dict]:
    """Expand US holiday weekend rules into a date -> metadata map for a given year."""
    holidays: Dict[date, dict] = {}
    for item in config.get("us_holiday_weekends", []):
        anchor: Optional[date] = None
        rule = item.get("rule")
        if rule == "last_monday_may":
            anchor = _nth_weekday_of_month(year, 5, 0, -1)
        elif rule == "first_monday_sep":
            anchor = _nth_weekday_of_month(year, 9, 0, 1)
        elif rule == "fourth_thursday_nov":
            anchor = _nth_weekday_of_month(year, 11, 3, 4)
        elif "month" in item and "day" in item:
            anchor = date(year, int(item["month"]), int(item["day"]))

        if anchor is None:
            continue

        start = anchor + timedelta(days=int(item.get("offset_days", 0)))
        duration = max(1, int(item.get("duration_days", 1)))
        for d_off in range(duration):
            d = start + timedelta(days=d_off)
            holidays[d] = {
                "name": item["name"],
                "tier": int(item.get("tier", 1)),
                "category": item.get("category", "holiday"),
            }
    return holidays


def get_city_event_schedule(city_slug: str, years: Optional[Sequence[int]] = None) -> List[dict]:
    """Return resolved city events with parsed dates and venue coordinates."""
    config = load_events_config()
    city_block = config.get("cities", {}).get(city_slug, {})
    venues = city_block.get("venues", {})
    city_cfg = CityConfig(city_slug)

    resolved: List[dict] = []
    for raw in city_block.get("events", []):
        start_d = date.fromisoformat(raw["start_date"])
        end_d = date.fromisoformat(raw["end_date"])
        if years is not None and start_d.year not in years and end_d.year not in years:
            continue
        venue_key = raw.get("venue")
        venue = venues.get(venue_key, {})
        resolved.append(
            {
                "name": raw["name"],
                "start_date": start_d,
                "end_date": end_d,
                "tier": int(raw.get("tier", 1)),
                "category": str(raw.get("category", "festival")),
                "eve_nights": int(raw.get("eve_nights", 0)),
                "venue_name": venue.get("name", f"{city_cfg.display_name} Campus"),
                "venue_lat": float(venue.get("lat", city_cfg.campus_lat)),
                "venue_lon": float(venue.get("lon", city_cfg.campus_lon)),
            }
        )
    resolved.sort(key=lambda e: (e["start_date"], -e["tier"]))
    return resolved


def list_upcoming_events(
    city_slug: str,
    from_date: Optional[date] = None,
    limit: int = 12,
) -> List[dict]:
    """Return upcoming local demand spike events for a city (JSON-serializable)."""
    ref = from_date or date.today()
    events = get_city_event_schedule(city_slug)
    upcoming = [e for e in events if e["end_date"] >= ref]
    if not upcoming:
        # Fall back to most recent configured events if reference date is past schedule
        upcoming = events[-limit:]
    out = []
    for ev in upcoming[:limit]:
        out.append(
            {
                "name": ev["name"],
                "start_date": ev["start_date"].isoformat(),
                "end_date": ev["end_date"].isoformat(),
                "tier": ev["tier"],
                "category": ev["category"],
                "venue_name": ev["venue_name"],
                "venue_lat": ev["venue_lat"],
                "venue_lon": ev["venue_lon"],
            }
        )
    return out


def build_daily_event_lookup(city_slug: str, dates: Sequence[date]) -> Dict[date, dict]:
    """
    Build a fast date -> event context dictionary for a sequence of stay dates.

    Captures exact event nights, pre-event eve nights (e.g., Friday before Saturday U-M game),
    holiday weekends, and days to the nearest major (tier >= 2) event.
    """
    if not dates:
        return {}

    unique_dates = sorted(set(dates))
    years = sorted({d.year for d in unique_dates} | {d.year - 1 for d in unique_dates} | {d.year + 1 for d in unique_dates})
    config = load_events_config()
    city_cfg = CityConfig(city_slug)
    events = get_city_event_schedule(city_slug)

    holiday_map: Dict[date, dict] = {}
    for yr in years:
        holiday_map.update(_expand_holiday_dates(yr, config))

    major_event_dates: List[date] = []
    # Map each day to its strongest active event (exact or eve night)
    active_map: Dict[date, dict] = {}

    for ev in events:
        cur = ev["start_date"]
        while cur <= ev["end_date"]:
            if ev["tier"] >= 2:
                major_event_dates.append(cur)
            existing = active_map.get(cur)
            candidate = {
                "event_tier": ev["tier"],
                "event_category": ev["category"],
                "event_name": ev["name"],
                "is_event_eve": 0,
                "venue_lat": ev["venue_lat"],
                "venue_lon": ev["venue_lon"],
                "venue_name": ev["venue_name"],
            }
            if existing is None or (candidate["event_tier"], 1 - candidate["is_event_eve"]) > (
                existing["event_tier"],
                1 - existing["is_event_eve"],
            ):
                active_map[cur] = candidate
            cur += timedelta(days=1)

        # Pre-event eve nights (e.g. Friday night before Saturday football/graduation)
        for eve_off in range(1, ev["eve_nights"] + 1):
            eve_d = ev["start_date"] - timedelta(days=eve_off)
            eve_tier = max(1, ev["tier"] - (0 if ev["tier"] == 3 else 0))
            candidate = {
                "event_tier": eve_tier,
                "event_category": ev["category"],
                "event_name": f"{ev['name']} (Eve)",
                "is_event_eve": 1,
                "venue_lat": ev["venue_lat"],
                "venue_lon": ev["venue_lon"],
                "venue_name": ev["venue_name"],
            }
            existing = active_map.get(eve_d)
            if existing is None or (candidate["event_tier"], 1 - candidate["is_event_eve"]) > (
                existing["event_tier"],
                1 - existing["is_event_eve"],
            ):
                active_map[eve_d] = candidate

    major_ordinals = np.array(sorted({d.toordinal() for d in major_event_dates}), dtype=int)

    lookup: Dict[date, dict] = {}
    for d in unique_dates:
        hol = holiday_map.get(d)
        is_holiday = 1 if hol is not None else 0

        info = active_map.get(d)
        if info is None and hol is not None:
            info = {
                "event_tier": hol["tier"],
                "event_category": hol["category"],
                "event_name": hol["name"],
                "is_event_eve": 0,
                "venue_lat": city_cfg.center_lat,
                "venue_lon": city_cfg.center_lon,
                "venue_name": f"{city_cfg.display_name} Center",
            }
        elif info is None:
            info = {
                "event_tier": 0,
                "event_category": "none",
                "event_name": None,
                "is_event_eve": 0,
                "venue_lat": city_cfg.campus_lat,
                "venue_lon": city_cfg.campus_lon,
                "venue_name": None,
            }

        if len(major_ordinals) > 0:
            dist_days = int(np.min(np.abs(major_ordinals - d.toordinal())))
            days_to_major = min(dist_days, 15)
        else:
            days_to_major = 15

        lookup[d] = {
            **info,
            "is_holiday_weekend": is_holiday,
            "days_to_major_event": days_to_major,
        }
    return lookup


def climatology_weather_for_date(stay_date: date, lat: float = 42.28) -> Dict[str, Any]:
    """
    Deterministic Michigan climate-normal weather estimate for any date.
    Adjusts slightly for northern Michigan latitude (e.g., Traverse City).
    """
    norm_high, norm_precip, _ = MI_MONTHLY_NORMALS[stay_date.month]
    # Mild latitude cooling north of Ann Arbor (~1.8°F per degree latitude)
    lat_adj = -1.8 * max(0.0, float(lat) - 42.28)
    temp_max_f = round(norm_high + lat_adj, 1)
    is_snow_or_storm = 1 if (temp_max_f <= 30.0 and stay_date.month in (12, 1, 2)) else 0
    return {
        "temp_max_f": temp_max_f,
        "temp_anomaly_f": 0.0,
        "precip_in": round(norm_precip, 3),
        "is_snow_or_storm": is_snow_or_storm,
        "source": "climatology",
    }


def fetch_weather_for_dates(
    lat: float,
    lon: float,
    dates: Sequence[date],
    allow_network: bool = True,
) -> Dict[date, Dict[str, Any]]:
    """
    Retrieve daily weather for stay dates via Open-Meteo (no API key needed),
    with automatic fallback to Michigan monthly climate normals when dates are
    >15 days in the future or network access is unavailable.
    """
    unique_dates = sorted(set(dates))
    if not unique_dates:
        return {}

    result: Dict[date, Dict[str, Any]] = {}
    today = date.today()
    lat_key = round(float(lat), 2)
    lon_key = round(float(lon), 2)

    forecast_needed: List[date] = []
    archive_needed: List[date] = []

    now_ts = time.monotonic()
    for d in unique_dates:
        cache_key = (lat_key, lon_key, d.isoformat())
        with _WEATHER_LOCK:
            cached = _WEATHER_CACHE.get(cache_key)
            if cached and (now_ts - cached[0]) < _WEATHER_CACHE_TTL_SEC:
                result[d] = cached[1]
                continue

        if not allow_network:
            result[d] = climatology_weather_for_date(d, lat=lat)
        elif d < today - timedelta(days=2):
            archive_needed.append(d)
        elif d <= today + timedelta(days=15):
            forecast_needed.append(d)
        else:
            result[d] = climatology_weather_for_date(d, lat=lat)

    def _query_open_meteo(endpoint: str, start_d: date, end_d: date, source_label: str) -> None:
        params = urllib.parse.urlencode(
            {
                "latitude": lat_key,
                "longitude": lon_key,
                "start_date": start_d.isoformat(),
                "end_date": end_d.isoformat(),
                "daily": "temperature_2m_max,precipitation_sum,snowfall_sum",
                "temperature_unit": "fahrenheit",
                "precipitation_unit": "inch",
                "timezone": "America/Detroit",
            }
        )
        url = f"{endpoint}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "MichiganSTRPredictor/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode())
            daily = payload.get("daily") or {}
            times = daily.get("time") or []
            tmaxs = daily.get("temperature_2m_max") or []
            precips = daily.get("precipitation_sum") or []
            snows = daily.get("snowfall_sum") or []
            ts_now = time.monotonic()
            for idx, d_str in enumerate(times):
                d_obj = date.fromisoformat(d_str)
                norm_high = MI_MONTHLY_NORMALS[d_obj.month][0] - 1.8 * max(0.0, float(lat) - 42.28)
                t_val = float(tmaxs[idx]) if idx < len(tmaxs) and tmaxs[idx] is not None else norm_high
                p_val = float(precips[idx]) if idx < len(precips) and precips[idx] is not None else 0.0
                s_val = float(snows[idx]) if idx < len(snows) and snows[idx] is not None else 0.0
                severe = 1 if (s_val >= 0.5 or p_val >= 0.6 or t_val <= 20.0) else 0
                entry = {
                    "temp_max_f": round(t_val, 1),
                    "temp_anomaly_f": round(t_val - norm_high, 1),
                    "precip_in": round(p_val, 3),
                    "is_snow_or_storm": severe,
                    "source": source_label,
                }
                result[d_obj] = entry
                with _WEATHER_LOCK:
                    _WEATHER_CACHE[(lat_key, lon_key, d_str)] = (ts_now, entry)
        except Exception:
            pass

    if allow_network and forecast_needed:
        _query_open_meteo(
            "https://api.open-meteo.com/v1/forecast",
            min(forecast_needed),
            max(forecast_needed),
            "open_meteo_forecast",
        )

    if allow_network and archive_needed:
        _query_open_meteo(
            "https://archive-api.open-meteo.com/v1/archive",
            min(archive_needed),
            max(archive_needed),
            "open_meteo_archive",
        )

    # Guarantee every requested date has a weather record
    for d in unique_dates:
        if d not in result:
            result[d] = climatology_weather_for_date(d, lat=lat)

    return result


WATERFRONT_AMENITY_KEYWORDS = (
    "waterfront",
    "lake access",
    "beachfront",
    "private beach",
    "lakefront",
)
WATERFRONT_TITLE_KEYWORDS = (
    "waterfront",
    "lakefront",
    "lake house",
    "lakehouse",
    "lake cottage",
    "on the cove",
    "on ore lake",
    "on zukey",
    "beach access",
)


def extract_waterfront_flag(amenities: Any = None, listing_name: Optional[str] = None) -> int:
    """Return 1 if listing amenities or title indicate waterfront / lake access, else 0."""
    if isinstance(amenities, (list, tuple, set)):
        am_lower = [str(a).strip().lower() for a in amenities]
        if any(any(k in a for k in WATERFRONT_AMENITY_KEYWORDS) for a in am_lower):
            return 1
    elif isinstance(amenities, str) and amenities.strip():
        am_str = amenities.lower()
        if any(k in am_str for k in WATERFRONT_AMENITY_KEYWORDS):
            return 1

    if listing_name:
        name_l = str(listing_name).lower()
        if any(k in name_l for k in WATERFRONT_TITLE_KEYWORDS):
            return 1
    return 0


def build_str_feature_frame(
    df: pd.DataFrame,
    city_config: CityConfig,
    weather_by_date: Optional[Dict[date, Dict[str, Any]]] = None,
    allow_weather_network: bool = False,
) -> pd.DataFrame:
    """
    Build the exact STR feature matrix shared by training and inference.

    Expected base columns in `df`:
      - stay_date (date/str/Timestamp)
      - lead_time_days (numeric)
      - Beds, Baths, SqFt, Property Type, Cluster_ID, Latitude, Longitude
      - LTR_Monthly_Baseline (optional; falls back to property-size heuristic if absent)
    Optional weather columns if already present in CSV (Temp_Max_F, Temp_Anomaly_F,
    Precip_In, Is_Snow_Or_Storm) are preserved; missing ones are filled via weather lookup.
    """
    out = df.copy()

    # Normalize stay_date
    parsed_dates = pd.to_datetime(out["stay_date"]).dt.date
    out["stay_date_obj"] = parsed_dates

    # Numeric property columns
    for col in ("Beds", "Baths", "SqFt", "Latitude", "Longitude", "lead_time_days"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["Property Type"] = out["Property Type"].map(
        lambda v: normalize_property_type(v) or "Apartment"
    )
    out["Cluster_ID"] = out["Cluster_ID"].astype(str)

    effective_beds = np.maximum(out["Beds"].fillna(1.0).to_numpy(dtype=float), 1.0)
    out["SqFt_Per_Bed"] = out["SqFt"].to_numpy(dtype=float) / effective_beds
    out["Baths_Per_Bed"] = out["Baths"].to_numpy(dtype=float) / effective_beds

    lats = out["Latitude"].to_numpy(dtype=float)
    lons = out["Longitude"].to_numpy(dtype=float)
    out["Distance_To_Center"] = haversine_distance_vec(
        city_config.center_lat, city_config.center_lon, lats, lons
    )
    out["Distance_To_Campus"] = haversine_distance_vec(
        city_config.campus_lat, city_config.campus_lon, lats, lons
    )

    if "Is_Waterfront" in out.columns:
        out["Is_Waterfront"] = (
            pd.to_numeric(out["Is_Waterfront"], errors="coerce").fillna(0).astype(int).clip(0, 1)
        )
    elif "is_waterfront" in out.columns:
        out["Is_Waterfront"] = (
            pd.to_numeric(out["is_waterfront"], errors="coerce").fillna(0).astype(int).clip(0, 1)
        )
    else:
        out["Is_Waterfront"] = 0

    if "LTR_Monthly_Baseline" not in out.columns:
        out["LTR_Monthly_Baseline"] = (
            1200.0 + out["Beds"].fillna(1.0) * 500.0 + out["SqFt"].fillna(800.0) * 0.45
        )
    else:
        out["LTR_Monthly_Baseline"] = pd.to_numeric(
            out["LTR_Monthly_Baseline"], errors="coerce"
        ).fillna(1800.0)
    out["LTR_Daily_Equiv"] = out["LTR_Monthly_Baseline"] / 30.0

    # Calendar & cyclical seasonality
    dt_series = pd.to_datetime(out["stay_date"])
    dow = dt_series.dt.dayofweek.to_numpy(dtype=int)
    month = dt_series.dt.month.to_numpy(dtype=int)
    doy = dt_series.dt.dayofyear.to_numpy(dtype=float)

    out["Day_Of_Week"] = dow
    # STR weekend nights are Friday (4) and Saturday (5)
    out["Is_Weekend"] = np.isin(dow, [4, 5]).astype(int)
    out["Month"] = month
    out["Day_Of_Year_Sin"] = np.sin(2.0 * math.pi * doy / 365.25)
    out["Day_Of_Year_Cos"] = np.cos(2.0 * math.pi * doy / 365.25)
    out["DOW_Sin"] = np.sin(2.0 * math.pi * dow / 7.0)
    out["DOW_Cos"] = np.cos(2.0 * math.pi * dow / 7.0)

    lead = np.clip(out["lead_time_days"].fillna(14.0).to_numpy(dtype=float), 0.0, 365.0)
    out["Lead_Time_Days"] = lead
    out["Log_Lead_Time"] = np.log1p(lead)

    # Local demand spike features
    unique_dates = list(dict.fromkeys(parsed_dates.tolist()))
    event_lookup = build_daily_event_lookup(city_config.slug, unique_dates)

    event_tiers = np.empty(len(out), dtype=float)
    event_cats: List[str] = []
    is_eves = np.empty(len(out), dtype=int)
    is_hols = np.empty(len(out), dtype=int)
    days_to_major = np.empty(len(out), dtype=float)
    venue_lats = np.empty(len(out), dtype=float)
    venue_lons = np.empty(len(out), dtype=float)
    event_names: List[Optional[str]] = []

    for idx, d in enumerate(parsed_dates):
        ev = event_lookup[d]
        event_tiers[idx] = float(ev["event_tier"])
        event_cats.append(str(ev["event_category"]))
        is_eves[idx] = int(ev["is_event_eve"])
        is_hols[idx] = int(ev["is_holiday_weekend"])
        days_to_major[idx] = float(ev["days_to_major_event"])
        venue_lats[idx] = float(ev["venue_lat"])
        venue_lons[idx] = float(ev["venue_lon"])
        event_names.append(ev["event_name"])

    # Vectorized Haversine between each listing and that night's event venue
    earth_radius_mi = 3959.0
    lat1_r = np.radians(lats)
    lon1_r = np.radians(lons)
    lat2_r = np.radians(venue_lats)
    lon2_r = np.radians(venue_lons)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.clip(
        np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2,
        0.0,
        1.0,
    )
    dist_to_venue = earth_radius_mi * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

    out["Is_Holiday_Weekend"] = is_hols
    out["Event_Tier"] = event_tiers
    out["Event_Category"] = event_cats
    out["Is_Event_Eve"] = is_eves
    out["Days_To_Major_Event"] = days_to_major
    out["Distance_To_Event_Venue"] = dist_to_venue
    out["Event_Proximity_Intensity"] = event_tiers / (1.0 + dist_to_venue)
    out["Event_x_Lead_Time"] = event_tiers * out["Log_Lead_Time"].to_numpy(dtype=float)
    out["_event_name"] = event_names

    # Weather features
    has_weather_cols = all(
        c in out.columns for c in ("Temp_Max_F", "Temp_Anomaly_F", "Precip_In", "Is_Snow_Or_Storm")
    )
    if not has_weather_cols or out["Temp_Max_F"].isna().any():
        if weather_by_date is None:
            weather_by_date = fetch_weather_for_dates(
                city_config.center_lat,
                city_config.center_lon,
                unique_dates,
                allow_network=allow_weather_network,
            )
        w_tmax = np.array([weather_by_date[d]["temp_max_f"] for d in parsed_dates], dtype=float)
        w_anom = np.array([weather_by_date[d]["temp_anomaly_f"] for d in parsed_dates], dtype=float)
        w_prec = np.array([weather_by_date[d]["precip_in"] for d in parsed_dates], dtype=float)
        w_sev = np.array([weather_by_date[d]["is_snow_or_storm"] for d in parsed_dates], dtype=int)
        w_src = [weather_by_date[d].get("source", "climatology") for d in parsed_dates]

        out["Temp_Max_F"] = (
            pd.to_numeric(out["Temp_Max_F"], errors="coerce").fillna(pd.Series(w_tmax, index=out.index))
            if "Temp_Max_F" in out.columns
            else w_tmax
        )
        out["Temp_Anomaly_F"] = (
            pd.to_numeric(out["Temp_Anomaly_F"], errors="coerce").fillna(pd.Series(w_anom, index=out.index))
            if "Temp_Anomaly_F" in out.columns
            else w_anom
        )
        out["Precip_In"] = (
            pd.to_numeric(out["Precip_In"], errors="coerce").fillna(pd.Series(w_prec, index=out.index))
            if "Precip_In" in out.columns
            else w_prec
        )
        out["Is_Snow_Or_Storm"] = (
            pd.to_numeric(out["Is_Snow_Or_Storm"], errors="coerce")
            .fillna(pd.Series(w_sev, index=out.index))
            .astype(int)
            if "Is_Snow_Or_Storm" in out.columns
            else w_sev
        )
        out["_weather_source"] = w_src
    else:
        out["_weather_source"] = "dataset"

    return out


def load_str_models(city_slug: str) -> Tuple[CatBoostRegressor, CatBoostClassifier, dict]:
    """Load saved STR MultiQuantile ADR model, monotonic Occupancy model, and metadata."""
    cfg = CityConfig(city_slug)
    if not cfg.has_trained_str_model():
        raise ValueError(
            f"No trained STR models for {cfg.display_name}. "
            f"Run: python3 str_pipeline.py --city {city_slug}"
        )

    adr_model = CatBoostRegressor()
    adr_model.load_model(str(cfg.str_adr_model_path))

    occ_model = CatBoostClassifier()
    occ_model.load_model(str(cfg.str_occ_model_path))

    with open(cfg.str_metadata_path, "r") as f:
        metadata = json.load(f)

    return adr_model, occ_model, metadata


def predict_adr_quantiles(
    adr_model: CatBoostRegressor,
    feature_df: pd.DataFrame,
    metadata: Optional[dict] = None,
    apply_cqr: bool = True,
) -> np.ndarray:
    """
    Predict (p10, p50, p90) nightly ADR in USD for each row of `feature_df`.
    Applies optional Conformalized Quantile Regression (CQR) log-space calibration
    offsets (when fitted on unseen-listing OOF residuals) and enforces non-crossing quantiles.
    """
    cols = (metadata or {}).get("adr_feature_names") or STR_ADR_FEATURE_COLS
    X = feature_df[cols].copy()
    raw_preds = np.asarray(adr_model.predict(X), dtype=float)
    if raw_preds.ndim == 1:
        raw_preds = raw_preds[:, None]

    if apply_cqr and metadata and raw_preds.shape[1] == 3:
        cqr = metadata.get("cqr_log_adjustments") or {}
        lo_adj = float(cqr.get("p10_delta_log", 0.0) or 0.0)
        hi_adj = float(cqr.get("p90_delta_log", 0.0) or 0.0)
        if lo_adj != 0.0 or hi_adj != 0.0:
            raw_preds = raw_preds.copy()
            raw_preds[:, 0] -= lo_adj
            raw_preds[:, 2] += hi_adj

    if not metadata or metadata.get("target_transform", "log1p") == "log1p":
        prices = np.expm1(np.clip(raw_preds, 0.0, 10.0))
    else:
        prices = np.maximum(raw_preds, 0.0)

    # Guard against rare quantile crossing
    prices = np.sort(np.maximum(prices, 25.0), axis=1)
    return prices


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _safe_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


def optimize_nightly_prices_batch(
    adr_model: CatBoostRegressor,
    occ_model: CatBoostClassifier,
    feature_df: pd.DataFrame,
    metadata: dict,
    marginal_cost_per_booked_night: float = 18.0,
    n_grid: int = 25,
) -> List[Dict[str, Any]]:
    """
    Vectorized RevPAN optimizer for 1..N nights.

    For each night:
      1. Predicts market ADR quantiles (p10, p50, p90).
      2. Evaluates booking probability P(booked | x, price) across a price grid:
         - When `elasticity_calibration` is present in metadata (OOF Platt calibration +
           double-demeaned / IV control-function regime elasticities), evaluates the
           CatBoost base-demand logit once at ratio=1.0 and applies the smooth,
           calibrated logistic elasticity curve (guaranteed smooth interior RevPAN peak).
         - Otherwise falls back to direct monotonic CatBoost grid evaluation.
      3. Chooses optimal_price maximizing expected net contribution:
         E[Net RevPAN] = (price - marginal_cost) * P(booked | price).
    """
    quantiles = predict_adr_quantiles(adr_model, feature_df, metadata)
    occ_cols = metadata.get("occ_feature_names") or STR_OCC_FEATURE_COLS
    adr_cols = metadata.get("adr_feature_names") or STR_ADR_FEATURE_COLS

    n_nights = len(feature_df)
    elast_cal = (metadata or {}).get("elasticity_calibration")

    if isinstance(elast_cal, dict) and elast_cal.get("enabled"):
        ratio_grid = np.linspace(0.55, 1.65, n_grid)
        log_ratios = np.log(ratio_grid)  # shape (n_grid,)

        base_df = feature_df[adr_cols].copy().reset_index(drop=True)
        base_df["Market_ADR_P50"] = np.maximum(quantiles[:, 1], 25.0)
        base_df["Price_To_Market_Ratio"] = 1.0
        base_df["Log_Price_Ratio"] = 0.0

        base_probs = occ_model.predict_proba(base_df[occ_cols])[:, 1]
        base_logits = _safe_logit(base_probs)

        platt_a = float(elast_cal.get("platt_scale_a", 1.0))
        platt_b = float(elast_cal.get("platt_intercept_b", 0.0))
        b_wkday = float(elast_cal.get("elasticity_weekday", -3.8))
        b_wknd = float(elast_cal.get("elasticity_weekend", -3.2))
        b_evt = float(elast_cal.get("elasticity_event", -2.4))

        tiers = feature_df["Event_Tier"].to_numpy(dtype=float)
        wknds = feature_df["Is_Weekend"].to_numpy(dtype=int)
        betas = np.where(tiers >= 2, b_evt, np.where(wknds == 1, b_wknd, b_wkday))

        cal_logits = (platt_a * base_logits + platt_b)[:, None] + betas[:, None] * log_ratios[None, :]
        probs_matrix = _sigmoid(cal_logits)
        prices_matrix = np.maximum(25.0, quantiles[:, 1:2] * ratio_grid[None, :])
    else:
        ratio_grid = np.linspace(0.60, 1.65, n_grid)
        repeated = feature_df[adr_cols].loc[np.repeat(feature_df.index.values, n_grid)].reset_index(drop=True)
        p50_rep = np.repeat(quantiles[:, 1], n_grid)
        ratios_tiled = np.tile(ratio_grid, n_nights)
        candidate_prices = np.maximum(25.0, p50_rep * ratios_tiled)

        repeated["Market_ADR_P50"] = p50_rep
        repeated["Price_To_Market_Ratio"] = ratios_tiled
        repeated["Log_Price_Ratio"] = np.log(np.maximum(ratios_tiled, 0.25))

        probs_all = occ_model.predict_proba(repeated[occ_cols])[:, 1]
        probs_matrix = probs_all.reshape(n_nights, n_grid)
        prices_matrix = candidate_prices.reshape(n_nights, n_grid)

    results: List[Dict[str, Any]] = []
    for i in range(n_nights):
        p10, p50, p90 = float(quantiles[i, 0]), float(quantiles[i, 1]), float(quantiles[i, 2])
        row_prices = prices_matrix[i]
        row_probs = np.clip(probs_matrix[i], 0.01, 0.99)
        gross_revpan = row_prices * row_probs
        net_revpan = np.maximum(0.0, row_prices - float(marginal_cost_per_booked_night)) * row_probs

        best_idx = int(np.argmax(net_revpan))
        opt_price = float(row_prices[best_idx])
        opt_occ = float(row_probs[best_idx])
        opt_revpan = float(gross_revpan[best_idx])
        opt_net_revpan = float(net_revpan[best_idx])

        # Also evaluate booking probability at market median p50
        p50_idx = int(np.argmin(np.abs(ratio_grid - 1.0)))
        p50_occ = float(row_probs[p50_idx])
        p50_revpan = float(gross_revpan[p50_idx])

        # Subsample elasticity curve to ~9 clean points for UI chart
        sample_indices = np.linspace(0, n_grid - 1, 9, dtype=int)
        curve = [
            {
                "price": round(float(row_prices[j])),
                "ratio": round(float(ratio_grid[j]), 2),
                "occupancy_prob": round(float(row_probs[j]), 3),
                "expected_revpan": round(float(gross_revpan[j]), 1),
                "expected_net_revpan": round(float(net_revpan[j]), 1),
            }
            for j in sample_indices
        ]

        row_meta = feature_df.iloc[i]
        stay_d = row_meta["stay_date_obj"]
        raw_event_name = row_meta.get("_event_name")
        event_name = (
            None
            if raw_event_name is None or (not isinstance(raw_event_name, str) and pd.isna(raw_event_name))
            else (raw_event_name if raw_event_name.strip() else None)
        )
        raw_weather_src = row_meta.get("_weather_source", "climatology")
        weather_source = (
            "climatology"
            if raw_weather_src is None or (not isinstance(raw_weather_src, str) and pd.isna(raw_weather_src))
            else str(raw_weather_src)
        )
        results.append(
            {
                "date": stay_d.isoformat(),
                "day_name": stay_d.strftime("%a"),
                "is_weekend": bool(int(row_meta["Is_Weekend"])),
                "optimal_price": round(opt_price),
                "optimal_occupancy_prob": round(opt_occ, 3),
                "expected_revpan": round(opt_revpan, 1),
                "expected_net_revpan": round(opt_net_revpan, 1),
                "quantiles": {
                    "p10": round(p10),
                    "p50": round(p50),
                    "p90": round(p90),
                },
                "market_p50_occupancy_prob": round(p50_occ, 3),
                "market_p50_revpan": round(p50_revpan, 1),
                "event": {
                    "name": event_name,
                    "category": str(row_meta["Event_Category"]),
                    "tier": int(row_meta["Event_Tier"]),
                    "is_eve": bool(int(row_meta["Is_Event_Eve"])),
                    "distance_mi": round(float(row_meta["Distance_To_Event_Venue"]), 2),
                },
                "weather": {
                    "temp_max_f": round(float(row_meta["Temp_Max_F"]), 1),
                    "temp_anomaly_f": round(float(row_meta["Temp_Anomaly_F"]), 1),
                    "precip_in": round(float(row_meta["Precip_In"]), 2),
                    "is_snow_or_storm": bool(int(row_meta["Is_Snow_Or_Storm"])),
                    "source": weather_source,
                },
                "elasticity_curve": curve,
            }
        )

    return results


def predict_str_horizon(
    city_config: CityConfig,
    adr_model: CatBoostRegressor,
    occ_model: CatBoostClassifier,
    str_metadata: dict,
    lat: float,
    lon: float,
    beds: int,
    baths: float,
    sqft: int,
    property_type: str,
    cluster_id: int,
    ltr_monthly_baseline: float,
    start_date: date,
    horizon_days: int = 30,
    lead_time_days: Optional[int] = None,
    marginal_cost_per_booked_night: float = 18.0,
    allow_weather_network: bool = True,
    is_waterfront: bool = False,
) -> Dict[str, Any]:
    """
    Generate optimal nightly pricing, quantiles, occupancy, and LTR comparison
    across a 1..90 day horizon starting at `start_date`.
    """
    horizon_days = max(1, min(int(horizon_days), 90))
    today = date.today()

    rows = []
    dates: List[date] = []
    for offset in range(horizon_days):
        d = start_date + timedelta(days=offset)
        dates.append(d)
        if lead_time_days is not None:
            lt = max(0, int(lead_time_days) + offset)
        else:
            lt = max(0, (d - today).days)
        rows.append(
            {
                "stay_date": d.isoformat(),
                "lead_time_days": lt,
                "Beds": beds,
                "Baths": baths,
                "SqFt": sqft,
                "Property Type": property_type,
                "Cluster_ID": str(cluster_id),
                "Latitude": lat,
                "Longitude": lon,
                "Is_Waterfront": int(bool(is_waterfront)),
                "LTR_Monthly_Baseline": float(ltr_monthly_baseline),
            }
        )

    raw_df = pd.DataFrame(rows)
    weather_by_date = fetch_weather_for_dates(
        city_config.center_lat,
        city_config.center_lon,
        dates,
        allow_network=allow_weather_network,
    )
    feat_df = build_str_feature_frame(
        raw_df,
        city_config=city_config,
        weather_by_date=weather_by_date,
        allow_weather_network=allow_weather_network,
    )

    nights = optimize_nightly_prices_batch(
        adr_model=adr_model,
        occ_model=occ_model,
        feature_df=feat_df,
        metadata=str_metadata,
        marginal_cost_per_booked_night=marginal_cost_per_booked_night,
    )

    # Aggregate horizon KPIs & 30-day equivalent STR vs. LTR comparison
    avg_opt_adr = float(np.mean([n["optimal_price"] for n in nights]))
    avg_occ = float(np.mean([n["optimal_occupancy_prob"] for n in nights]))
    avg_revpan = float(np.mean([n["expected_revpan"] for n in nights]))
    avg_net_revpan = float(np.mean([n["expected_net_revpan"] for n in nights]))

    projected_30d_gross = avg_revpan * 30.0
    projected_30d_net_operating = avg_net_revpan * 30.0
    # Typical STR operating overhead (platform fee ~3% + utilities/supplies ~12% = ~15% beyond turnover)
    projected_30d_net_after_ops = projected_30d_net_operating * 0.85
    ltr_baseline = float(ltr_monthly_baseline)
    str_vs_ltr_gross_delta = projected_30d_gross - ltr_baseline
    str_vs_ltr_net_delta = projected_30d_net_after_ops - ltr_baseline

    peak_night = max(nights, key=lambda n: n["optimal_price"])

    return {
        "check_in_night": nights[0],
        "horizon_days": horizon_days,
        "summary": {
            "avg_optimal_adr": round(avg_opt_adr),
            "avg_occupancy_pct": round(avg_occ * 100.0, 1),
            "expected_booked_nights_30d": round(avg_occ * 30.0, 1),
            "avg_revpan": round(avg_revpan, 1),
            "projected_30d_gross_revenue": round(projected_30d_gross),
            "projected_30d_net_revenue": round(projected_30d_net_after_ops),
            "ltr_monthly_baseline": round(ltr_baseline),
            "str_vs_ltr_gross_delta": round(str_vs_ltr_gross_delta),
            "str_vs_ltr_net_delta": round(str_vs_ltr_net_delta),
            "str_gross_premium_pct": round(
                (str_vs_ltr_gross_delta / ltr_baseline * 100.0) if ltr_baseline > 0 else 0.0, 1
            ),
            "peak_night": {
                "date": peak_night["date"],
                "optimal_price": peak_night["optimal_price"],
                "event_name": peak_night["event"]["name"],
            },
        },
        "calendar": [
            {k: v for k, v in n.items() if k != "elasticity_curve"} for n in nights
        ],
    }


def predict_str_annualized(
    city_config: CityConfig,
    adr_model: CatBoostRegressor,
    occ_model: CatBoostClassifier,
    str_metadata: dict,
    lat: float,
    lon: float,
    beds: int,
    baths: float,
    sqft: int,
    property_type: str,
    cluster_id: int,
    ltr_monthly_baseline: float,
    start_date: Optional[date] = None,
    marginal_cost_per_booked_night: float = 18.0,
    is_waterfront: bool = False,
) -> Dict[str, Any]:
    """
    Compute a full 12-month (365-day) annualized STR vs. LTR projection using
    climatology weather + full Michigan event calendar across all 12 months,
    eliminating single-month seasonal extrapolation bias.
    """
    base = start_date or date.today()
    # Start on the 1st of the check-in month and cover 12 exact full calendar months
    anchor = date(base.year, base.month, 1)
    end_exclusive = date(anchor.year + 1, anchor.month, 1)
    total_days = (end_exclusive - anchor).days

    rows = []
    dates: List[date] = []
    # Use a representative booking lead time of 30 days across the annual cycle
    for offset in range(total_days):
        d = anchor + timedelta(days=offset)
        dates.append(d)
        rows.append(
            {
                "stay_date": d.isoformat(),
                "lead_time_days": 30,
                "Beds": beds,
                "Baths": baths,
                "SqFt": sqft,
                "Property Type": property_type,
                "Cluster_ID": str(cluster_id),
                "Latitude": lat,
                "Longitude": lon,
                "Is_Waterfront": int(bool(is_waterfront)),
                "LTR_Monthly_Baseline": float(ltr_monthly_baseline),
            }
        )

    raw_df = pd.DataFrame(rows)
    weather_by_date = {d: climatology_weather_for_date(d, lat=city_config.center_lat) for d in dates}
    feat_df = build_str_feature_frame(
        raw_df,
        city_config=city_config,
        weather_by_date=weather_by_date,
        allow_weather_network=False,
    )

    # Fast 15-point grid over 365 days (~5,475 rows in one vectorized CatBoost call, ~40ms)
    nights = optimize_nightly_prices_batch(
        adr_model=adr_model,
        occ_model=occ_model,
        feature_df=feat_df,
        metadata=str_metadata,
        marginal_cost_per_booked_night=marginal_cost_per_booked_night,
        n_grid=15,
    )

    annual_gross = float(sum(n["expected_revpan"] for n in nights))
    annual_net_after_marginal = float(sum(n["expected_net_revpan"] for n in nights))
    # ~15% operating overhead (platform fee ~3% + utilities/supplies/maintenance ~12%)
    annual_net = annual_net_after_marginal * 0.85
    annual_ltr = float(ltr_monthly_baseline) * 12.0
    avg_adr = float(np.mean([n["optimal_price"] for n in nights]))
    avg_occ = float(np.mean([n["optimal_occupancy_prob"] for n in nights]))
    booked_nights = avg_occ * 365.0

    # Group by calendar month (ordered chronologically starting from anchor month)
    month_buckets: Dict[str, List[dict]] = {}
    for n in nights:
        ym = n["date"][:7]
        month_buckets.setdefault(ym, []).append(n)

    monthly_breakdown = []
    for ym, items in month_buckets.items():
        d_first = date.fromisoformat(items[0]["date"])
        m_gross = float(sum(x["expected_revpan"] for x in items))
        m_net = float(sum(x["expected_net_revpan"] for x in items)) * 0.85
        monthly_breakdown.append(
            {
                "month": ym,
                "label": d_first.strftime("%b"),
                "days": len(items),
                "avg_adr": round(float(np.mean([x["optimal_price"] for x in items]))),
                "avg_occupancy_pct": round(float(np.mean([x["optimal_occupancy_prob"] for x in items])) * 100.0, 1),
                "projected_gross": round(m_gross),
                "projected_net": round(m_net),
            }
        )

    return {
        "annual_gross_revenue": round(annual_gross),
        "annual_net_revenue": round(annual_net),
        "annual_ltr_baseline": round(annual_ltr),
        "annual_net_delta_vs_ltr": round(annual_net - annual_ltr),
        "annual_gross_delta_vs_ltr": round(annual_gross - annual_ltr),
        "avg_monthly_str_gross": round(annual_gross / 12.0),
        "avg_monthly_str_net": round(annual_net / 12.0),
        "avg_annual_adr": round(avg_adr),
        "avg_annual_occupancy_pct": round(avg_occ * 100.0, 1),
        "expected_booked_nights_yr": round(booked_nights),
        "monthly_breakdown": monthly_breakdown,
    }


def find_str_comparable_properties(
    lat: float,
    lon: float,
    beds: float,
    baths: float,
    property_type: str,
    comps_df: pd.DataFrame,
    n_comps: int = 5,
    is_waterfront: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """
    Find the N most comparable real STR listings from AirROI listing comps
    scored on bedroom count, bathroom count, property type match, waterfront match,
    and geographic proximity.
    """
    if comps_df is None or comps_df.empty:
        return []

    df = comps_df.copy()
    if "TTM_Avg_Rate" in df.columns:
        df = df[pd.to_numeric(df["TTM_Avg_Rate"], errors="coerce") > 0].copy()
    if "TTM_Revenue" in df.columns:
        active_rev = df[pd.to_numeric(df["TTM_Revenue"], errors="coerce") > 0]
        if not active_rev.empty:
            df = active_rev.copy()
    if df.empty:
        return []

    target_type = normalize_property_type(property_type) or property_type
    geo_dist = haversine_distance_vec(
        lat,
        lon,
        pd.to_numeric(df["Latitude"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(df["Longitude"], errors="coerce").to_numpy(dtype=float),
    )
    beds_diff = np.abs(pd.to_numeric(df["Beds"], errors="coerce").fillna(1.0).to_numpy(dtype=float) - float(beds)) * 90.0
    baths_diff = np.abs(pd.to_numeric(df["Baths"], errors="coerce").fillna(1.0).to_numpy(dtype=float) - float(baths)) * 45.0
    type_penalty = np.where(df["Property Type"].astype(str) == str(target_type), 0.0, 35.0)
    if is_waterfront is not None and "Is_Waterfront" in df.columns:
        wf_col = pd.to_numeric(df["Is_Waterfront"], errors="coerce").fillna(0).astype(int).to_numpy()
        wf_penalty = np.where(wf_col == int(bool(is_waterfront)), 0.0, 65.0)
    else:
        wf_penalty = 0.0

    df["geo_dist"] = geo_dist
    df["similarity"] = beds_diff + baths_diff + type_penalty + wf_penalty + geo_dist * 55.0
    df = df.sort_values("similarity", ascending=True).head(n_comps)

    comps: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        lid = str(row.get("listing_id", "")).strip()
        ttm_occ = float(row.get("TTM_Adjusted_Occupancy") or row.get("TTM_Occupancy") or 0.0)
        wf_val = bool(int(float(row.get("Is_Waterfront") or 0)))
        comps.append(
            {
                "listing_id": lid,
                "listing_name": str(row.get("listing_name") or "STR Listing"),
                "url": f"https://www.airbnb.com/rooms/{lid}" if lid.isdigit() else None,
                "property_type": str(row.get("Property Type") or "Single Family"),
                "beds": int(round(float(row.get("Beds") or 0))),
                "baths": float(row.get("Baths") or 1.0),
                "guests": int(round(float(row.get("Guests") or 2))),
                "neighborhood": str(row.get("Neighborhood") or ""),
                "distance_mi": round(float(row["geo_dist"]), 2),
                "is_waterfront": wf_val,
                "ttm_avg_rate": round(float(row.get("TTM_Avg_Rate") or 0.0)),
                "ttm_occupancy_pct": round(ttm_occ * 100.0, 1),
                "ttm_revenue": round(float(row.get("TTM_Revenue") or 0.0)),
                "cleaning_fee": round(float(row.get("Cleaning_Fee") or 0.0)),
                "rating": round(float(row.get("Rating") or 0.0), 2),
                "num_reviews": int(row.get("Num_Reviews") or 0),
                "superhost": bool(row.get("Superhost")),
            }
        )
    return comps
