"""
airroi_ingest.py - Real Short-Term Rental (STR) Data Fetcher via AirROI API

Fetches stratified, active entire-home STR listings, live 12-month nightly calendars,
and 24-month historical performance metrics from AirROI (https://api.airroi.com) and
persists immutable raw snapshots under data/<city>/str/raw/ plus a lightweight
listing-level comps CSV at data/<city>/str/str_listings_comps.csv.

Requires AIRROI_API_KEY in .env.local (never logged or committed).
"""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from city_config import CityConfig
from inference import find_nearest_cluster, load_saved_model, predict_price
from str_inference import extract_waterfront_flag

load_dotenv(".env.local")

AIRROI_BASE_URL = "https://api.airroi.com"


def _get_airroi_headers() -> Dict[str, str]:
    api_key = os.getenv("AIRROI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "AIRROI_API_KEY is not set. Add AIRROI_API_KEY=... to .env.local."
        )
    return {
        "X-API-KEY": api_key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def _request_with_retry(
    method: str,
    path: str,
    headers: Dict[str, str],
    params: Optional[dict] = None,
    json_body: Optional[dict] = None,
    max_retries: int = 3,
    timeout: int = 25,
) -> requests.Response:
    url = f"{AIRROI_BASE_URL}{path}"
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(1.5 * attempt)
                continue
            return resp
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if attempt >= max_retries:
                raise
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"AirROI request failed for {path}")


def map_airroi_property_type(listing_type: Optional[str]) -> str:
    """Map AirROI listing_type strings to canonical project Property Type values."""
    text = str(listing_type or "").strip().lower()
    if any(k in text for k in ("condo", "condominium")):
        return "Condo"
    if any(k in text for k in ("townhouse", "townhome")):
        return "Townhouse"
    if any(k in text for k in ("rental unit", "apartment", "loft", "serviced")):
        return "Apartment"
    if any(k in text for k in ("guest suite", "guesthouse", "duplex", "multi")):
        return "Multi-Family"
    return "Single Family"


def _estimate_sqft_from_beds(beds: float, city_medians: Dict[int, float]) -> float:
    b_int = int(max(0, min(6, round(float(beds)))))
    if b_int in city_medians:
        return float(city_medians[b_int])
    return float(max(420.0, 480.0 + float(beds) * 360.0))


def _detect_unopened_calendar_tail(avail_flags: List[bool], min_tail_days: int = 40) -> int:
    """
    Return the index where a trailing unbroken block of unavailable (False) dates starts
    if that trailing block is >= min_tail_days (indicating a host who hasn't opened their
    booking window further out, rather than real guest bookings). Returns len(avail_flags)
    if no unopened tail is detected.
    """
    n = len(avail_flags)
    if n < min_tail_days:
        return n
    idx = n
    while idx > 0 and not avail_flags[idx - 1]:
        idx -= 1
    if (n - idx) >= min_tail_days:
        return idx
    return n


def fetch_airroi_city_dataset(
    city_slug: str,
    target_listings: int = 100,
    fetch_historical_metrics: bool = True,
    num_history_months: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Pull a stratified, active real-world STR dataset for `city_slug` from AirROI:
      1. Stratified radius search across bedroom buckets (0-1BR, 2BR, 3BR, 4+BR)
         sorted by num_reviews (active, proven listings — avoids luxury-only bias).
      2. Live 12-month nightly calendar per listing (/listings/live/calendar).
      3. Optional 24-month realized monthly metrics per listing (/listings/metrics/all).

    Saves immutable raw snapshots in data/<city>/str/raw/ and listing comps CSV at
    data/<city>/str/str_listings_comps.csv.
    """
    cfg = CityConfig(city_slug)
    cfg.ensure_str_directories()
    headers = _get_airroi_headers()
    ts = datetime.now().strftime("%Y%m%d")
    today_iso = date.today().isoformat()

    print(f"\nFetching real AirROI STR listings for {cfg.display_name}, {cfg.state} (radius={cfg.radius_miles} mi)...")

    # Stratified bedroom buckets so studios/1BR/2BR/3BR/4+BR are all well represented
    buckets = [
        ("0-1BR", {"bedrooms": {"lte": 1}}, max(15, target_listings // 4)),
        ("2BR", {"bedrooms": {"eq": 2}}, max(15, target_listings // 4)),
        ("3BR", {"bedrooms": {"eq": 3}}, max(20, target_listings // 3)),
        ("4+BR", {"bedrooms": {"gte": 4}}, max(15, target_listings // 4)),
    ]

    seen_ids = set()
    selected_listings: List[dict] = []
    api_calls = 0

    for label, bed_filter, quota in buckets:
        filt = {
            "room_type": {"eq": "entire_home"},
            "num_reviews": {"gte": 3},
            "ttm_avg_rate": {"gt": 25},
            **bed_filter,
        }
        offset = 0
        bucket_found = 0
        page_size = 10
        while bucket_found < quota and offset < 120:
            body = {
                "latitude": cfg.center_lat,
                "longitude": cfg.center_lon,
                "radius_miles": cfg.radius_miles,
                "filter": filt,
                "sort": {"num_reviews": "desc"},
                "pagination": {"page_size": page_size, "offset": offset},
            }
            resp = _request_with_retry("POST", "/listings/search/radius", headers, json_body=body)
            api_calls += 1
            if resp.status_code != 200:
                print(f"  Warning: search bucket {label} returned HTTP {resp.status_code}: {resp.text[:160]}")
                break
            payload = resp.json()
            results = payload.get("results") or []
            if not results:
                break
            for item in results:
                lid = (item.get("listing_info") or {}).get("listing_id")
                perf = item.get("performance_metrics") or {}
                if not lid or lid in seen_ids:
                    continue
                # Prefer active listings with real recent/TTM bookings
                if float(perf.get("ttm_revenue") or 0.0) <= 0:
                    continue
                seen_ids.add(lid)
                selected_listings.append(item)
                bucket_found += 1
                if bucket_found >= quota or len(selected_listings) >= target_listings + 20:
                    break
            if len(results) < page_size:
                break
            offset += page_size
        print(f"  Bucket {label}: collected {bucket_found} active entire-home listings")

    if not selected_listings:
        raise RuntimeError(f"No active AirROI listings found for {cfg.display_name}")

    # Load LTR city medians & model for SqFt estimation and LTR_Monthly_Baseline
    city_medians: Dict[int, float] = {}
    if cfg.data_path.exists():
        ltr_df = pd.read_csv(cfg.data_path)
        if {"Beds", "SqFt"}.issubset(ltr_df.columns):
            for b_val, grp in ltr_df.dropna(subset=["Beds", "SqFt"]).groupby(ltr_df["Beds"].round().astype(int)):
                city_medians[int(b_val)] = float(grp["SqFt"].median())

    ltr_model, ltr_meta, centroids = None, None, {}
    if cfg.has_trained_model():
        ltr_model, ltr_meta = load_saved_model(city=city_slug)
        centroids = {int(k): v for k, v in (ltr_meta.get("cluster_centroids") or {}).items()}

    # Fetch live calendars (+ optional historical monthly metrics) for active listings
    calendar_rows: List[dict] = []
    history_rows: List[dict] = []
    comps_rows: List[dict] = []
    raw_listings_kept: List[dict] = []

    live_ok = 0
    for item in selected_listings:
        if live_ok >= target_listings:
            break
        linfo = item.get("listing_info") or {}
        loc = item.get("location_info") or {}
        pdet = item.get("property_details") or {}
        hinfo = item.get("host_info") or {}
        pinfo = item.get("pricing_info") or {}
        rat = item.get("ratings") or {}
        perf = item.get("performance_metrics") or {}

        lid = linfo.get("listing_id")
        lat = loc.get("latitude")
        lon = loc.get("longitude")
        if lid is None or lat is None or lon is None:
            continue

        # 1) Live 12-month calendar
        r_cal = _request_with_retry(
            "GET",
            "/listings/live/calendar",
            headers,
            params={"listing_id": lid, "currency": "usd"},
        )
        api_calls += 1
        if r_cal.status_code != 200:
            continue
        cal_payload = r_cal.json()
        cal_days = cal_payload.get("results") or []
        if len(cal_days) < 30:
            continue

        live_ok += 1
        # Strip bulky photo URL arrays before saving raw metadata snapshot
        clean_item = json.loads(json.dumps(item))
        if "listing_info" in clean_item:
            clean_item["listing_info"].pop("photo_urls", None)
            clean_item["listing_info"].pop("description", None)
        raw_listings_kept.append(clean_item)

        beds = float(pdet.get("bedrooms") if pdet.get("bedrooms") is not None else 1.0)
        baths = float(pdet.get("baths") if pdet.get("baths") is not None else 1.0)
        guests = int(pdet.get("guests") or max(2, int(beds * 2)))
        sqft = _estimate_sqft_from_beds(beds, city_medians)
        ptype = map_airroi_property_type(linfo.get("listing_type"))
        cid = find_nearest_cluster(float(lat), float(lon), centroids) if centroids else 0
        neighborhood = (centroids.get(cid) or {}).get("name") or f"Cluster {cid}"

        if ltr_model is not None and ltr_meta is not None:
            try:
                ltr_baseline = float(
                    predict_price(
                        model=ltr_model,
                        beds=int(round(beds)),
                        baths=baths,
                        sqft=int(round(sqft)),
                        property_type=ptype,
                        cluster_id=cid,
                        lat=float(lat),
                        lon=float(lon),
                        metadata=ltr_meta,
                    )
                )
            except Exception:
                ltr_baseline = 1200.0 + beds * 500.0 + sqft * 0.45
        else:
            ltr_baseline = 1200.0 + beds * 500.0 + sqft * 0.45

        ttm_avg_rate = float(perf.get("ttm_avg_rate") or 0.0)
        ttm_occ = float(perf.get("ttm_occupancy") or 0.0)
        ttm_adj_occ = float(perf.get("ttm_adjusted_occupancy") or ttm_occ)
        ttm_rev = float(perf.get("ttm_revenue") or 0.0)
        ttm_revpar = float(perf.get("ttm_revpar") or 0.0)
        ttm_blocked = int(perf.get("ttm_blocked_days") or 0)
        ttm_los = float(perf.get("ttm_avg_length_of_stay") or 2.5)
        cleaning_fee = float(cal_payload.get("cleaning_fee") or pinfo.get("cleaning_fee") or 0.0)
        is_waterfront = extract_waterfront_flag(
            pdet.get("amenities"), linfo.get("listing_name")
        )

        comps_rows.append(
            {
                "listing_id": str(lid),
                "listing_name": str(linfo.get("listing_name") or "")[:120],
                "listing_type": str(linfo.get("listing_type") or ""),
                "Property Type": ptype,
                "Beds": beds,
                "Baths": baths,
                "Guests": guests,
                "SqFt_Est": round(sqft),
                "Latitude": float(lat),
                "Longitude": float(lon),
                "Cluster_ID": int(cid),
                "Neighborhood": neighborhood,
                "Zip": str(loc.get("district") or ""),
                "Is_Waterfront": is_waterfront,
                "Cleaning_Fee": round(cleaning_fee, 2),
                "Rating": float(rat.get("rating_overall") or 0.0),
                "Num_Reviews": int(rat.get("num_reviews") or 0),
                "Superhost": bool(hinfo.get("superhost")),
                "Guest_Favorite": bool(linfo.get("guest_favorite")),
                "TTM_Avg_Rate": round(ttm_avg_rate, 2),
                "TTM_Occupancy": round(ttm_occ, 4),
                "TTM_Adjusted_Occupancy": round(ttm_adj_occ, 4),
                "TTM_Revenue": round(ttm_rev, 2),
                "TTM_RevPAR": round(ttm_revpar, 2),
                "TTM_Blocked_Days": ttm_blocked,
                "TTM_Avg_LOS": round(ttm_los, 2),
                "LTR_Monthly_Baseline": round(ltr_baseline, 2),
            }
        )

        # Detect trailing unopened booking window so we don't mislabel unopened dates as bookings
        avail_list = [bool(d.get("available")) for d in cal_days]
        tail_start = _detect_unopened_calendar_tail(avail_list, min_tail_days=40)
        valid_rates = [float(d["rate"]) for d in cal_days if d.get("rate") and float(d["rate"]) > 0]
        median_rate = float(np.median(valid_rates)) if valid_rates else max(ttm_avg_rate, 100.0)
        rate_cap = min(3000.0, max(median_rate * 5.0, ttm_avg_rate * 5.0, 600.0))

        snap_date = date.fromisoformat(today_iso)
        for day_idx, d_row in enumerate(cal_days):
            d_str = d_row.get("date")
            rate_val = d_row.get("rate")
            if not d_str or rate_val is None:
                continue
            rate_f = float(rate_val)
            if rate_f < 25.0 or rate_f > rate_cap:
                continue
            stay_d = date.fromisoformat(d_str)
            lead_days = max(0, (stay_d - snap_date).days)
            is_unopened = int(day_idx >= tail_start)
            calendar_rows.append(
                {
                    "listing_id": str(lid),
                    "snapshot_date": today_iso,
                    "stay_date": d_str,
                    "lead_time_days": lead_days,
                    "nightly_price": round(rate_f, 2),
                    "booked": int(not bool(d_row.get("available"))),
                    "unopened_horizon": is_unopened,
                    "min_nights": int(d_row.get("min_nights") or 1),
                    "cleaning_fee": round(cleaning_fee, 2),
                    "Beds": beds,
                    "Baths": baths,
                    "SqFt": round(sqft),
                    "Property Type": ptype,
                    "Cluster_ID": str(cid),
                    "Latitude": float(lat),
                    "Longitude": float(lon),
                    "Is_Waterfront": is_waterfront,
                    "LTR_Monthly_Baseline": round(ltr_baseline, 2),
                    "ttm_avg_rate": round(ttm_avg_rate, 2),
                    "ttm_adjusted_occupancy": round(ttm_adj_occ, 4),
                    "ttm_blocked_days": ttm_blocked,
                    "rating_overall": float(rat.get("rating_overall") or 0.0),
                    "num_reviews": int(rat.get("num_reviews") or 0),
                }
            )

        # 2) Optional 24-month historical realized metrics
        if fetch_historical_metrics:
            r_hist = _request_with_retry(
                "GET",
                "/listings/metrics/all",
                headers,
                params={
                    "listing_id": lid,
                    "currency": "usd",
                    "num_months": num_history_months,
                },
            )
            api_calls += 1
            if r_hist.status_code == 200:
                for m_row in (r_hist.json().get("results") or []):
                    history_rows.append(
                        {
                            "listing_id": str(lid),
                            "month": m_row.get("date"),
                            "occupancy": float(m_row.get("occupancy") or 0.0),
                            "average_daily_rate": float(m_row.get("average_daily_rate") or 0.0),
                            "rev_par": float(m_row.get("rev_par") or 0.0),
                            "revenue": float(m_row.get("revenue") or 0.0),
                            "min_nights": int(m_row.get("min_nights") or 1),
                            "Beds": beds,
                            "Baths": baths,
                            "SqFt": round(sqft),
                            "Property Type": ptype,
                            "Cluster_ID": str(cid),
                            "Latitude": float(lat),
                            "Longitude": float(lon),
                            "Is_Waterfront": is_waterfront,
                            "LTR_Monthly_Baseline": round(ltr_baseline, 2),
                        }
                    )

        if live_ok % 20 == 0:
            print(
                f"  Fetched {live_ok}/{target_listings} live listings "
                f"({len(calendar_rows):,} nightly rows, {api_calls} API calls)..."
            )

    cal_df = pd.DataFrame(calendar_rows)
    comps_df = pd.DataFrame(comps_rows)
    hist_df = pd.DataFrame(history_rows)

    # Save immutable raw snapshots
    cal_snap = cfg.str_raw_data_dir / f"str_raw_airroi_{ts}.csv"
    listings_snap = cfg.str_raw_data_dir / f"airroi_listings_{ts}.json"
    hist_snap = cfg.str_raw_data_dir / f"airroi_history_{ts}.csv"
    comps_path = cfg.str_data_dir / "str_listings_comps.csv"

    cal_df.to_csv(cal_snap, index=False)
    with open(listings_snap, "w") as f:
        json.dump(raw_listings_kept, f, indent=2)
    if not hist_df.empty:
        hist_df.to_csv(hist_snap, index=False)
    comps_df.to_csv(comps_path, index=False)

    print(
        f"Saved AirROI real data for {cfg.display_name}: "
        f"{live_ok} live listings, {len(cal_df):,} real calendar nights, "
        f"{len(hist_df):,} historical listing-months ({api_calls} API calls)"
    )

    meta = {
        "data_source": "airroi_api",
        "snapshot_date": today_iso,
        "raw_snapshot": str(cal_snap),
        "history_snapshot": str(hist_snap) if not hist_df.empty else None,
        "comps_file": str(comps_path),
        "n_listings": int(cal_df["listing_id"].nunique()) if not cal_df.empty else 0,
        "n_rows": int(len(cal_df)),
        "n_history_months_rows": int(len(hist_df)),
        "api_calls": api_calls,
    }
    return cal_df, comps_df, meta


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch real STR data from AirROI API.")
    parser.add_argument("--city", default="ann_arbor")
    parser.add_argument("--target-listings", type=int, default=100)
    parser.add_argument("--no-history", action="store_true")
    args = parser.parse_args()
    fetch_airroi_city_dataset(
        city_slug=args.city,
        target_listings=args.target_listings,
        fetch_historical_metrics=not args.no_history,
    )
