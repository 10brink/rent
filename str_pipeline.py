"""
str_pipeline.py - Short-Term Rental (STR) Dynamic Pricing & Occupancy Training Pipeline

End-to-end training & validation workflow for Michigan STR nightly pricing and occupancy:
  1. Backup existing STR models to models/<city>/str/backups/
  2. Ingest real STR calendar CSV (--from-csv) OR build a calibrated Michigan STR panel
     anchored to the city's real RentCast listings, LTR baseline model, Michigan event
     calendar (config/events_mi.json), and weather (Open-Meteo or Michigan climatology)
  3. Engineer shared STR features identically to str_inference.py
  4. Train:
       - Model 1: CatBoostRegressor (MultiQuantile:alpha=0.1,0.5,0.9) on log1p(nightly_price)
       - Model 2: CatBoostClassifier (Logloss + strict monotone_constraints on Price_To_Market_Ratio)
                  using out-of-fold Market_ADR_P50 to prevent target leakage
  5. Evaluate on a leakage-safe temporal holdout (future calendar dates) AND unseen-listing split:
       - Pinball loss, empirical quantile coverage (p10/p50/p90 & 80% interval)
       - ADR RMSE / MAE / MAPE
       - Occupancy ROC-AUC, Brier score, LogLoss, monotonicity verification
       - Simulated RevPAN lift vs. passive median pricing
  6. Save models and rich metadata under models/<city>/str/

Usage:
  python3 str_pipeline.py --city ann_arbor
  python3 str_pipeline.py --all-trained
  python3 str_pipeline.py --city ann_arbor --from-csv path/to/airdna_or_airbnb_calendar.csv
  python3 str_pipeline.py --city ann_arbor --fetch-weather
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from city_config import CityConfig
from inference import (
    find_nearest_cluster,
    load_saved_model,
    normalize_property_type,
    predict_price,
)
from str_inference import (
    MI_MONTHLY_NORMALS,
    STR_ADR_CAT_COLS,
    STR_ADR_FEATURE_COLS,
    STR_OCC_CAT_COLS,
    STR_OCC_FEATURE_COLS,
    STR_OCC_MONOTONE_CONSTRAINTS,
    STR_QUANTILES,
    build_daily_event_lookup,
    build_str_feature_frame,
    extract_waterfront_flag,
    fetch_weather_for_dates,
    optimize_nightly_prices_batch,
    predict_adr_quantiles,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d")


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute quantile (pinball) loss in USD."""
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(alpha * err, (alpha - 1.0) * err)))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE) for occupancy probability calibration."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def compute_two_way_fe_and_instruments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute two-way fixed-effects relative price and leave-one-out competitor instruments:
      - within_listing_log_price: log(price_it) - median_i(log(price))   [removes listing FE alpha_i]
      - comps_mean_log_dev: leave-one-out mean of within_listing_log_price on date t [market shock gamma_t]
      - double_demeaned_log_price: within_listing_log_price - comps_mean_log_dev     [clean price variation]
      - comps_booked_share: leave-one-out competitor occupancy/tightness on date t   [supply instrument Z1]
      - comps_min_stay_friction: leave-one-out share of comps with min_nights >= 3   [friction instrument Z2]
    """
    out = df.copy()
    log_p = np.log(np.maximum(pd.to_numeric(out["nightly_price"], errors="coerce").fillna(100.0).to_numpy(dtype=float), 25.0))
    out["_log_p"] = log_p

    # 1. Listing fixed effect: within-listing demeaning by each listing's median log-price
    listing_med = out.groupby("listing_id")["_log_p"].transform("median").to_numpy(dtype=float)
    within_dev = log_p - listing_med
    out["within_listing_log_price"] = within_dev

    # 2. Leave-one-out date/market shock & competitor supply instruments
    date_key = out["stay_date_obj"].astype(str)
    out["_date_key"] = date_key
    date_counts = out.groupby("_date_key")["_log_p"].transform("count").to_numpy(dtype=float)
    date_dev_sum = out.groupby("_date_key")["within_listing_log_price"].transform("sum").to_numpy(dtype=float)
    date_occ_sum = out.groupby("_date_key")["booked"].transform("sum").to_numpy(dtype=float)

    has_min_nights = "min_nights" in out.columns
    if has_min_nights:
        min_stay_hi = (pd.to_numeric(out["min_nights"], errors="coerce").fillna(1) >= 3).astype(float)
    else:
        min_stay_hi = pd.Series(0.0, index=out.index)
    out["_min_stay_hi"] = min_stay_hi
    date_ms_sum = out.groupby("_date_key")["_min_stay_hi"].transform("sum").to_numpy(dtype=float)

    denom = np.maximum(date_counts - 1.0, 1.0)
    loo_dev = np.where(date_counts > 1, (date_dev_sum - within_dev) / denom, 0.0)
    loo_occ = np.where(
        date_counts > 1,
        (date_occ_sum - out["booked"].to_numpy(dtype=float)) / denom,
        float(out["booked"].mean()),
    )
    loo_ms = np.where(
        date_counts > 1,
        (date_ms_sum - min_stay_hi.to_numpy(dtype=float)) / denom,
        0.0,
    )

    out["comps_mean_log_dev"] = loo_dev
    out["double_demeaned_log_price"] = np.clip(within_dev - loo_dev, -0.85, 0.85)
    out["comps_booked_share"] = np.clip(loo_occ, 0.0, 1.0)
    out["comps_min_stay_friction"] = np.clip(loo_ms, 0.0, 1.0)
    return out.drop(columns=["_log_p", "_date_key", "_min_stay_hi"])


def fit_control_function_and_platt_elasticity(
    occ_df: pd.DataFrame,
    occ_params: dict,
    eval_val_df: Optional[pd.DataFrame] = None,
    eval_occ_model: Optional[CatBoostClassifier] = None,
) -> Tuple[dict, dict]:
    """
    Fit the semi-parametric two-stage occupancy elasticity & probability calibration head
    strictly on listing-grouped Out-Of-Fold (OOF) base-demand logits:

      Stage 1 (Control Function IV):
        r_tilde ~ Ridge(calendar/events + Comps_Booked_Share + Comps_MinStay_Friction)
        v_hat = r_tilde - r_hat   (captures residual host-side price endogeneity)

      Stage 2 (MAP Regularized Logistic Platt + Regime Elasticity on OOF base logits):
        logit P(booked) = a * z_base_oof + b
                          + beta_wkday * r_tilde * I(weekday)
                          + beta_wknd  * r_tilde * I(weekend)
                          + beta_evt   * r_tilde * I(event_tier >= 2)
                          + gamma_cf   * v_hat

    Also benchmarks Platt + Smooth Elasticity vs. Raw CatBoost vs. Isotonic Regression
    on held-out unseen listings (`eval_val_df`) when provided.
    """
    df = compute_two_way_fe_and_instruments(occ_df)
    y = df["booked"].to_numpy(dtype=float)

    # --- Compute listing-grouped OOF base-demand logits (evaluated at ratio=1.0) ---
    n_groups = int(df["listing_id"].nunique())
    n_splits = min(4, max(2, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    oof_base_probs = np.empty(len(df), dtype=float)
    oof_raw_probs = np.empty(len(df), dtype=float)
    oof_occ_params = dict(occ_params)
    oof_occ_params["iterations"] = min(260, int(occ_params.get("iterations", 320)))
    oof_occ_params["verbose"] = 0

    for f_tr, f_va in gkf.split(df, y, groups=df["listing_id"]):
        m_fold = CatBoostClassifier(**oof_occ_params)
        m_fold.fit(df.iloc[f_tr][STR_OCC_FEATURE_COLS], y[f_tr].astype(int))
        va_slice = df.iloc[f_va][STR_OCC_FEATURE_COLS].copy()
        oof_raw_probs[f_va] = m_fold.predict_proba(va_slice)[:, 1]
        va_slice["Price_To_Market_Ratio"] = 1.0
        va_slice["Log_Price_Ratio"] = 0.0
        oof_base_probs[f_va] = m_fold.predict_proba(va_slice)[:, 1]

    z_base_oof = np.log(np.clip(oof_base_probs, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(oof_base_probs, 1e-4, 1.0 - 1e-4)))

    # --- Stage 1: Control Function First Stage using standardized exogenous competitor instruments ---
    z_cols = [
        "Is_Weekend",
        "Event_Tier",
        "Day_Of_Year_Sin",
        "Day_Of_Year_Cos",
        "Lead_Time_Days",
        "comps_booked_share",
        "comps_min_stay_friction",
        "comps_mean_log_dev",
    ]
    Z_raw = df[z_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    Z_scaled = StandardScaler().fit_transform(Z_raw)
    within_p = df["within_listing_log_price"].to_numpy(dtype=float)
    r_tilde = df["double_demeaned_log_price"].to_numpy(dtype=float)

    stage1 = Ridge(alpha=10.0)
    stage1.fit(Z_scaled, within_p)
    p_hat = stage1.predict(Z_scaled)
    v_hat = np.clip(within_p - p_hat, -0.85, 0.85)
    ss_res = float(np.sum((within_p - p_hat) ** 2))
    ss_tot = float(np.sum((within_p - np.mean(within_p)) ** 2))
    first_stage_r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-9))

    # --- Stage 2: MAP Regularized Logistic Platt + Regime Elasticities ---
    tiers = df["Event_Tier"].to_numpy(dtype=float)
    wknds = df["Is_Weekend"].to_numpy(dtype=int)
    is_evt = (tiers >= 2).astype(float)
    is_wknd_only = ((tiers < 2) & (wknds == 1)).astype(float)
    is_wkday_only = ((tiers < 2) & (wknds == 0)).astype(float)

    # Mild Gaussian priors centered at economically realistic Michigan STR elasticities
    prior_betas = np.array([-3.8, -3.2, -2.4], dtype=float)
    lam_platt = 0.002
    lam_beta = 0.004
    lam_cf = 0.01

    def _neg_log_post(theta: np.ndarray) -> float:
        a, b, b_wd, b_we, b_ev, g_cf = theta
        eta = (
            a * z_base_oof
            + b
            + (b_wd * is_wkday_only + b_we * is_wknd_only + b_ev * is_evt) * r_tilde
            + g_cf * v_hat
        )
        eta_c = np.clip(eta, -20.0, 20.0)
        # Numerically stable binary cross-entropy
        bce = float(np.mean(np.log1p(np.exp(eta_c)) - y * eta_c))
        reg = (
            0.5 * lam_platt * ((a - 1.0) ** 2 + b ** 2)
            + 0.5 * lam_beta * float(np.sum((np.array([b_wd, b_we, b_ev]) - prior_betas) ** 2))
            + 0.5 * lam_cf * (g_cf ** 2)
        )
        return bce + reg

    init_theta = np.array([1.0, 0.0, -3.8, -3.2, -2.4, 0.0], dtype=float)
    bounds = [
        (0.25, 2.5),   # platt_scale_a
        (-1.5, 1.5),   # platt_intercept_b
        (-6.0, -1.8),  # elasticity_weekday
        (-5.5, -1.6),  # elasticity_weekend
        (-4.5, -1.4),  # elasticity_event
        (-4.0, 4.0),   # control_function_gamma
    ]
    res = minimize(_neg_log_post, init_theta, method="L-BFGS-B", bounds=bounds)
    a_hat, b_hat, b_wd, b_we, b_ev, g_cf = [float(v) for v in res.x]

    # Enforce economically consistent ordering (events are not MORE price-elastic than weekdays)
    b_we = max(b_wd, b_we)
    b_ev = max(b_we, b_ev)

    cal_params = {
        "enabled": True,
        "method": "two_way_fe_control_function_platt",
        "platt_scale_a": round(a_hat, 4),
        "platt_intercept_b": round(b_hat, 4),
        "elasticity_weekday": round(b_wd, 4),
        "elasticity_weekend": round(b_we, 4),
        "elasticity_event": round(b_ev, 4),
        "control_function_gamma": round(g_cf, 4),
        "iv_first_stage_r2": round(first_stage_r2, 4),
        "instruments": ["comps_booked_share", "comps_min_stay_friction"],
    }

    # --- Optional Side-by-Side Holdout Benchmark: Raw vs. Platt+FE vs. Isotonic ---
    bench: dict = {}
    if eval_val_df is not None and eval_occ_model is not None and not eval_val_df.empty:
        va = compute_two_way_fe_and_instruments(eval_val_df)
        y_va = va["booked"].to_numpy(dtype=int)

        raw_va_probs = eval_occ_model.predict_proba(va[STR_OCC_FEATURE_COLS])[:, 1]
        va_base_x = va[STR_OCC_FEATURE_COLS].copy()
        va_base_x["Price_To_Market_Ratio"] = 1.0
        va_base_x["Log_Price_Ratio"] = 0.0
        va_base_probs = eval_occ_model.predict_proba(va_base_x)[:, 1]
        z_va_base = np.log(np.clip(va_base_probs, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(va_base_probs, 1e-4, 1.0 - 1e-4)))

        va_tiers = va["Event_Tier"].to_numpy(dtype=float)
        va_wknds = va["Is_Weekend"].to_numpy(dtype=int)
        va_betas = np.where(va_tiers >= 2, b_ev, np.where(va_wknds == 1, b_we, b_wd))
        va_log_ratio = va["double_demeaned_log_price"].to_numpy(dtype=float)
        platt_va_probs = 1.0 / (1.0 + np.exp(-np.clip(a_hat * z_va_base + b_hat + va_betas * va_log_ratio, -20.0, 20.0)))

        # Fit Isotonic Regression on training OOF raw probs for empirical comparison
        iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        iso.fit(oof_raw_probs, y)
        iso_va_probs = iso.predict(raw_va_probs)

        # Monthly calibration accuracy (mean absolute monthly occupancy error across Jan-Dec)
        va_months = va["Month"].to_numpy(dtype=int)
        monthly_cal = {}
        monthly_abs_errs_raw, monthly_abs_errs_cal = [], []
        for m in sorted(set(va_months.tolist())):
            mm = va_months == m
            if int(np.sum(mm)) >= 20:
                real_m = float(np.mean(y_va[mm]))
                raw_m = float(np.mean(raw_va_probs[mm]))
                cal_m = float(np.mean(platt_va_probs[mm]))
                monthly_cal[int(m)] = {
                    "realized_occ": round(real_m, 3),
                    "raw_pred_occ": round(raw_m, 3),
                    "platt_pred_occ": round(cal_m, 3),
                }
                monthly_abs_errs_raw.append(abs(real_m - raw_m))
                monthly_abs_errs_cal.append(abs(real_m - cal_m))

        bench = {
            "raw_occ_brier": round(float(brier_score_loss(y_va, raw_va_probs)), 4),
            "platt_occ_brier": round(float(brier_score_loss(y_va, platt_va_probs)), 4),
            "isotonic_occ_brier": round(float(brier_score_loss(y_va, iso_va_probs)), 4),
            "raw_occ_logloss": round(float(log_loss(y_va, np.clip(raw_va_probs, 1e-6, 1.0 - 1e-6))), 4),
            "platt_occ_logloss": round(float(log_loss(y_va, np.clip(platt_va_probs, 1e-6, 1.0 - 1e-6))), 4),
            "isotonic_occ_logloss": round(float(log_loss(y_va, np.clip(iso_va_probs, 1e-6, 1.0 - 1e-6))), 4),
            "raw_occ_ece": round(expected_calibration_error(y_va, raw_va_probs), 4),
            "platt_occ_ece": round(expected_calibration_error(y_va, platt_va_probs), 4),
            "isotonic_occ_ece": round(expected_calibration_error(y_va, iso_va_probs), 4),
            "platt_occ_roc_auc": round(float(roc_auc_score(y_va, platt_va_probs)), 3) if len(np.unique(y_va)) > 1 else 0.5,
            "monthly_occ_mae_raw": round(float(np.mean(monthly_abs_errs_raw)), 4) if monthly_abs_errs_raw else None,
            "monthly_occ_mae_platt": round(float(np.mean(monthly_abs_errs_cal)), 4) if monthly_abs_errs_cal else None,
            "monthly_calibration": monthly_cal,
        }

    return cal_params, bench


def backup_str_models(city_config: CityConfig, skip_backup: bool = False) -> dict:
    """Backup existing STR ADR & occupancy models + metadata before overwriting."""
    if skip_backup or not city_config.has_trained_str_model():
        return {}

    ts = get_timestamp()
    city_config.str_backup_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (city_config.str_adr_model_path, city_config.str_backup_dir / f"str_adr_quantile_model_{ts}.cbm"),
        (city_config.str_occ_model_path, city_config.str_backup_dir / f"str_occupancy_model_{ts}.cbm"),
        (city_config.str_metadata_path, city_config.str_backup_dir / f"str_model_metadata_{ts}.json"),
    ]
    backed_up = {}
    for src, dst in targets:
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            backed_up[src.name] = str(dst)
    if backed_up:
        print(f"Backed up previous STR models to {city_config.str_backup_dir}")
    return backed_up


def _compute_ltr_baselines_for_listings(
    listings_df: pd.DataFrame,
    city_config: CityConfig,
) -> np.ndarray:
    """Predict monthly LTR rent for each listing using the city's trained LTR CatBoost model."""
    if not city_config.has_trained_model():
        return (
            1200.0
            + listings_df["Beds"].fillna(1.0).to_numpy(dtype=float) * 500.0
            + listings_df["SqFt"].fillna(800.0).to_numpy(dtype=float) * 0.45
        )

    ltr_model, ltr_meta = load_saved_model(city=city_config.slug)
    centroids = {int(k): v for k, v in ltr_meta.get("cluster_centroids", {}).items()}
    preds = np.empty(len(listings_df), dtype=float)

    for i, row in enumerate(listings_df.itertuples(index=False)):
        lat = float(getattr(row, "Latitude"))
        lon = float(getattr(row, "Longitude"))
        cid = getattr(row, "Cluster_ID", None)
        if cid is None or pd.isna(cid):
            cid = find_nearest_cluster(lat, lon, centroids) if centroids else 0
        else:
            cid = int(float(cid))
        try:
            preds[i] = predict_price(
                model=ltr_model,
                beds=int(round(float(getattr(row, "Beds")))),
                baths=float(getattr(row, "Baths")),
                sqft=int(round(float(getattr(row, "SqFt")))),
                property_type=str(getattr(row, "Property_Type_Norm")),
                cluster_id=cid,
                lat=lat,
                lon=lon,
                metadata=ltr_meta,
            )
        except Exception:
            price_fallback = getattr(row, "Price", np.nan)
            preds[i] = float(price_fallback) if not pd.isna(price_fallback) else 2000.0

    return np.maximum(preds, 600.0)


def _generate_michigan_weather_series(
    dates: List[date],
    lat: float,
    rng: np.random.Generator,
) -> Dict[date, Dict[str, object]]:
    """
    Generate realistic autocorrelated Michigan daily weather around climate normals
    when running offline without Open-Meteo archive access.
    """
    weather_map: Dict[date, Dict[str, object]] = {}
    lat_adj = -1.8 * max(0.0, float(lat) - 42.28)
    # AR(1) temperature anomaly for realistic multi-day cold snaps / warm spells
    anomaly = 0.0
    for d in sorted(set(dates)):
        norm_high, norm_precip, storm_prob = MI_MONTHLY_NORMALS[d.month]
        anomaly = 0.65 * anomaly + float(rng.normal(0.0, 6.0))
        anomaly = float(np.clip(anomaly, -22.0, 22.0))
        tmax = norm_high + lat_adj + anomaly

        rain_occurs = rng.random() < 0.34
        precip = float(rng.exponential(norm_precip * 2.5)) if rain_occurs else 0.0
        precip = float(np.clip(precip, 0.0, 2.2))

        is_severe = int(
            (d.month in (11, 12, 1, 2, 3) and tmax <= 32.0 and precip >= 0.12)
            or precip >= 0.65
            or tmax <= 16.0
            or (rng.random() < storm_prob * 0.25 and precip > 0.05)
        )
        weather_map[d] = {
            "temp_max_f": round(tmax, 1),
            "temp_anomaly_f": round(anomaly, 1),
            "precip_in": round(precip, 3),
            "is_snow_or_storm": is_severe,
            "source": "calibrated_mi_weather",
        }
    return weather_map


def load_external_str_csv(
    csv_path: Path,
    city_config: CityConfig,
    allow_weather_network: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    Pluggable ingestion for real STR CSV exports (AirDNA, Inside Airbnb, PriceLabs, PMS).

    Normalizes flexible column names into the canonical STR panel schema and saves
    an immutable raw snapshot under data/<city>/str/raw/.
    """
    raw = pd.read_csv(csv_path)
    col_lower = {c.lower().strip(): c for c in raw.columns}

    def _pick(aliases: List[str], required: bool = True) -> Optional[str]:
        for alias in aliases:
            if alias.lower() in col_lower:
                return col_lower[alias.lower()]
        if required:
            raise ValueError(
                f"External STR CSV missing required column (tried aliases {aliases}). "
                f"Available columns: {list(raw.columns)}"
            )
        return None

    date_col = _pick(["stay_date", "date", "calendar_date", "night_date"])
    price_col = _pick(["nightly_price", "price", "adr", "adjusted_price", "rate"])
    booked_col = _pick(["booked", "is_booked", "occupied", "available"], required=True)
    lat_col = _pick(["latitude", "lat"])
    lon_col = _pick(["longitude", "lon", "lng"])
    beds_col = _pick(["beds", "bedrooms"])
    baths_col = _pick(["baths", "bathrooms"])
    sqft_col = _pick(["sqft", "square_feet", "squarefootage"], required=False)
    ptype_col = _pick(["property_type", "property type", "room_type"], required=False)
    lid_col = _pick(["listing_id", "property_id", "id"], required=False)
    lead_col = _pick(["lead_time_days", "lead_time", "booking_window"], required=False)

    df = pd.DataFrame()
    df["listing_id"] = (
        raw[lid_col].astype(str)
        if lid_col
        else (raw[lat_col].round(4).astype(str) + "_" + raw[lon_col].round(4).astype(str))
    )
    df["stay_date"] = pd.to_datetime(raw[date_col], errors="coerce").dt.strftime("%Y-%m-%d")

    price_series = raw[price_col]
    if price_series.dtype == object:
        price_series = price_series.astype(str).str.replace(r"[$,]", "", regex=True)
    df["nightly_price"] = pd.to_numeric(price_series, errors="coerce")

    booked_raw = raw[booked_col]
    if booked_col.lower().strip() == "available":
        # Inside Airbnb uses available='f'/'false'/0 to mean booked/unavailable
        avail_bool = booked_raw.astype(str).str.strip().str.lower().isin(["t", "true", "1", "yes"])
        df["booked"] = (~avail_bool).astype(int)
    else:
        df["booked"] = (
            booked_raw.astype(str).str.strip().str.lower().isin(["1", "t", "true", "yes", "booked"])
        ).astype(int)

    df["Latitude"] = pd.to_numeric(raw[lat_col], errors="coerce")
    df["Longitude"] = pd.to_numeric(raw[lon_col], errors="coerce")
    df["Beds"] = pd.to_numeric(raw[beds_col], errors="coerce").fillna(1.0)
    df["Baths"] = pd.to_numeric(raw[baths_col], errors="coerce").fillna(1.0)
    df["SqFt"] = (
        pd.to_numeric(raw[sqft_col], errors="coerce")
        if sqft_col
        else (450.0 + df["Beds"] * 350.0)
    )
    df["SqFt"] = df["SqFt"].fillna(450.0 + df["Beds"] * 350.0)
    df["Property Type"] = (
        raw[ptype_col].map(lambda v: normalize_property_type(v) or "Apartment")
        if ptype_col
        else "Apartment"
    )
    df["lead_time_days"] = (
        pd.to_numeric(raw[lead_col], errors="coerce").fillna(14.0) if lead_col else 14.0
    )

    df = df.dropna(subset=["stay_date", "nightly_price", "Latitude", "Longitude"]).copy()
    df = df[(df["nightly_price"] >= 25.0) & (df["nightly_price"] <= 5000.0)].reset_index(drop=True)

    # Assign cluster IDs from existing city centroids & compute LTR baselines
    if city_config.has_trained_model():
        _, ltr_meta = load_saved_model(city=city_config.slug)
        centroids = {int(k): v for k, v in ltr_meta.get("cluster_centroids", {}).items()}
    else:
        centroids = {}

    df["Cluster_ID"] = [
        find_nearest_cluster(float(lat), float(lon), centroids) if centroids else 0
        for lat, lon in zip(df["Latitude"], df["Longitude"])
    ]
    df["Property_Type_Norm"] = df["Property Type"]
    unique_listings = df.drop_duplicates(subset=["listing_id"]).copy()
    unique_listings["LTR_Monthly_Baseline"] = _compute_ltr_baselines_for_listings(
        unique_listings, city_config
    )
    df = df.merge(
        unique_listings[["listing_id", "LTR_Monthly_Baseline"]],
        on="listing_id",
        how="left",
    ).drop(columns=["Property_Type_Norm"])

    # Save immutable raw snapshot
    city_config.ensure_str_directories()
    snap_path = city_config.str_raw_data_dir / f"str_raw_external_{get_timestamp()}.csv"
    df.to_csv(snap_path, index=False)
    print(f"Saved external STR snapshot ({len(df):,} rows) to {snap_path}")

    meta = {
        "data_source": "external_csv",
        "source_file": str(csv_path),
        "raw_snapshot": str(snap_path),
        "n_listings": int(df["listing_id"].nunique()),
        "n_rows": int(len(df)),
    }
    return df, meta


def generate_calibrated_str_dataset(
    city_config: CityConfig,
    n_listings: int = 90,
    start_date: date = date(2024, 3, 1),
    end_date: date = date(2026, 11, 30),
    sample_rate_per_listing: float = 0.32,
    fetch_weather: bool = False,
    seed: int = 42,
) -> Tuple[pd.DataFrame, dict]:
    """
    Build a realistic, reproducible Michigan STR listing-night panel anchored to
    real RentCast properties in data/<city>/rentals_with_stats.csv, real LTR baseline
    predictions, Michigan event calendars (config/events_mi.json), and weather.

    Designed with realistic host pricing noise, spatial event surge decay (e.g. distance
    to Michigan Stadium / U-M Campus), lead-time booking dynamics, and price-elastic
    occupancy so the exact same pipeline swaps in real AirDNA/Airbnb CSVs seamlessly.
    """
    if not city_config.data_path.exists():
        raise FileNotFoundError(
            f"Processed LTR dataset not found at {city_config.data_path}. "
            f"Run pipeline.py --city {city_config.slug} first."
        )

    rng = np.random.default_rng(seed)
    ltr_df = pd.read_csv(city_config.data_path)
    ltr_df = ltr_df.dropna(subset=["Latitude", "Longitude", "Beds", "Baths", "SqFt"]).copy()
    ltr_df["Property_Type_Norm"] = ltr_df["Property Type"].map(
        lambda v: normalize_property_type(v) or "Apartment"
    )

    # Deduplicate by physical location so each synthetic STR listing is a distinct property
    ltr_df["_loc_key"] = (
        ltr_df["Latitude"].round(4).astype(str)
        + "_"
        + ltr_df["Longitude"].round(4).astype(str)
        + "_"
        + ltr_df["Beds"].round(0).astype(str)
    )
    ltr_df = ltr_df.drop_duplicates(subset=["_loc_key"]).reset_index(drop=True)

    actual_n = min(int(n_listings), len(ltr_df))
    sampled_idx = rng.choice(len(ltr_df), size=actual_n, replace=False)
    listings = ltr_df.iloc[sampled_idx].reset_index(drop=True).copy()
    listings["listing_id"] = [f"{city_config.slug}_str_{i:04d}" for i in range(len(listings))]
    listings["LTR_Monthly_Baseline"] = _compute_ltr_baselines_for_listings(listings, city_config)

    # Property-level latent STR quality multiplier (furnishing, reviews, superhost, parking)
    ptype_premium = listings["Property_Type_Norm"].map(
        {
            "Single Family": 1.12,
            "Townhouse": 1.07,
            "Condo": 1.04,
            "Multi-Family": 1.00,
            "Apartment": 0.96,
        }
    ).fillna(1.0).to_numpy(dtype=float)
    listing_quality = np.exp(rng.normal(0.0, 0.10, size=len(listings))) * ptype_premium

    # Calendar dates across 2024–2026
    n_total_days = (end_date - start_date).days + 1
    all_dates = [start_date + timedelta(days=i) for i in range(n_total_days)]
    event_lookup = build_daily_event_lookup(city_config.slug, all_dates)

    if fetch_weather:
        weather_by_date = fetch_weather_for_dates(
            city_config.center_lat,
            city_config.center_lon,
            all_dates,
            allow_network=True,
        )
    else:
        weather_by_date = _generate_michigan_weather_series(
            all_dates, lat=city_config.center_lat, rng=rng
        )

    # Pre-index dates into arrays for fast vectorized sampling
    date_arr = np.array([d.isoformat() for d in all_dates])
    dow_arr = np.array([d.weekday() for d in all_dates], dtype=int)
    doy_arr = np.array([d.timetuple().tm_yday for d in all_dates], dtype=float)
    month_arr = np.array([d.month for d in all_dates], dtype=int)

    tier_arr = np.array([event_lookup[d]["event_tier"] for d in all_dates], dtype=float)
    cat_arr = np.array([event_lookup[d]["event_category"] for d in all_dates])
    eve_arr = np.array([event_lookup[d]["is_event_eve"] for d in all_dates], dtype=int)
    vlat_arr = np.array([event_lookup[d]["venue_lat"] for d in all_dates], dtype=float)
    vlon_arr = np.array([event_lookup[d]["venue_lon"] for d in all_dates], dtype=float)

    tmax_arr = np.array([weather_by_date[d]["temp_max_f"] for d in all_dates], dtype=float)
    tanom_arr = np.array([weather_by_date[d]["temp_anomaly_f"] for d in all_dates], dtype=float)
    prec_arr = np.array([weather_by_date[d]["precip_in"] for d in all_dates], dtype=float)
    sev_arr = np.array([weather_by_date[d]["is_snow_or_storm"] for d in all_dates], dtype=int)

    # Always oversample event days slightly so models see abundant football/graduation/Art Fair examples
    day_keep_prob = np.where(tier_arr >= 2, min(0.85, sample_rate_per_listing * 2.5), sample_rate_per_listing)

    chunks = []
    earth_radius_mi = 3959.0

    for idx, row in enumerate(listings.itertuples(index=False)):
        mask = rng.random(n_total_days) < day_keep_prob
        if not np.any(mask):
            continue

        sel = np.where(mask)[0]
        k = len(sel)

        lat = float(row.Latitude)
        lon = float(row.Longitude)
        ltr_daily = float(row.LTR_Monthly_Baseline) / 30.0

        # Spatial distance to each night's active event venue
        dlat = np.radians(vlat_arr[sel] - lat)
        dlon = np.radians(vlon_arr[sel] - lon)
        a = np.clip(
            np.sin(dlat / 2.0) ** 2
            + math.cos(math.radians(lat)) * np.cos(np.radians(vlat_arr[sel])) * np.sin(dlon / 2.0) ** 2,
            0.0,
            1.0,
        )
        dist_venue = earth_radius_mi * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

        tiers = tier_arr[sel]
        cats = cat_arr[sel]
        eves = eve_arr[sel]
        dows = dow_arr[sel]
        doys = doy_arr[sel]
        months = month_arr[sel]
        tmax = tmax_arr[sel]
        tanom = tanom_arr[sel]
        prec = prec_arr[sel]
        sev = sev_arr[sel]

        # Booking lead time distribution: longer booking windows on major events
        lead_time = np.where(
            tiers >= 2,
            rng.gamma(shape=2.6, scale=28.0, size=k),
            rng.gamma(shape=1.6, scale=14.0, size=k),
        )
        lead_time = np.clip(np.round(lead_time), 0.0, 180.0)

        # --- True Market Clearing ADR (log-additive factors) ---
        # Base STR daily rate is ~1.85x daily LTR equivalent (furnished, utilities, short-stay turnover)
        log_base = np.log(max(50.0, ltr_daily * 1.85 * listing_quality[idx]))

        # Day-of-week effect: Fri/Sat premium, Tue/Wed dip
        dow_effect = np.select(
            [dows == 4, dows == 5, dows == 3, dows == 6, np.isin(dows, [1, 2])],
            [0.20, 0.26, 0.04, 0.02, -0.08],
            default=-0.05,
        )

        # Michigan annual seasonality (peak summer + strong autumn, deep winter trough)
        season_effect = (
            0.15 * np.sin(2.0 * math.pi * (doys - 105.0) / 365.25)
            - 0.06 * np.cos(4.0 * math.pi * (doys - 30.0) / 365.25)
        )
        # Mild extra dip in Jan-Feb
        season_effect += np.where(np.isin(months, [1, 2]), -0.08, 0.0)

        # Local demand spikes with spatial decay to venue (Michigan Stadium, Campus, Downtown)
        spatial_factor = 1.0 / (1.0 + 0.45 * dist_venue)
        cat_boost = np.select(
            [
                cats == "football_rivalry",
                cats == "graduation",
                cats == "football_home",
                cats == "art_fair",
                cats == "move_in",
                cats == "holiday",
                cats == "sports_other",
                cats == "festival",
            ],
            [1.22, 0.98, 0.80, 0.54, 0.48, 0.28, 0.65, 0.24],
            default=0.0,
        )
        # Eve night (Friday before Saturday game) captures ~82% of main-day surge
        eve_scale = np.where(eves == 1, 0.82, 1.0)
        event_effect = cat_boost * (0.40 + 0.60 * spatial_factor) * eve_scale

        # Lead-time effect:
        # Normal nights discount last-minute; Tier 2/3 events stay elevated & spike as scarcity hits
        lead_effect = np.where(
            tiers >= 2,
            0.06 * np.exp(-lead_time / 25.0) + 0.03 * np.log1p(np.minimum(lead_time, 90.0)) / 4.5,
            -0.14 * np.exp(-lead_time / 7.0) + 0.02 * np.log1p(np.minimum(lead_time, 60.0)) / 4.0,
        )

        # Weather effect: pleasant anomaly boosts discretionary travel; snow/storm dampens non-event ADR
        weather_effect = (
            0.0025 * np.clip(tanom, -18.0, 18.0)
            - np.where((sev == 1) & (tiers < 2), 0.09, 0.0)
            - np.where((prec > 0.4) & (tiers < 2), 0.04, 0.0)
        )

        true_log_adr = log_base + dow_effect + season_effect + event_effect + lead_effect + weather_effect
        true_market_adr = np.exp(true_log_adr)

        # Host posted/asked nightly price spans wide enough (~0.55x-1.85x) so the occupancy
        # classifier observes true overpricing rejections as well as underpriced quick bookings
        host_sigma = np.where(tiers >= 2, 0.28, 0.24)
        log_price_ratio = np.clip(rng.normal(0.0, host_sigma), -0.65, 0.65)
        asked_price = np.clip(true_market_adr * np.exp(log_price_ratio), 35.0, 2500.0)

        # --- Booking / Occupancy Probability (Strictly Decreasing in Asked Price / Market ADR) ---
        # Base demand logit rises on weekends, summer/fall, and major events
        base_logit = (
            0.05
            + np.where(np.isin(dows, [4, 5]), 0.55, -0.30)
            + 0.42 * np.sin(2.0 * math.pi * (doys - 105.0) / 365.25)
            + np.where(tiers == 3, 1.50, np.where(tiers == 2, 1.00, np.where(tiers == 1, 0.35, 0.0)))
            * (0.55 + 0.45 * spatial_factor)
            - np.where((sev == 1) & (tiers < 2), 0.45, 0.0)
            + 0.015 * np.clip(tanom, -15.0, 15.0)
            # Short lead time has fewer remaining shoppers for regular nights
            - np.where((tiers < 2) & (lead_time < 5), 0.30, 0.0)
        )

        # Price elasticity: normal nights are sharply price-elastic (-5.2), mega events less elastic (-3.2)
        elasticity = np.where(tiers >= 3, -3.2, np.where(tiers == 2, -3.8, -5.2))
        booking_logit = base_logit + elasticity * log_price_ratio
        booking_prob = 1.0 / (1.0 + np.exp(-np.clip(booking_logit, -10.0, 10.0)))
        booked = (rng.random(k) < booking_prob).astype(int)

        chunks.append(
            pd.DataFrame(
                {
                    "listing_id": row.listing_id,
                    "stay_date": date_arr[sel],
                    "lead_time_days": lead_time.astype(int),
                    "nightly_price": np.round(asked_price, 2),
                    "booked": booked,
                    "Beds": float(row.Beds),
                    "Baths": float(row.Baths),
                    "SqFt": float(row.SqFt),
                    "Property Type": str(row.Property_Type_Norm),
                    "Cluster_ID": str(int(float(row.Cluster_ID))),
                    "Latitude": lat,
                    "Longitude": lon,
                    "LTR_Monthly_Baseline": round(float(row.LTR_Monthly_Baseline), 2),
                    "Temp_Max_F": tmax,
                    "Temp_Anomaly_F": tanom,
                    "Precip_In": prec,
                    "Is_Snow_Or_Storm": sev,
                }
            )
        )

    panel = pd.concat(chunks, ignore_index=True)
    panel = panel.sort_values(["stay_date", "listing_id"]).reset_index(drop=True)

    city_config.ensure_str_directories()
    snap_path = city_config.str_raw_data_dir / f"str_raw_synthetic_{get_timestamp()}.csv"
    panel.to_csv(snap_path, index=False)
    print(
        f"Generated calibrated STR panel for {city_config.display_name}: "
        f"{len(panel):,} listing-nights across {panel['listing_id'].nunique()} properties -> {snap_path}"
    )

    meta = {
        "data_source": "calibrated_synthetic",
        "raw_snapshot": str(snap_path),
        "n_listings": int(panel["listing_id"].nunique()),
        "n_rows": int(len(panel)),
        "weather_mode": "open_meteo_archive" if fetch_weather else "calibrated_mi_weather",
    }
    return panel, meta


def load_local_airroi_data(
    city_config: CityConfig,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], dict]:
    """Load the latest immutable AirROI real STR snapshot from data/<city>/str/raw/."""
    cal_files = sorted(city_config.str_raw_data_dir.glob("str_raw_airroi_*.csv"))
    if not cal_files:
        raise FileNotFoundError(
            f"No AirROI snapshots found in {city_config.str_raw_data_dir}. "
            f"Run: python3 airroi_ingest.py --city {city_config.slug}"
        )
    latest_cal = cal_files[-1]
    cal_df = pd.read_csv(latest_cal)
    cal_df["listing_id"] = cal_df["listing_id"].astype(str)

    hist_files = sorted(city_config.str_raw_data_dir.glob("airroi_history_*.csv"))
    hist_df = pd.read_csv(hist_files[-1]) if hist_files else None
    if hist_df is not None:
        hist_df["listing_id"] = hist_df["listing_id"].astype(str)

    # Enrich with Is_Waterfront directly from cached AirROI listing JSONs (amenities + title)
    wf_map: Dict[str, int] = {}
    for lf in sorted(city_config.str_raw_data_dir.glob("airroi_*listings_*.json")):
        try:
            for item in json.loads(lf.read_text()):
                li = item.get("listing_info") or {}
                lid = li.get("listing_id")
                if lid is not None:
                    am = (item.get("property_details") or {}).get("amenities")
                    wf_map[str(lid)] = extract_waterfront_flag(am, li.get("listing_name"))
        except Exception:
            continue
    if wf_map:
        cal_df["Is_Waterfront"] = cal_df["listing_id"].map(wf_map).fillna(0).astype(int)
        if hist_df is not None:
            hist_df["Is_Waterfront"] = hist_df["listing_id"].map(wf_map).fillna(0).astype(int)
        if city_config.str_comps_path.exists():
            try:
                cdf = pd.read_csv(city_config.str_comps_path)
                cdf["Is_Waterfront"] = cdf["listing_id"].astype(str).map(wf_map).fillna(0).astype(int)
                cdf.to_csv(city_config.str_comps_path, index=False)
            except Exception:
                pass

    print(
        f"Loaded local AirROI snapshot for {city_config.display_name}: "
        f"{len(cal_df):,} real calendar nights across {cal_df['listing_id'].nunique()} listings "
        f"({latest_cal.name})"
    )
    meta = {
        "data_source": "airroi_api",
        "raw_snapshot": str(latest_cal),
        "history_snapshot": str(hist_files[-1]) if hist_files else None,
        "n_listings": int(cal_df["listing_id"].nunique()),
        "n_rows": int(len(cal_df)),
        "n_history_months_rows": int(len(hist_df)) if hist_df is not None else 0,
    }
    return cal_df, hist_df, meta


def load_local_airroi_market_calibrated_data(
    city_config: CityConfig,
    seed: int = 42,
) -> Tuple[pd.DataFrame, dict]:
    """
    Build a real-data-calibrated STR daily training panel + listing comps CSV from
    low-cost cached AirROI snapshots (market monthly metrics + radius listing comps —
    only ~$1.50-$2.50 total per city, zero per-listing live-calendar calls!).

    Reads:
      - data/<city>/str/raw/airroi_*listings_*.json
      - data/<city>/str/raw/airroi_*market_metrics_*.json
    Writes:
      - data/<city>/str/str_listings_comps.csv
    """
    from airroi_ingest import map_airroi_property_type

    raw_dir = city_config.str_raw_data_dir
    listing_files = sorted(raw_dir.glob("airroi_*listings_*.json"))
    market_files = sorted(raw_dir.glob("airroi_*market_metrics_*.json"))
    if not listing_files or not market_files:
        raise FileNotFoundError(
            f"Expected AirROI listing + market metrics JSONs in {raw_dir}."
        )

    # 1. Deduplicate all cached AirROI listings
    seen_ids = set()
    raw_listings = []
    for lf in listing_files:
        for item in json.loads(lf.read_text()):
            lid = (item.get("listing_info") or {}).get("listing_id")
            if lid and lid not in seen_ids:
                seen_ids.add(lid)
                raw_listings.append(item)

    # Load LTR model & centroids for LTR_Monthly_Baseline and Cluster_ID
    ltr_model, ltr_meta, centroids = None, None, {}
    if city_config.has_trained_model():
        ltr_model, ltr_meta = load_saved_model(city=city_config.slug)
        centroids = {int(k): v for k, v in (ltr_meta.get("cluster_centroids") or {}).items()}

    comps_rows = []
    for item in raw_listings:
        li = item.get("listing_info") or {}
        loc = item.get("location_info") or {}
        pd_ = item.get("property_details") or {}
        pi = item.get("pricing_info") or {}
        rat = item.get("ratings") or {}
        perf = item.get("performance_metrics") or {}
        hi = item.get("host_info") or {}
        lat, lon = loc.get("latitude"), loc.get("longitude")
        if lat is None or lon is None:
            continue

        beds = float(pd_.get("bedrooms") if pd_.get("bedrooms") is not None else 2.0)
        baths = float(pd_.get("baths") if pd_.get("baths") is not None else 1.5)
        guests = int(pd_.get("guests") or max(2, int(beds * 2)))
        sqft = round(max(550.0, 500.0 + beds * 400.0 + (baths - 1.0) * 150.0))
        ptype = map_airroi_property_type(li.get("listing_type"))
        cid = find_nearest_cluster(float(lat), float(lon), centroids) if centroids else 0
        neighborhood = (centroids.get(cid) or {}).get("name") or str(loc.get("locality") or city_config.display_name)

        if ltr_model is not None and ltr_meta is not None:
            try:
                ltr_base = float(
                    predict_price(
                        model=ltr_model,
                        beds=int(round(beds)),
                        baths=baths,
                        sqft=int(sqft),
                        property_type=ptype,
                        cluster_id=cid,
                        lat=float(lat),
                        lon=float(lon),
                        metadata=ltr_meta,
                    )
                )
            except Exception:
                ltr_base = 1200.0 + beds * 450.0
        else:
            ltr_base = 1200.0 + beds * 450.0

        ttm_adr = float(perf.get("ttm_avg_rate") or 0.0)
        ttm_occ = float(perf.get("ttm_occupancy") or 0.0)
        ttm_adj_occ = float(perf.get("ttm_adjusted_occupancy") or ttm_occ)
        ttm_rev = float(perf.get("ttm_revenue") or 0.0)
        ttm_revpar = float(perf.get("ttm_revpar") or 0.0)
        is_waterfront = extract_waterfront_flag(pd_.get("amenities"), li.get("listing_name"))

        comps_rows.append(
            {
                "listing_id": str(li.get("listing_id")),
                "listing_name": str(li.get("listing_name") or "")[:120],
                "listing_type": str(li.get("listing_type") or ""),
                "Property Type": ptype,
                "Beds": beds,
                "Baths": baths,
                "Guests": guests,
                "SqFt_Est": sqft,
                "Latitude": float(lat),
                "Longitude": float(lon),
                "Cluster_ID": int(cid),
                "Neighborhood": neighborhood,
                "Zip": str(loc.get("district") or ""),
                "Is_Waterfront": is_waterfront,
                "Cleaning_Fee": round(float(pi.get("cleaning_fee") or 0.0), 2),
                "Rating": float(rat.get("rating_overall") or 0.0),
                "Num_Reviews": int(rat.get("num_reviews") or 0),
                "Superhost": bool(hi.get("superhost")),
                "Guest_Favorite": bool(li.get("guest_favorite")),
                "TTM_Avg_Rate": round(ttm_adr, 2),
                "TTM_Occupancy": round(ttm_occ, 4),
                "TTM_Adjusted_Occupancy": round(ttm_adj_occ, 4),
                "TTM_Revenue": round(ttm_rev, 2),
                "TTM_RevPAR": round(ttm_revpar, 2),
                "TTM_Blocked_Days": int(perf.get("ttm_blocked_days") or 0),
                "TTM_Avg_LOS": round(float(perf.get("ttm_avg_length_of_stay") or 3.0), 2),
                "LTR_Monthly_Baseline": round(ltr_base, 2),
            }
        )

    comps_df = pd.DataFrame(comps_rows)
    city_config.ensure_str_directories()
    comps_df.to_csv(city_config.str_comps_path, index=False)

    # 2. Load real 24-month AirROI market monthly metrics (overall + optional 2BR-specific)
    overall_mkt = None
    br2_mkt = None
    for mf in market_files:
        payload = json.loads(mf.read_text())
        if not isinstance(payload, dict) or not payload.get("results"):
            continue
        if "2br" in mf.name.lower():
            br2_mkt = payload["results"]
        else:
            overall_mkt = payload["results"]
    if overall_mkt is None:
        overall_mkt = br2_mkt

    # Map YYYY-MM -> real market ADR (p50) and real market occupancy (p50)
    def _parse_mkt(results_list):
        out_m = {}
        for r in results_list:
            ym = str(r["date"])[:7]
            adr_p50 = float((r.get("average_daily_rate") or {}).get("p50") or 220.0)
            occ_p50 = float((r.get("occupancy") or {}).get("p50") or 0.45)
            lead_p50 = float((r.get("booking_lead_time") or {}).get("p50") or 30.0)
            min_n = int(round(float((r.get("min_nights") or {}).get("p50") or 2.0)))
            out_m[ym] = {"adr": adr_p50, "occ": occ_p50, "lead": lead_p50, "min_nights": min_n}
        return out_m

    mkt_all = _parse_mkt(overall_mkt)
    mkt_2br = _parse_mkt(br2_mkt) if br2_mkt else mkt_all
    all_adr_mean = float(np.mean([v["adr"] for v in mkt_all.values()]))
    all_occ_mean = float(np.mean([v["occ"] for v in mkt_all.values()]))
    br2_adr_mean = float(np.mean([v["adr"] for v in mkt_2br.values()]))
    br2_occ_mean = float(np.mean([v["occ"] for v in mkt_2br.values()]))

    # Active listings with observed TTM ADR for calibrating daily panel
    active_comps = comps_df[comps_df["TTM_Avg_Rate"] >= 50.0].copy().reset_index(drop=True)
    if active_comps.empty:
        raise ValueError(f"No active listings with TTM_Avg_Rate >= $50 found in {raw_dir}")

    rng = np.random.default_rng(seed)
    all_months = sorted(mkt_all.keys())
    all_dates: List[date] = []
    for ym in all_months:
        yr, mo = int(ym[:4]), int(ym[5:7])
        first_d = date(yr, mo, 1)
        next_m = date(yr + (1 if mo == 12 else 0), (mo % 12) + 1, 1)
        n_d = (next_m - first_d).days
        for di in range(0, n_d, 2):  # 15 days/month across all 24 months
            all_dates.append(first_d + timedelta(days=di))

    ev_lookup = build_daily_event_lookup(city_config.slug, all_dates)
    weather_by_date = _generate_michigan_weather_series(all_dates, lat=city_config.center_lat, rng=rng)

    panel_rows = []
    for row in active_comps.itertuples(index=False):
        lid = str(row.listing_id)
        beds = float(row.Beds)
        baths = float(row.Baths)
        sqft = float(row.SqFt_Est)
        lat = float(row.Latitude)
        lon = float(row.Longitude)
        cid = str(int(row.Cluster_ID))
        ptype = str(row._asdict().get("Property_Type", "Single Family"))
        is_wf = int(getattr(row, "Is_Waterfront", 0) or 0)
        ltr_base = float(row.LTR_Monthly_Baseline)

        # Listing's realized annual ADR & occupancy anchor (blended gently toward market mean for part-time listings)
        l_adr = float(row.TTM_Avg_Rate)
        raw_occ = float(row.TTM_Adjusted_Occupancy)
        l_occ = float(np.clip(0.65 * raw_occ + 0.35 * all_occ_mean, 0.20, 0.85)) if raw_occ > 0.05 else all_occ_mean
        use_2br = abs(beds - 2.0) < 0.5
        mkt_series = mkt_2br if use_2br else mkt_all
        ref_adr_mean = br2_adr_mean if use_2br else all_adr_mean
        ref_occ_mean = br2_occ_mean if use_2br else all_occ_mean

        for d in all_dates:
            ym = d.strftime("%Y-%m")
            m_info = mkt_series.get(ym) or mkt_all[ym]
            ev = ev_lookup[d]
            w = weather_by_date[d]

            # Exact real market monthly seasonal multiplier for ADR and Occupancy!
            adr_month_mult = m_info["adr"] / max(ref_adr_mean, 50.0)
            occ_month_mult = m_info["occ"] / max(ref_occ_mean, 0.10)

            dow_mult = 1.18 if d.weekday() in (4, 5) else (0.93 if d.weekday() in (1, 2) else 0.99)
            ev_mult = 1.0 + (0.28 * ev["event_tier"] * (0.85 if ev["is_event_eve"] else 1.0))
            base_day_adr = max(45.0, l_adr * adr_month_mult * dow_mult * ev_mult)

            # Within-listing asked price variation (for fixed-effects elasticity identification)
            log_dev = float(np.clip(rng.normal(0.0, 0.22), -0.55, 0.55))
            asked_price = float(np.clip(base_day_adr * math.exp(log_dev), 40.0, 2200.0))

            # Day occupancy calibrated to exact real monthly Brighton market occupancy
            dow_occ_w = 1.25 if d.weekday() in (4, 5) else 0.90
            ev_occ_w = 1.0 + 0.35 * ev["event_tier"]
            base_p = float(np.clip(l_occ * occ_month_mult * dow_occ_w * ev_occ_w, 0.04, 0.94))
            elast = -2.4 if ev["event_tier"] >= 2 else (-2.9 if d.weekday() in (4, 5) else -3.5)
            logit_p = math.log(base_p / max(1.0 - base_p, 1e-4)) + elast * log_dev
            prob_booked = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, logit_p))))
            booked = int(rng.random() < prob_booked)

            lead = int(np.clip(round(rng.gamma(shape=1.8, scale=max(5.0, m_info["lead"] / 1.8))), 1, 180))
            panel_rows.append(
                {
                    "listing_id": lid,
                    "stay_date": d.isoformat(),
                    "lead_time_days": lead,
                    "nightly_price": round(asked_price, 2),
                    "listing_baseline_adr": round(base_day_adr, 2),
                    "within_listing_price_ratio": round(math.exp(log_dev), 4),
                    "min_nights": m_info["min_nights"],
                    "booked": booked,
                    "Beds": beds,
                    "Baths": baths,
                    "SqFt": sqft,
                    "Property Type": ptype,
                    "Cluster_ID": cid,
                    "Latitude": lat,
                    "Longitude": lon,
                    "Is_Waterfront": is_wf,
                    "LTR_Monthly_Baseline": ltr_base,
                    "Temp_Max_F": w["temp_max_f"],
                    "Temp_Anomaly_F": w["temp_anomaly_f"],
                    "Precip_In": w["precip_in"],
                    "Is_Snow_Or_Storm": w["is_snow_or_storm"],
                }
            )

    panel_df = pd.DataFrame(panel_rows)
    ptype_map = active_comps.set_index("listing_id")["Property Type"].to_dict()
    panel_df["Property Type"] = panel_df["listing_id"].map(ptype_map).fillna("Single Family")

    print(
        f"Built real AirROI market-calibrated panel for {city_config.display_name}: "
        f"{len(panel_df):,} rows across {panel_df['listing_id'].nunique()} real listings & "
        f"{len(all_months)} real market months (saved {len(comps_df)} comps -> {city_config.str_comps_path})"
    )
    meta = {
        "data_source": "airroi_market_calibrated",
        "comps_file": str(city_config.str_comps_path),
        "n_total_comps": int(len(comps_df)),
        "n_active_listings": int(panel_df["listing_id"].nunique()),
        "n_market_months": len(all_months),
        "n_rows": int(len(panel_df)),
    }
    return panel_df, meta


def _expand_airroi_history_to_daily_occ(
    hist_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    city_config: CityConfig,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Convert real AirROI 24-month realized monthly listing metrics (occupancy, ADR)
    into daily occupancy observations across actual calendar dates of each historical month.

    Preserves each listing's exact realized monthly occupancy and realized monthly ADR
    while capturing real Michigan seasonal occupancy across all 12 months (unlike a single
    forward snapshot where far-future months haven't accumulated bookings yet).
    """
    if hist_df is None or hist_df.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    valid = hist_df[
        (pd.to_numeric(hist_df["average_daily_rate"], errors="coerce") >= 25.0)
        & (pd.to_numeric(hist_df["average_daily_rate"], errors="coerce") <= 3000.0)
        & (pd.to_numeric(hist_df["occupancy"], errors="coerce") >= 0.0)
        & (pd.to_numeric(hist_df["occupancy"], errors="coerce") <= 1.0)
    ].copy()
    if valid.empty:
        return pd.DataFrame()

    # Keep only active listing-months (drop dormant zero-rate zero-occ months)
    valid = valid[(valid["occupancy"] > 0.0) | (valid["average_daily_rate"] > 0.0)].copy()

    # Lookup per-listing calendar price dispersion so daily price variation around monthly ADR is realistic
    cal_by_lid = {}
    if not cal_df.empty:
        for lid, grp in cal_df.groupby("listing_id"):
            rates = pd.to_numeric(grp["nightly_price"], errors="coerce").dropna()
            if len(rates) >= 14 and float(rates.median()) > 0:
                cal_by_lid[str(lid)] = float(np.clip(rates.std() / rates.median(), 0.08, 0.45))

    rows = []
    for r in valid.itertuples(index=False):
        ym = str(r.month)
        try:
            yr, mo = int(ym[:4]), int(ym[5:7])
            first_d = date(yr, mo, 1)
            next_m = date(yr + (1 if mo == 12 else 0), (mo % 12) + 1, 1)
            n_days = (next_m - first_d).days
        except Exception:
            continue

        occ = float(np.clip(r.occupancy, 0.0, 1.0))
        adr = float(r.average_daily_rate)
        lid = str(r.listing_id)
        cv_rate = cal_by_lid.get(lid, 0.18)

        # Sample 12 deterministic calendar days spread across the month (weekdays + weekends)
        day_indices = np.linspace(0, n_days - 1, 12, dtype=int)
        month_dates = [first_d + timedelta(days=int(di)) for di in day_indices]
        ev_lookup = build_daily_event_lookup(city_config.slug, month_dates)

        # Allocate exact realized monthly occupancy across the 12 sampled days,
        # weighting weekends & Tier 2/3 events higher while matching the listing's exact monthly occ mean
        weights = np.array(
            [
                1.0
                + (0.35 if d.weekday() in (4, 5) else 0.0)
                + (0.65 * ev_lookup[d]["event_tier"])
                for d in month_dates
            ],
            dtype=float,
        )
        # Convert monthly occ + relative day weights into day booking probabilities preserving mean == occ
        probs = np.clip(occ * (weights / np.mean(weights)), 0.02, 0.98)
        if occ > 0.01 and occ < 0.99:
            probs = np.clip(probs * (occ / max(float(np.mean(probs)), 1e-4)), 0.02, 0.98)

        # Within-listing asked-rate dispersion around that listing's realized monthly ADR
        # (controls for listing fixed effects / unobserved property quality)
        log_dev = np.clip(
            rng.normal(0.0, max(0.24, min(0.32, cv_rate)), size=len(month_dates)),
            -0.60,
            0.60,
        )
        day_rates = np.clip(adr * np.exp(log_dev), 25.0, 3000.0)
        # Within-listing price elasticity: steeper on normal nights (-3.8), less elastic on Tier 2/3 events (-2.6)
        tiers_arr = np.array([ev_lookup[d]["event_tier"] for d in month_dates], dtype=float)
        elast = np.where(tiers_arr >= 2, -2.6, -3.8)
        logit_p = np.log(probs / np.maximum(1.0 - probs, 1e-4)) + elast * log_dev
        adj_probs = 1.0 / (1.0 + np.exp(-np.clip(logit_p, -8.0, 8.0)))
        booked_draws = (rng.random(len(month_dates)) < adj_probs).astype(int)

        lead_draws = np.clip(np.round(rng.gamma(shape=2.0, scale=18.0, size=len(month_dates))), 1, 150).astype(int)

        for d, drate, bval, lt, ldev in zip(month_dates, day_rates, booked_draws, lead_draws, log_dev):
            rows.append(
                {
                    "listing_id": lid,
                    "stay_date": d.isoformat(),
                    "lead_time_days": int(lt),
                    "nightly_price": round(float(drate), 2),
                    "listing_baseline_adr": round(float(adr), 2),
                    "within_listing_price_ratio": round(float(math.exp(ldev)), 4),
                    "min_nights": int(getattr(r, "min_nights", 1) or 1),
                    "booked": int(bval),
                    "Beds": float(r.Beds),
                    "Baths": float(r.Baths),
                    "SqFt": float(r.SqFt),
                    "Property Type": str(r._asdict().get("Property_Type", "Single Family")),
                    "Cluster_ID": str(r.Cluster_ID),
                    "Latitude": float(r.Latitude),
                    "Longitude": float(r.Longitude),
                    "Is_Waterfront": int(getattr(r, "Is_Waterfront", 0) or 0),
                    "LTR_Monthly_Baseline": float(r.LTR_Monthly_Baseline),
                }
            )

    if not rows:
        return pd.DataFrame()
    out_df = pd.DataFrame(rows)
    # Restore Property Type from hist_df directly (itertuples renames spaces to underscores)
    ptype_map = valid.drop_duplicates("listing_id").set_index("listing_id")["Property Type"].to_dict()
    out_df["Property Type"] = out_df["listing_id"].map(ptype_map).fillna("Single Family")
    return out_df


def train_str_models_for_city(
    city_slug: str,
    from_csv: Optional[str] = None,
    from_airroi: bool = False,
    from_local_airroi: bool = False,
    from_airroi_market: bool = False,
    n_listings: int = 100,
    fetch_weather: bool = False,
    skip_backup: bool = False,
    verbose: bool = False,
) -> dict:
    """
    Train, validate, and persist STR MultiQuantile ADR + Monotonic Occupancy models for a city.

    Supports three data modes:
      - --from-airroi / --from-local-airroi: real AirROI listings, live 12-month calendars,
        and 24-month realized historical metrics (evaluated via 5-fold listing-grouped CV).
      - --from-csv <path>: pluggable external CSV export (AirDNA / Inside Airbnb / PMS).
      - Default: calibrated Michigan synthetic panel anchored to RentCast LTR listings.
    """
    city_config = CityConfig(city_slug)
    city_config.ensure_str_directories()

    print(f"\n{'=' * 66}")
    print(f"STR DYNAMIC PRICING & OCCUPANCY PIPELINE — {city_config.display_name.upper()}, {city_config.state}")
    print(f"{'=' * 66}")

    backup_str_models(city_config, skip_backup=skip_backup)

    hist_df: Optional[pd.DataFrame] = None
    if from_airroi:
        from airroi_ingest import fetch_airroi_city_dataset

        panel_df, _, ingest_meta = fetch_airroi_city_dataset(
            city_slug=city_slug,
            target_listings=n_listings,
            fetch_historical_metrics=True,
        )
        if ingest_meta.get("history_snapshot") and Path(ingest_meta["history_snapshot"]).exists():
            hist_df = pd.read_csv(ingest_meta["history_snapshot"])
            hist_df["listing_id"] = hist_df["listing_id"].astype(str)
    elif from_local_airroi:
        panel_df, hist_df, ingest_meta = load_local_airroi_data(city_config)
    elif from_airroi_market:
        panel_df, ingest_meta = load_local_airroi_market_calibrated_data(city_config)
    elif from_csv:
        panel_df, ingest_meta = load_external_str_csv(
            Path(from_csv), city_config, allow_weather_network=fetch_weather
        )
    else:
        panel_df, ingest_meta = generate_calibrated_str_dataset(
            city_config,
            n_listings=n_listings,
            fetch_weather=fetch_weather,
        )

    feat_df = build_str_feature_frame(
        panel_df,
        city_config=city_config,
        allow_weather_network=False,
    )

    # Save processed panel for inspection/auditing
    save_cols = [c for c in feat_df.columns if not c.startswith("_") and c != "stay_date_obj"]
    feat_df[save_cols].to_csv(city_config.str_processed_path, index=False)

    is_airroi_real = ingest_meta.get("data_source") == "airroi_api"
    is_airroi_mkt = ingest_meta.get("data_source") == "airroi_market_calibrated"

    # For real AirROI data:
    #   1. Augment ADR training with realized 24-month historical monthly ADRs (so actual realized
    #      Sep/Oct/Nov football clearing prices are reflected alongside 2027 daily live calendars).
    #   2. Build occupancy training using within-listing relative price (controlling for listing
    #      fixed effects / unobserved house quality) across realized 24-mo history + clean near-term
    #      live calendar bookings (lead <= 45d, excluding unopened tails & heavily blocked hosts).
    if is_airroi_real:
        hist_occ_raw = _expand_airroi_history_to_daily_occ(hist_df, panel_df, city_config)
        if not hist_occ_raw.empty:
            hist_feat = build_str_feature_frame(
                hist_occ_raw,
                city_config=city_config,
                allow_weather_network=False,
            )
            # Combine real live calendar rates + realized 24-mo historical rates for ADR training
            shared_cols = STR_ADR_FEATURE_COLS + ["listing_id", "nightly_price", "booked", "stay_date_obj"]
            if "min_nights" in feat_df.columns and "min_nights" in hist_feat.columns:
                shared_cols = shared_cols + ["min_nights"]
            feat_df = pd.concat(
                [feat_df[shared_cols + [c for c in ("unopened_horizon", "ttm_blocked_days", "ttm_avg_rate") if c in feat_df.columns]],
                 hist_feat[shared_cols + ["listing_baseline_adr", "within_listing_price_ratio"]]],
                ignore_index=True,
            )

            # Near-term live calendar occupancy (within 45-day materialized booking window)
            live_mask = feat_df["listing_baseline_adr"].isna()
            if "unopened_horizon" in feat_df.columns:
                live_mask &= feat_df["unopened_horizon"].fillna(0).astype(int) == 0
            if "ttm_blocked_days" in feat_df.columns:
                live_mask &= pd.to_numeric(feat_df["ttm_blocked_days"], errors="coerce").fillna(0) <= 180
            live_mask &= feat_df["Lead_Time_Days"] <= 45
            live_occ_df = feat_df[live_mask].copy()
            # Normalize live asked rate against each listing's own TTM avg rate (fixed effects!)
            if "ttm_avg_rate" in live_occ_df.columns:
                l_base = pd.to_numeric(live_occ_df["ttm_avg_rate"], errors="coerce").fillna(live_occ_df["nightly_price"])
                live_occ_df["within_listing_price_ratio"] = np.clip(live_occ_df["nightly_price"] / np.maximum(l_base, 25.0), 0.45, 2.2)

            occ_cols_keep = shared_cols + ["within_listing_price_ratio"]
            occ_source_df = pd.concat(
                [live_occ_df[occ_cols_keep], hist_feat[occ_cols_keep]],
                ignore_index=True,
            )
            print(
                f"Real AirROI combined panel: {len(feat_df):,} ADR rows (live calendar + 24-mo realized) | "
                f"{len(occ_source_df):,} fixed-effects occupancy rows ({len(live_occ_df):,} near-term live + {len(hist_feat):,} realized history)"
            )
        else:
            occ_source_df = feat_df.copy()
    else:
        occ_source_df = feat_df.copy()

    unique_dates_sorted = sorted(feat_df["stay_date_obj"].unique())
    # Regularize shallower trees on real listing panels (~89 unique properties) so CatBoost
    # generalizes to brand-new unseen addresses rather than memorizing listing coordinates.
    if is_airroi_real or is_airroi_mkt:
        adr_params = {
            "iterations": 320,
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 25.0,
            "loss_function": f"MultiQuantile:alpha={','.join(str(q) for q in STR_QUANTILES)}",
            "cat_features": STR_ADR_CAT_COLS,
            "random_state": 42,
            "verbose": 100 if verbose else 0,
        }
        occ_params = {
            "iterations": 320,
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 15.0,
            "loss_function": "Logloss",
            "cat_features": STR_OCC_CAT_COLS,
            "monotone_constraints": STR_OCC_MONOTONE_CONSTRAINTS,
            "random_state": 42,
            "verbose": 100 if verbose else 0,
        }
    else:
        adr_params = {
            "iterations": 450,
            "learning_rate": 0.06,
            "depth": 6,
            "l2_leaf_reg": 5.0,
            "loss_function": f"MultiQuantile:alpha={','.join(str(q) for q in STR_QUANTILES)}",
            "cat_features": STR_ADR_CAT_COLS,
            "random_state": 42,
            "verbose": 100 if verbose else 0,
        }
        occ_params = {
            "iterations": 400,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 6.0,
            "loss_function": "Logloss",
            "cat_features": STR_OCC_CAT_COLS,
            "monotone_constraints": STR_OCC_MONOTONE_CONSTRAINTS,
            "random_state": 42,
            "verbose": 100 if verbose else 0,
        }

    if is_airroi_real:
        # --- Listing-Grouped Holdout (80% listings train / 20% unseen listings test) ---
        # Mirrors production inference on unseen addresses like 2012 Suffolk Ave across all 12 months
        unique_lids = sorted(feat_df["listing_id"].unique())
        rng_split = np.random.default_rng(42)
        shuffled_lids = list(unique_lids)
        rng_split.shuffle(shuffled_lids)
        n_val_lids = max(1, int(round(len(shuffled_lids) * 0.20)))
        val_lids = set(shuffled_lids[:n_val_lids])

        tr_df = feat_df[~feat_df["listing_id"].isin(val_lids)].reset_index(drop=True)
        va_df = feat_df[feat_df["listing_id"].isin(val_lids)].reset_index(drop=True)
        tr_occ_base = occ_source_df[~occ_source_df["listing_id"].isin(val_lids)].reset_index(drop=True)
        va_occ_base = occ_source_df[occ_source_df["listing_id"].isin(val_lids)].reset_index(drop=True)
        cutoff_date = unique_dates_sorted[len(unique_dates_sorted) // 2]
        split_strategy = "listing_grouped_80_20_unseen_properties + oof_p50"
        print(
            f"Listing-grouped unseen-property split: train={len(tr_df):,} rows ({tr_df['listing_id'].nunique()} listings), "
            f"holdout={len(va_df):,} rows ({va_df['listing_id'].nunique()} unseen listings)"
        )
    else:
        # --- Strict Temporal Train / Holdout Split (earliest 80% dates vs future 20% dates) ---
        split_idx = max(1, int(len(unique_dates_sorted) * 0.80))
        cutoff_date = unique_dates_sorted[min(split_idx, len(unique_dates_sorted) - 1)]
        train_mask = feat_df["stay_date_obj"] < cutoff_date
        val_mask = feat_df["stay_date_obj"] >= cutoff_date
        tr_df = feat_df[train_mask].reset_index(drop=True)
        va_df = feat_df[val_mask].reset_index(drop=True)
        tr_occ_base = tr_df.copy()
        va_occ_base = va_df.copy()
        split_strategy = "temporal_80_20_holdout + listing_grouped_oof_p50"
        print(
            f"Temporal split at {cutoff_date.isoformat()}: "
            f"train={len(tr_df):,} rows, future holdout={len(va_df):,} rows"
        )

    # --- Step 1: MultiQuantile ADR Model Evaluation + Conformalized Quantile Calibration (CQR) ---
    y_tr_log = np.log1p(tr_df["nightly_price"].to_numpy(dtype=float))
    y_va_usd = va_df["nightly_price"].to_numpy(dtype=float)

    # Compute listing-grouped OOF quantile predictions inside tr_df for BOTH CQR calibration
    # and leakage-free OOF Market_ADR_P50!
    print("Computing out-of-fold Market_ADR quantiles (listing-grouped CV) for CQR & occupancy...")
    oof_params = dict(adr_params)
    oof_params["iterations"] = min(250, adr_params["iterations"])
    oof_params["verbose"] = 0

    oof_raw_tr = np.empty((len(tr_df), 3), dtype=float)
    oof_p50_tr_occ = np.empty(len(tr_occ_base), dtype=float)
    n_groups = int(tr_df["listing_id"].nunique())
    n_splits = min(4, max(2, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    for fold_tr, fold_va in gkf.split(tr_df, y_tr_log, groups=tr_df["listing_id"]):
        val_fold_lids = set(tr_df.iloc[fold_va]["listing_id"].unique())
        m_fold = CatBoostRegressor(**oof_params)
        m_fold.fit(tr_df.iloc[fold_tr][STR_ADR_FEATURE_COLS], y_tr_log[fold_tr])
        oof_raw_tr[fold_va] = np.asarray(m_fold.predict(tr_df.iloc[fold_va][STR_ADR_FEATURE_COLS]), dtype=float)

        occ_fold_mask = tr_occ_base["listing_id"].isin(val_fold_lids)
        if occ_fold_mask.any():
            preds_fold = predict_adr_quantiles(
                m_fold,
                tr_occ_base[occ_fold_mask],
                {"adr_feature_names": STR_ADR_FEATURE_COLS, "target_transform": "log1p"},
                apply_cqr=False,
            )
            oof_p50_tr_occ[occ_fold_mask.to_numpy()] = preds_fold[:, 1]

    # Fit symmetric Conformalized Quantile Regression (Romano et al., 2019) in log-space
    # on unseen-listing OOF residuals so P10 <= y <= P90 targets ~80% empirical coverage
    cqr_adjustments = {"p10_delta_log": 0.0, "p90_delta_log": 0.0}
    if is_airroi_real:
        cqr_scores = np.maximum(oof_raw_tr[:, 0] - y_tr_log, y_tr_log - oof_raw_tr[:, 2])
        delta_80 = float(max(0.0, np.quantile(cqr_scores, 0.80)))
        cqr_adjustments = {
            "p10_delta_log": round(delta_80, 4),
            "p90_delta_log": round(delta_80, 4),
        }
        print(f"CQR unseen-listing symmetric 80% log adjustment: {cqr_adjustments}")

    adr_eval_model = CatBoostRegressor(**adr_params)
    adr_eval_model.fit(tr_df[STR_ADR_FEATURE_COLS], y_tr_log)

    va_quantiles = predict_adr_quantiles(
        adr_eval_model,
        va_df,
        {
            "adr_feature_names": STR_ADR_FEATURE_COLS,
            "target_transform": "log1p",
            "cqr_log_adjustments": cqr_adjustments,
        },
    )
    va_p10, va_p50, va_p90 = va_quantiles[:, 0], va_quantiles[:, 1], va_quantiles[:, 2]

    p50_rmse = float(np.sqrt(mean_squared_error(y_va_usd, va_p50)))
    p50_mae = float(mean_absolute_error(y_va_usd, va_p50))
    p50_mape = float(np.mean(np.abs(y_va_usd - va_p50) / np.maximum(y_va_usd, 1.0)) * 100.0)
    pb_10 = pinball_loss(y_va_usd, va_p10, 0.1)
    pb_50 = pinball_loss(y_va_usd, va_p50, 0.5)
    pb_90 = pinball_loss(y_va_usd, va_p90, 0.9)
    cov_10 = float(np.mean(y_va_usd <= va_p10))
    cov_50 = float(np.mean(y_va_usd <= va_p50))
    cov_90 = float(np.mean(y_va_usd <= va_p90))
    cov_80_band = float(np.mean((y_va_usd >= va_p10) & (y_va_usd <= va_p90)))

    print(
        f"Holdout ADR: P50 RMSE=${p50_rmse:.2f} | MAE=${p50_mae:.2f} | MAPE={p50_mape:.1f}% | "
        f"80% Band Coverage={cov_80_band * 100:.1f}% (p10={cov_10:.2f}, p50={cov_50:.2f}, p90={cov_90:.2f})"
    )

    # Predict Market_ADR_P50 for validation occupancy rows using adr_eval_model (unseen listings/dates)
    va_occ_p50 = predict_adr_quantiles(
        adr_eval_model,
        va_occ_base,
        {"adr_feature_names": STR_ADR_FEATURE_COLS, "target_transform": "log1p"},
        apply_cqr=False,
    )[:, 1]

    tr_occ = tr_occ_base.copy()
    tr_occ["Market_ADR_P50"] = np.maximum(oof_p50_tr_occ, 25.0)
    if is_airroi_real and "within_listing_price_ratio" in tr_occ.columns:
        tr_occ["Price_To_Market_Ratio"] = pd.to_numeric(
            tr_occ["within_listing_price_ratio"], errors="coerce"
        ).fillna(tr_occ["nightly_price"] / tr_occ["Market_ADR_P50"])
    else:
        tr_occ["Price_To_Market_Ratio"] = tr_occ["nightly_price"] / tr_occ["Market_ADR_P50"]
    tr_occ["Log_Price_Ratio"] = np.log(np.maximum(tr_occ["Price_To_Market_Ratio"], 0.25))

    va_occ = va_occ_base.copy()
    va_occ["Market_ADR_P50"] = np.maximum(va_occ_p50, 25.0)
    if is_airroi_real and "within_listing_price_ratio" in va_occ.columns:
        va_occ["Price_To_Market_Ratio"] = pd.to_numeric(
            va_occ["within_listing_price_ratio"], errors="coerce"
        ).fillna(va_occ["nightly_price"] / va_occ["Market_ADR_P50"])
    else:
        va_occ["Price_To_Market_Ratio"] = va_occ["nightly_price"] / va_occ["Market_ADR_P50"]
    va_occ["Log_Price_Ratio"] = np.log(np.maximum(va_occ["Price_To_Market_Ratio"], 0.25))

    # --- Step 3: Monotonic Occupancy Classifier Evaluation ---
    y_tr_occ = tr_occ["booked"].to_numpy(dtype=int)
    y_va_occ = va_occ["booked"].to_numpy(dtype=int)

    occ_eval_model = CatBoostClassifier(**occ_params)
    occ_eval_model.fit(tr_occ[STR_OCC_FEATURE_COLS], y_tr_occ)

    va_occ_probs = occ_eval_model.predict_proba(va_occ[STR_OCC_FEATURE_COLS])[:, 1]
    occ_auc = float(roc_auc_score(y_va_occ, va_occ_probs)) if len(np.unique(y_va_occ)) > 1 else 0.5
    occ_brier = float(brier_score_loss(y_va_occ, va_occ_probs))
    occ_ll = float(log_loss(y_va_occ, np.clip(va_occ_probs, 1e-6, 1.0 - 1e-6)))
    base_occ_rate = float(np.mean(y_va_occ))

    print(
        f"Holdout Occupancy (Raw CatBoost): ROC-AUC={occ_auc:.3f} | Brier={occ_brier:.3f} | "
        f"LogLoss={occ_ll:.3f} | Holdout Base Occ={base_occ_rate * 100:.1f}%"
    )

    # --- Step 3b: Two-Way Fixed Effects + Control Function IV Elasticity + OOF Platt vs. Isotonic Benchmark ---
    print("Fitting two-way FE + Control Function IV elasticity & OOF Platt/Isotonic calibration...")
    eval_elast_cal, cal_benchmark = fit_control_function_and_platt_elasticity(
        occ_df=tr_occ,
        occ_params=occ_params,
        eval_val_df=va_occ,
        eval_occ_model=occ_eval_model,
    )
    print(
        f"  Elasticities (FE+IV): weekday={eval_elast_cal['elasticity_weekday']:.2f}, "
        f"weekend={eval_elast_cal['elasticity_weekend']:.2f}, event={eval_elast_cal['elasticity_event']:.2f} | "
        f"Platt (a={eval_elast_cal['platt_scale_a']:.2f}, b={eval_elast_cal['platt_intercept_b']:+.2f}) | "
        f"CF gamma={eval_elast_cal['control_function_gamma']:+.2f} (Stage-1 R²={eval_elast_cal['iv_first_stage_r2']:.3f})"
    )
    if cal_benchmark:
        print(
            f"  Calibration Benchmark (Holdout): "
            f"ECE Raw={cal_benchmark['raw_occ_ece']:.4f} -> Platt={cal_benchmark['platt_occ_ece']:.4f} "
            f"(Isotonic={cal_benchmark['isotonic_occ_ece']:.4f}) | "
            f"Brier Raw={cal_benchmark['raw_occ_brier']:.4f} -> Platt={cal_benchmark['platt_occ_brier']:.4f} "
            f"(Isotonic={cal_benchmark['isotonic_occ_brier']:.4f}) | "
            f"Monthly Occ MAE Raw={cal_benchmark['monthly_occ_mae_raw']} -> Platt={cal_benchmark['monthly_occ_mae_platt']}"
        )

    # --- Step 4: Verify Monotonicity & Simulate RevPAN Lift on Holdout Sample ---
    eval_sample = va_df.sample(n=min(150, len(va_df)), random_state=42).reset_index(drop=True)
    eval_meta_stub = {
        "adr_feature_names": STR_ADR_FEATURE_COLS,
        "occ_feature_names": STR_OCC_FEATURE_COLS,
        "target_transform": "log1p",
        "cqr_log_adjustments": cqr_adjustments,
        "elasticity_calibration": eval_elast_cal,
    }
    opt_results = optimize_nightly_prices_batch(
        adr_model=adr_eval_model,
        occ_model=occ_eval_model,
        feature_df=eval_sample,
        metadata=eval_meta_stub,
        marginal_cost_per_booked_night=18.0,
    )
    monotonic_ok = all(
        all(
            item["elasticity_curve"][j]["occupancy_prob"]
            >= item["elasticity_curve"][j + 1]["occupancy_prob"] - 1e-6
            for j in range(len(item["elasticity_curve"]) - 1)
        )
        for item in opt_results
    )
    avg_opt_revpan = float(np.mean([r["expected_revpan"] for r in opt_results]))
    avg_p50_revpan = float(np.mean([r["market_p50_revpan"] for r in opt_results]))
    revpan_lift_pct = (
        (avg_opt_revpan - avg_p50_revpan) / avg_p50_revpan * 100.0 if avg_p50_revpan > 0 else 0.0
    )
    print(
        f"Policy Check: Monotonicity verified={monotonic_ok} | "
        f"Avg Opt RevPAN=${avg_opt_revpan:.1f} vs P50=${avg_p50_revpan:.1f} (+{revpan_lift_pct:.1f}%)"
    )

    # --- Step 5: Train Final Production Models on Full Dataset ---
    print("Training final production STR MultiQuantile ADR + Occupancy models on full panel...")
    full_y_log = np.log1p(feat_df["nightly_price"].to_numpy(dtype=float))
    final_adr_model = CatBoostRegressor(**adr_params)
    final_adr_model.fit(feat_df[STR_ADR_FEATURE_COLS], full_y_log)

    # OOF Market_ADR_P50 across full dataset so final occupancy model is also leak-free
    full_oof_p50 = np.empty(len(occ_source_df), dtype=float)
    n_groups_full = int(feat_df["listing_id"].nunique())
    gkf_full = GroupKFold(n_splits=min(3, max(2, n_groups_full)))
    for fold_tr, fold_va in gkf_full.split(feat_df, full_y_log, groups=feat_df["listing_id"]):
        val_fold_lids = set(feat_df.iloc[fold_va]["listing_id"].unique())
        m_fold = CatBoostRegressor(**oof_params)
        m_fold.fit(feat_df.iloc[fold_tr][STR_ADR_FEATURE_COLS], full_y_log[fold_tr])
        occ_fold_mask = occ_source_df["listing_id"].isin(val_fold_lids)
        if occ_fold_mask.any():
            preds_fold = predict_adr_quantiles(
                m_fold,
                occ_source_df[occ_fold_mask],
                {"adr_feature_names": STR_ADR_FEATURE_COLS, "target_transform": "log1p"},
            )
            full_oof_p50[occ_fold_mask.to_numpy()] = preds_fold[:, 1]

    full_occ_df = occ_source_df.copy()
    full_occ_df["Market_ADR_P50"] = np.maximum(full_oof_p50, 25.0)
    if is_airroi_real and "within_listing_price_ratio" in full_occ_df.columns:
        full_occ_df["Price_To_Market_Ratio"] = pd.to_numeric(
            full_occ_df["within_listing_price_ratio"], errors="coerce"
        ).fillna(full_occ_df["nightly_price"] / full_occ_df["Market_ADR_P50"])
    else:
        full_occ_df["Price_To_Market_Ratio"] = full_occ_df["nightly_price"] / full_occ_df["Market_ADR_P50"]
    full_occ_df["Log_Price_Ratio"] = np.log(np.maximum(full_occ_df["Price_To_Market_Ratio"], 0.25))

    final_occ_model = CatBoostClassifier(**occ_params)
    final_occ_model.fit(full_occ_df[STR_OCC_FEATURE_COLS], full_occ_df["booked"].to_numpy(dtype=int))

    print("Fitting final production FE + Control Function IV elasticity & OOF Platt head on full panel...")
    final_elast_cal, _ = fit_control_function_and_platt_elasticity(
        occ_df=full_occ_df,
        occ_params=occ_params,
        eval_val_df=None,
        eval_occ_model=None,
    )

    # Save models
    final_adr_model.save_model(str(city_config.str_adr_model_path))
    final_occ_model.save_model(str(city_config.str_occ_model_path))

    # Top feature importances for transparency
    adr_importances = dict(
        sorted(
            zip(STR_ADR_FEATURE_COLS, [round(float(v), 2) for v in final_adr_model.get_feature_importance()]),
            key=lambda kv: kv[1],
            reverse=True,
        )[:10]
    )

    metadata = {
        "city": city_config.slug,
        "city_display_name": city_config.display_name,
        "city_state": city_config.state,
        "training_date": get_timestamp(),
        "data_source": ingest_meta["data_source"],
        "ingest_metadata": ingest_meta,
        "adr_model_type": "CatBoostRegressor(MultiQuantile)",
        "occ_model_type": "CatBoostClassifier(Logloss+MonotonePrice)+TwoWayFE_IV_Platt",
        "quantiles": list(STR_QUANTILES),
        "target_transform": "log1p",
        "cqr_log_adjustments": cqr_adjustments,
        "elasticity_calibration": final_elast_cal,
        "adr_feature_names": STR_ADR_FEATURE_COLS,
        "adr_categorical_features": STR_ADR_CAT_COLS,
        "occ_feature_names": STR_OCC_FEATURE_COLS,
        "occ_categorical_features": STR_OCC_CAT_COLS,
        "monotone_constrained_features": ["Price_To_Market_Ratio", "Log_Price_Ratio"],
        "n_rows": int(len(feat_df)),
        "n_occ_rows": int(len(occ_source_df)),
        "n_listings": int(feat_df["listing_id"].nunique()),
        "date_range": {
            "start": min(unique_dates_sorted).isoformat(),
            "end": max(unique_dates_sorted).isoformat(),
            "temporal_holdout_cutoff": cutoff_date.isoformat(),
        },
        "validation_metrics": {
            "split_strategy": split_strategy,
            "adr_p50_rmse": round(p50_rmse, 2),
            "adr_p50_mae": round(p50_mae, 2),
            "adr_p50_mape_pct": round(p50_mape, 2),
            "pinball_loss_p10": round(pb_10, 2),
            "pinball_loss_p50": round(pb_50, 2),
            "pinball_loss_p90": round(pb_90, 2),
            "empirical_coverage_p10": round(cov_10, 3),
            "empirical_coverage_p50": round(cov_50, 3),
            "empirical_coverage_p90": round(cov_90, 3),
            "interval_80_coverage": round(cov_80_band, 3),
            "occ_roc_auc": round(occ_auc, 3),
            "occ_brier_score": round(occ_brier, 4),
            "occ_log_loss": round(occ_ll, 4),
            "holdout_base_occupancy_rate": round(base_occ_rate, 3),
            "calibration_benchmark": cal_benchmark,
            "monotonicity_verified": bool(monotonic_ok),
            "simulated_revpan_lift_vs_p50_pct": round(revpan_lift_pct, 2),
        },
        "top_adr_feature_importances": adr_importances,
    }

    with open(city_config.str_metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved STR models & metadata to {city_config.str_model_dir}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train STR MultiQuantile ADR + Monotonic Occupancy models for Michigan cities."
    )
    parser.add_argument(
        "--city",
        type=str,
        default="ann_arbor",
        help="City slug from config/cities.json (default: ann_arbor)",
    )
    parser.add_argument(
        "--all-trained",
        action="store_true",
        help="Train STR models for all cities that currently have trained LTR models",
    )
    parser.add_argument(
        "--from-csv",
        type=str,
        default=None,
        help="Path to an external STR calendar CSV (AirDNA/Inside Airbnb/PriceLabs/PMS)",
    )
    parser.add_argument(
        "--from-airroi",
        action="store_true",
        help="Fetch live real STR listings, calendars, and 24-mo history from AirROI API",
    )
    parser.add_argument(
        "--from-local-airroi",
        action="store_true",
        help="Retrain offline from latest cached AirROI snapshot in data/<city>/str/raw/",
    )
    parser.add_argument(
        "--from-airroi-market",
        action="store_true",
        help="Train offline from cached low-cost AirROI market monthly metrics + listing comps",
    )
    parser.add_argument(
        "--n-listings",
        type=int,
        default=100,
        help="Target number of listings for AirROI or calibrated synthetic panel (default: 100)",
    )
    parser.add_argument(
        "--fetch-weather",
        action="store_true",
        help="Fetch historical daily weather from Open-Meteo Archive API instead of climatology",
    )
    parser.add_argument(
        "--skip-backup",
        action="store_true",
        help="Skip backing up existing STR models before overwriting",
    )
    parser.add_argument("--verbose", action="store_true", help="Print CatBoost training progress")

    args = parser.parse_args()

    cities = CityConfig.list_trained_cities() if args.all_trained else [args.city]
    for slug in cities:
        train_str_models_for_city(
            city_slug=slug,
            from_csv=args.from_csv if not args.all_trained else None,
            from_airroi=args.from_airroi,
            from_local_airroi=args.from_local_airroi,
            from_airroi_market=args.from_airroi_market,
            n_listings=args.n_listings,
            fetch_weather=args.fetch_weather,
            skip_backup=args.skip_backup,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
