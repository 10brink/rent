#!/usr/bin/env python3
"""
Cross-validate comps-average (KNN) pricing on existing city datasets.

Uses the same similarity logic as inference.py / app.py for comparable selection,
vectorized with NumPy for fast leave-one-out evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from city_config import CityConfig
from inference import (
    COMPS_GEO_WEIGHT,
    COMPS_SAME_CLUSTER_BONUS,
    haversine_distance_vec,
    normalize_property_type,
)


REQUIRED_COLS = [
    "Price",
    "Beds",
    "Baths",
    "SqFt",
    "Latitude",
    "Longitude",
    "Cluster_ID",
    "Property Type",
]


@dataclass
class EvalResult:
    actual: float
    predicted: float
    property_type: str
    comps_used: int


def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> None:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    _coerce_numeric(out, ["Price", "Beds", "Baths", "SqFt", "Latitude", "Longitude", "Cluster_ID"])
    if "Property Type" in out.columns:
        out["Property Type"] = out["Property Type"].map(normalize_property_type)
    return out.dropna(subset=REQUIRED_COLS).reset_index(drop=True)


def _prepare_city_df(city_slug: str) -> pd.DataFrame:
    path = Path("data") / city_slug / "rentals_with_stats.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing data for {city_slug}: {path}")
    return _prepare_df(pd.read_csv(path))


def evaluate_dataframe(
    df: pd.DataFrame,
    k: int = 5,
    property_type_filter: bool = True,
    min_comps: int = 1,
) -> List[EvalResult]:
    """Leave-one-out evaluation of comps-average pricing on a prepared DataFrame."""
    prepared = _prepare_df(df)
    n = len(prepared)
    if n <= 1:
        return []

    prices = prepared["Price"].to_numpy(dtype=float)
    beds = prepared["Beds"].to_numpy(dtype=float)
    baths = prepared["Baths"].to_numpy(dtype=float)
    sqft = prepared["SqFt"].to_numpy(dtype=float)
    lats = prepared["Latitude"].to_numpy(dtype=float)
    lons = prepared["Longitude"].to_numpy(dtype=float)
    clusters = prepared["Cluster_ID"].to_numpy()
    ptypes = prepared["Property Type"].to_numpy()
    addresses = prepared["Address"].astype(str).to_numpy() if "Address" in prepared.columns else None

    all_indices = np.arange(n)
    results: List[EvalResult] = []

    for i in range(n):
        mask = all_indices != i
        if property_type_filter:
            type_mask = mask & (ptypes == ptypes[i])
            if not np.any(type_mask):
                continue
            pool_idx = all_indices[type_mask]
        else:
            pool_idx = all_indices[mask]

        if len(pool_idx) < min_comps:
            continue

        same_cluster_flags = (clusters[pool_idx] == clusters[i]).astype(float)
        beds_diff = np.abs(beds[pool_idx] - beds[i]) * 100.0
        baths_diff = np.abs(baths[pool_idx] - baths[i]) * 50.0
        sqft_diff = np.abs(sqft[pool_idx] - sqft[i]) / 10.0
        geo_dist = haversine_distance_vec(lats[i], lons[i], lats[pool_idx], lons[pool_idx])
        similarity = (
            beds_diff
            + baths_diff
            + sqft_diff
            + geo_dist * COMPS_GEO_WEIGHT
            - same_cluster_flags * COMPS_SAME_CLUSTER_BONUS
        )

        order = np.argsort(similarity)
        sorted_idx = pool_idx[order]

        if addresses is not None:
            seen_addr = set()
            chosen = []
            for idx_item in sorted_idx:
                addr = addresses[idx_item]
                if addr in seen_addr:
                    continue
                seen_addr.add(addr)
                chosen.append(idx_item)
                if len(chosen) >= k:
                    break
        else:
            chosen = sorted_idx[:k].tolist()

        if len(chosen) < min_comps:
            continue

        predicted = float(np.mean(prices[chosen]))
        results.append(
            EvalResult(
                actual=float(prices[i]),
                predicted=predicted,
                property_type=str(ptypes[i]),
                comps_used=len(chosen),
            )
        )

    return results


def evaluate_city(
    city_slug: str,
    k: int,
    property_type_filter: bool,
    min_comps: int,
) -> List[EvalResult]:
    df = _prepare_city_df(city_slug)
    return evaluate_dataframe(
        df=df,
        k=k,
        property_type_filter=property_type_filter,
        min_comps=min_comps,
    )


def _metrics(values: List[EvalResult]) -> Dict[str, float]:
    y_true = np.array([v.actual for v in values], dtype=float)
    y_pred = np.array([v.predicted for v in values], dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0)))) * 100.0
    return {"mae": mae, "rmse": rmse, "mape": mape}


def compute_comps_metrics_from_df(
    df: pd.DataFrame,
    k: int = 5,
    property_type_filter: bool = True,
    min_comps: int = 1,
) -> Optional[Dict[str, float]]:
    results = evaluate_dataframe(
        df=df,
        k=k,
        property_type_filter=property_type_filter,
        min_comps=min_comps,
    )
    if not results:
        return None
    metrics = _metrics(results)
    metrics["n_predictions"] = int(len(results))
    metrics["k"] = int(k)
    return metrics


def compute_comps_metrics(
    city_slug: str,
    k: int = 5,
    property_type_filter: bool = True,
    min_comps: int = 1,
) -> Optional[Dict[str, float]]:
    results = evaluate_city(
        city_slug=city_slug,
        k=k,
        property_type_filter=property_type_filter,
        min_comps=min_comps,
    )
    if not results:
        return None
    metrics = _metrics(results)
    metrics["n_predictions"] = int(len(results))
    metrics["k"] = int(k)
    return metrics


def _print_summary(city_slug: str, results: List[EvalResult]) -> None:
    if not results:
        print(f"\n{city_slug}: no predictions (insufficient comps)")
        return

    metrics = _metrics(results)
    comps_used = [r.comps_used for r in results]
    print(f"\n{city_slug} (n={len(results)} predictions)")
    print(f"  MAE:  ${metrics['mae']:.0f}")
    print(f"  RMSE: ${metrics['rmse']:.0f}")
    print(f"  MAPE: {metrics['mape']:.1f}%")
    print(f"  Comps used (median): {int(np.median(comps_used))}")

    by_type: Dict[str, List[EvalResult]] = {}
    for r in results:
        by_type.setdefault(r.property_type, []).append(r)
    for ptype, vals in sorted(by_type.items(), key=lambda x: x[0]):
        if len(vals) < 5:
            continue
        m = _metrics(vals)
        print(f"  {ptype}: MAE ${m['mae']:.0f}, RMSE ${m['rmse']:.0f}, MAPE {m['mape']:.1f}% (n={len(vals)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validate comps-average pricing")
    parser.add_argument("--city", type=str, default=None, help="City slug to evaluate")
    parser.add_argument("--k", type=int, default=5, help="Number of comps to average")
    parser.add_argument(
        "--no-type-filter",
        action="store_true",
        help="Do not filter comps by property type",
    )
    parser.add_argument(
        "--min-comps",
        type=int,
        default=1,
        help="Minimum comps required to score a prediction",
    )
    args = parser.parse_args()

    property_type_filter = not args.no_type_filter
    cities: List[str] = [args.city] if args.city else CityConfig.list_cities()

    for city_slug in cities:
        data_path = Path("data") / city_slug / "rentals_with_stats.csv"
        if not data_path.exists():
            continue
        results = evaluate_city(
            city_slug=city_slug,
            k=args.k,
            property_type_filter=property_type_filter,
            min_comps=args.min_comps,
        )
        _print_summary(city_slug, results)


if __name__ == "__main__":
    main()
