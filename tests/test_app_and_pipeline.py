"""
Automated unit & integration tests for the Michigan Rental Price Predictor.

Runnable with either:
  python3 -m unittest discover -s tests -v
  pytest -v
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import app as app_module
from city_config import CityConfig
from inference import (
    MODEL_FEATURE_COLS,
    VALID_PROPERTY_TYPES,
    add_engineered_features,
    clear_geocode_cache,
    compute_prediction_interval,
    find_comparable_properties,
    geocode_address,
    haversine_distance,
    haversine_distance_vec,
    load_saved_model,
    normalize_property_type,
    predict_price,
)
from pipeline import clean_raw_listings
from rental_price_model import compute_city_medians, impute_missing_values


class TestInferenceAndValidation(unittest.TestCase):
    def test_app_import_does_not_require_training_only_deps(self):
        # Serving app should rely on inference.py, not matplotlib/xgboost
        self.assertNotIn("xgboost", sys.modules)

    def test_normalize_property_type(self):
        self.assertEqual(normalize_property_type("Multi Family"), "Multi-Family")
        self.assertEqual(normalize_property_type("multifamily"), "Multi-Family")
        self.assertEqual(normalize_property_type("townhome"), "Townhouse")
        self.assertEqual(normalize_property_type(" single-family "), "Single Family")
        self.assertIsNone(normalize_property_type(""))
        self.assertIsNone(normalize_property_type(None))

    def test_validate_input_accepts_studio_townhouse_and_aliases(self):
        valid, err = app_module.validate_input(
            {
                "address": "123 Main St, Ann Arbor, MI",
                "beds": 0,
                "baths": 1,
                "sqft": 420,
                "property_type": "Townhouse",
            }
        )
        self.assertIsNone(err)
        self.assertEqual(valid["beds"], 0)
        self.assertEqual(valid["property_type"], "Townhouse")

        valid_alias, err_alias = app_module.validate_input(
            {
                "address": "123 Main St, Detroit, MI",
                "beds": 2,
                "baths": 1.5,
                "sqft": 950,
                "property_type": "Multi Family",
            }
        )
        self.assertIsNone(err_alias)
        self.assertEqual(valid_alias["property_type"], "Multi-Family")

    def test_validate_input_rejects_bad_inputs(self):
        _, err = app_module.validate_input({"address": "123 Main"})
        self.assertIn("Missing required fields", err)

        _, err2 = app_module.validate_input(
            {
                "address": "123 Main St, Detroit, MI",
                "beds": -1,
                "baths": 15,
                "sqft": 50,
                "property_type": "Castle",
                "prediction_mode": "magic",
                "comps_k": 99,
            }
        )
        self.assertIn("Beds cannot be negative", err2)
        self.assertIn("Baths cannot exceed 10", err2)
        self.assertIn("SqFt must be at least 100", err2)
        self.assertIn("Invalid property_type", err2)
        self.assertIn("Invalid prediction_mode", err2)
        self.assertIn("comps_k must be between", err2)

    def test_detect_city_supported_and_out_of_range(self):
        slug, cfg = app_module.detect_city(42.2808, -83.7430)
        self.assertEqual(slug, "ann_arbor")
        self.assertEqual(cfg.display_name, "Ann Arbor")

        slug_det, _ = app_module.detect_city(42.3314, -83.0458)
        self.assertEqual(slug_det, "detroit")

        with self.assertRaises(ValueError):
            app_module.detect_city(41.8781, -87.6298)  # Chicago

    def test_haversine_scalar_and_vectorized_match(self):
        scalar = haversine_distance(42.2808, -83.7430, 42.2411, -83.6129)
        vec = haversine_distance_vec(42.2808, -83.7430, np.array([42.2411]), np.array([-83.6129]))
        self.assertAlmostEqual(scalar, float(vec[0]), places=5)
        self.assertGreater(scalar, 6.0)
        self.assertLess(scalar, 8.5)

    def test_multiplicative_prediction_interval_scales_with_rent(self):
        meta = {
            "target_transform": "log1p",
            "cv_rmse_log": 0.20,
            "cv_rmse": 450.0,
            "cv_metrics_by_type": {
                "Apartment": {"cv_rmse_log": 0.18},
                "Single Family": {"cv_rmse_log": 0.30},
            },
        }
        low_cheap, high_cheap = compute_prediction_interval(1000.0, meta)
        low_exp, high_exp = compute_prediction_interval(3000.0, meta)

        self.assertGreater(low_cheap, 700.0)
        self.assertLess(low_cheap, 1000.0)
        self.assertGreater(high_cheap, 1000.0)
        self.assertGreater(high_exp - low_exp, high_cheap - low_cheap)

        # Property-type calibrated interval gives wider band for SFH than Apartment at same price
        low_apt, high_apt = compute_prediction_interval(2500.0, meta, property_type="Apartment")
        low_sfh, high_sfh = compute_prediction_interval(2500.0, meta, property_type="Single Family")
        self.assertGreater(high_sfh - low_sfh, high_apt - low_apt)

    def test_clean_raw_listings_and_imputation(self):
        raw = pd.DataFrame(
            [
                {
                    "Listing ID": "1",
                    "Address": "100 Main St",
                    "Price": 1500,
                    "Beds": 2,
                    "Baths": 1.0,
                    "SqFt": 850,
                    "Latitude": 42.28,
                    "Longitude": -83.74,
                    "Property Type": "Apartment",
                },
                {
                    "Listing ID": "1",  # duplicate Listing ID
                    "Address": "100 Main St",
                    "Price": 1500,
                    "Beds": 2,
                    "Baths": 1.0,
                    "SqFt": 850,
                    "Latitude": 42.28,
                    "Longitude": -83.74,
                    "Property Type": "Apartment",
                },
                {
                    "Listing ID": "2",
                    "Address": "200 Oak St",
                    "Price": 2000,
                    "Beds": np.nan,
                    "Baths": np.nan,
                    "SqFt": 1200,
                    "Latitude": 42.29,
                    "Longitude": -83.75,
                    "Property Type": "Single-Family",
                },
                {
                    "Listing ID": "3",
                    "Address": "300 Lot Rd",
                    "Price": 500,
                    "Beds": 0,
                    "Baths": 0,
                    "SqFt": 1000,
                    "Latitude": 42.29,
                    "Longitude": -83.75,
                    "Property Type": "Land",
                },
                {
                    "Listing ID": "4",
                    "Address": "400 Tiny St",
                    "Price": 800,
                    "Beds": 1,
                    "Baths": 1,
                    "SqFt": 90,  # < 200 outlier
                    "Latitude": 42.29,
                    "Longitude": -83.75,
                    "Property Type": "Apartment",
                },
            ]
        )
        cleaned = clean_raw_listings(raw)
        self.assertEqual(len(cleaned), 2)
        self.assertTrue(set(cleaned["Property Type"]).issubset(set(VALID_PROPERTY_TYPES)))

        medians = compute_city_medians(cleaned)
        imputed = impute_missing_values(cleaned, city_medians=medians)
        self.assertFalse(imputed[["Beds", "Baths", "SqFt"]].isna().any().any())

    def test_comparable_properties_respects_property_type(self):
        df = pd.DataFrame(
            [
                {
                    "Address": "1 Apt Way",
                    "Price": 1200,
                    "Beds": 2,
                    "Baths": 1.0,
                    "SqFt": 900,
                    "Latitude": 42.28,
                    "Longitude": -83.74,
                    "Cluster_ID": 0,
                    "Property Type": "Apartment",
                    "Neighborhood": "Downtown",
                },
                {
                    "Address": "2 House Ln",
                    "Price": 2600,
                    "Beds": 2,
                    "Baths": 1.0,
                    "SqFt": 900,
                    "Latitude": 42.28,
                    "Longitude": -83.74,
                    "Cluster_ID": 0,
                    "Property Type": "Single Family",
                    "Neighborhood": "Downtown",
                },
            ]
        )
        comps = find_comparable_properties(
            lat=42.28,
            lon=-83.74,
            beds=2,
            baths=1.0,
            sqft=900,
            cluster_id=0,
            comps_df=df,
            n_comps=5,
            property_type="Apartment",
            fallback_any_type=True,
        )
        self.assertEqual(len(comps), 1)
        self.assertEqual(comps[0]["property_type"], "Apartment")

        # Strict mode with no matching type returns empty
        strict_empty = find_comparable_properties(
            lat=42.28,
            lon=-83.74,
            beds=2,
            baths=1.0,
            sqft=900,
            cluster_id=0,
            comps_df=df,
            n_comps=5,
            property_type="Townhouse",
            fallback_any_type=False,
        )
        self.assertEqual(strict_empty, [])

        # Fallback mode returns available comps when no same-type exists
        fallback = find_comparable_properties(
            lat=42.28,
            lon=-83.74,
            beds=2,
            baths=1.0,
            sqft=900,
            cluster_id=0,
            comps_df=df,
            n_comps=5,
            property_type="Townhouse",
            fallback_any_type=True,
        )
        self.assertEqual(len(fallback), 2)

    def test_geocode_address_uses_cache(self):
        clear_geocode_cache()
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps([{"lat": "42.2808", "lon": "-83.7430"}]).encode()
        mock_response.__enter__.return_value = mock_response

        with patch("urllib.request.urlopen", return_value=mock_response) as mock_open:
            with patch("inference._wait_for_nominatim_slot"):
                c1 = geocode_address("100 S Main St, Ann Arbor, MI")
                c2 = geocode_address("  100 s main st, ann arbor, mi ")
                self.assertEqual(c1, (42.2808, -83.7430))
                self.assertEqual(c2, c1)
                self.assertEqual(mock_open.call_count, 1)

    def test_geocode_address_appends_mi_and_falls_back_to_census(self):
        from inference import normalize_address

        clear_geocode_cache()
        variants = normalize_address("3249 may apple ct, ann arbor")
        self.assertIn("3249 may apple ct, ann arbor, MI", variants)

        def fake_urlopen(req, timeout=8):
            url = req.full_url
            resp = MagicMock()
            resp.__enter__.return_value = resp
            if "nominatim.openstreetmap.org" in url:
                resp.read.return_value = b"[]"
            else:
                resp.read.return_value = json.dumps(
                    {
                        "result": {
                            "addressMatches": [
                                {
                                    "matchedAddress": "3249 MAY APPLE CT, ANN ARBOR, MI, 48103",
                                    "coordinates": {"x": -83.7748094, "y": 42.2394043},
                                }
                            ]
                        }
                    }
                ).encode()
            return resp

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with patch("inference._wait_for_nominatim_slot"):
                lat, lon = geocode_address("3249 may apple ct, ann arbor")
                self.assertAlmostEqual(lat, 42.2394043, places=5)
                self.assertAlmostEqual(lon, -83.7748094, places=5)


class TestModelsAndFlaskAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app_module.app.test_client()

    def test_all_five_city_models_have_feature_parity_and_metadata(self):
        expected_cities = ["ann_arbor", "detroit", "east_lansing", "lansing", "ypsilanti"]
        for slug in expected_cities:
            cfg = CityConfig(slug)
            self.assertTrue(cfg.has_trained_model(), f"Missing model for {slug}")
            model, meta = load_saved_model(city=slug)
            self.assertEqual(meta.get("target_transform"), "log1p")
            self.assertEqual(meta.get("feature_names"), MODEL_FEATURE_COLS)
            self.assertIsInstance(meta.get("cv_rmse"), float)
            self.assertIsInstance(meta.get("cv_rmse_log"), float)
            self.assertIsInstance(meta.get("comps_metrics"), dict)
            self.assertIn("rmse", meta["comps_metrics"])

            pred = predict_price(
                model=model,
                beds=2,
                baths=1.0,
                sqft=900,
                property_type="Apartment",
                lat=cfg.center_lat,
                lon=cfg.center_lon,
                metadata=meta,
            )
            self.assertGreater(pred, 300.0)
            self.assertLess(pred, 10000.0)

    def test_pooled_sfh_model_loads_and_predicts(self):
        model, meta = app_module.get_pooled_sfh_model()
        self.assertTrue(meta.get("cluster_id_prefixed"))
        pred = predict_price(
            model=model,
            beds=3,
            baths=1.5,
            sqft=1300,
            property_type="Single Family",
            cluster_id=0,
            lat=42.7325,
            lon=-84.5555,
            distance_from_center=0.5,
            distance_from_campus=3.5,
            metadata=meta,
            extra_features={"City_Slug": "lansing", "Cluster_ID": "lansing:0"},
        )
        self.assertGreater(pred, 400.0)
        self.assertLess(pred, 6000.0)

    def test_web_routes_and_fast_methodology(self):
        r_index = self.client.get("/")
        self.assertEqual(r_index.status_code, 200)
        html = r_index.get_data(as_text=True)
        self.assertIn("Townhouse", html)
        self.assertIn("Studio (0)", html)
        self.assertIn("escapeHtml", html)

        t0 = time.monotonic()
        r_meth = self.client.get("/methodology")
        elapsed = time.monotonic() - t0
        self.assertEqual(r_meth.status_code, 200)
        self.assertLess(elapsed, 1.5, "Precomputed /methodology should respond quickly")
        meth_html = r_meth.get_data(as_text=True)
        for name in ["Ann Arbor", "Detroit", "East Lansing", "Lansing", "Ypsilanti"]:
            self.assertIn(name, meth_html)

        r_avg = self.client.get("/averages")
        self.assertEqual(r_avg.status_code, 200)

        r_cities = self.client.get("/api/cities")
        self.assertEqual(r_cities.status_code, 200)
        cities_data = r_cities.get_json()["cities"]
        trained_slugs = {c["slug"] for c in cities_data if c["trained"]}
        self.assertTrue(
            {"ann_arbor", "detroit", "east_lansing", "lansing", "ypsilanti"}.issubset(trained_slugs)
        )

    def test_api_predict_across_cities_and_modes(self):
        cases = [
            # (coords, payload, expected_city, expected_mode)
            (
                (42.2808, -83.7430),
                {
                    "address": "300 S State St, Ann Arbor, MI",
                    "beds": 2,
                    "baths": 1,
                    "sqft": 900,
                    "property_type": "Apartment",
                },
                "ann_arbor",
                "model",
            ),
            (
                (42.2411, -83.6129),
                {
                    "address": "957 Sheridan St, Ypsilanti, MI",
                    "beds": 0,
                    "baths": 1,
                    "sqft": 430,
                    "property_type": "Apartment",
                },
                "ypsilanti",
                "model",
            ),
            (
                (42.3314, -83.0458),
                {
                    "address": "1000 Woodward Ave, Detroit, MI",
                    "beds": 2,
                    "baths": 2,
                    "sqft": 1200,
                    "property_type": "Townhouse",
                },
                "detroit",
                "model",
            ),
            (
                (42.7325, -84.5555),
                {
                    "address": "500 S Capitol Ave, Lansing, MI",
                    "beds": 3,
                    "baths": 1.5,
                    "sqft": 1300,
                    "property_type": "Single Family",
                },
                "lansing",
                "model",
            ),
            (
                (42.7369, -84.4839),
                {
                    "address": "400 E Grand River Ave, East Lansing, MI",
                    "beds": 3,
                    "baths": 2,
                    "sqft": 1400,
                    "property_type": "Single Family",
                },
                "east_lansing",
                "comps",
            ),
        ]

        for coords, payload, expected_city, expected_mode in cases:
            with patch("app.geocode_address", return_value=coords):
                resp = self.client.post("/api/predict", json=payload)
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            body = resp.get_json()
            self.assertEqual(body["city"], expected_city)
            self.assertEqual(body["prediction_mode_used"], expected_mode)
            self.assertGreater(body["predicted_price"], 300)
            self.assertLess(body["price_range"]["low"], body["price_range"]["high"])
            self.assertTrue(body["neighborhood"])
            # All returned comps should match requested property type since every test city has them
            for comp in body["comparable_properties"]:
                self.assertEqual(comp["property_type"], payload["property_type"])


if __name__ == "__main__":
    unittest.main()
