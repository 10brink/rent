"""
Automated unit & integration tests for the STR Dynamic Pricing & Occupancy stack.

Covers:
  - Michigan event calendar & spatial-temporal proximity features (U-M football, Art Fair, Graduation)
  - Weather climatology fallback
  - Pluggable external CSV schema normalization (including Inside Airbnb available='t'/'f' inversion)
  - End-to-end CatBoost MultiQuantile ADR + Monotonic Occupancy model behavior
  - Strict non-increasing booking probability across price grid
  - Flask endpoints: GET /str, GET /api/str/events, POST /api/str/predict
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import app as app_module
from city_config import CityConfig
from str_inference import (
    STR_ADR_FEATURE_COLS,
    STR_OCC_FEATURE_COLS,
    build_daily_event_lookup,
    build_str_feature_frame,
    climatology_weather_for_date,
    extract_waterfront_flag,
    load_str_models,
    predict_str_horizon,
)
from str_pipeline import (
    compute_two_way_fe_and_instruments,
    expected_calibration_error,
    load_external_str_csv,
    pinball_loss,
)


class TestSTREventsAndFeatures(unittest.TestCase):
    def test_ann_arbor_football_and_art_fair_events_detected(self):
        dates = [
            date(2026, 11, 6),  # Friday eve before U-M vs MSU
            date(2026, 11, 7),  # U-M vs MSU Saturday (Tier 3)
            date(2026, 7, 17),  # Ann Arbor Art Fair (Tier 2)
            date(2026, 5, 2),   # U-M Spring Commencement (Tier 3)
            date(2026, 8, 28),  # U-M Fall Move-In (Tier 2)
            date(2027, 1, 20),  # Quiet winter Wednesday
        ]
        lookup = build_daily_event_lookup("ann_arbor", dates)

        self.assertEqual(lookup[date(2026, 11, 7)]["event_tier"], 3)
        self.assertEqual(lookup[date(2026, 11, 7)]["event_category"], "football_rivalry")
        self.assertEqual(lookup[date(2026, 11, 6)]["is_event_eve"], 1)
        self.assertGreaterEqual(lookup[date(2026, 11, 6)]["event_tier"], 2)

        self.assertEqual(lookup[date(2026, 7, 17)]["event_category"], "art_fair")
        self.assertEqual(lookup[date(2026, 5, 2)]["event_category"], "graduation")
        self.assertEqual(lookup[date(2026, 8, 28)]["event_category"], "move_in")
        self.assertEqual(lookup[date(2027, 1, 20)]["event_tier"], 0)

    def test_spatial_event_proximity_intensity_decays_with_distance(self):
        cfg = CityConfig("ann_arbor")
        # Near Michigan Stadium vs far east Ann Arbor on U-M vs MSU gameday
        df = pd.DataFrame(
            [
                {
                    "stay_date": "2026-11-07",
                    "lead_time_days": 45,
                    "Beds": 3,
                    "Baths": 2.0,
                    "SqFt": 1400,
                    "Property Type": "Single Family",
                    "Cluster_ID": "0",
                    "Latitude": 42.2665,
                    "Longitude": -83.7480,
                    "LTR_Monthly_Baseline": 3200.0,
                },
                {
                    "stay_date": "2026-11-07",
                    "lead_time_days": 45,
                    "Beds": 3,
                    "Baths": 2.0,
                    "SqFt": 1400,
                    "Property Type": "Single Family",
                    "Cluster_ID": "1",
                    "Latitude": 42.2493,
                    "Longitude": -83.6838,
                    "LTR_Monthly_Baseline": 3200.0,
                },
            ]
        )
        feat = build_str_feature_frame(df, cfg, allow_weather_network=False)
        for col in STR_ADR_FEATURE_COLS:
            self.assertIn(col, feat.columns)
        self.assertLess(feat.loc[0, "Distance_To_Event_Venue"], 0.3)
        self.assertGreater(
            feat.loc[0, "Event_Proximity_Intensity"],
            feat.loc[1, "Event_Proximity_Intensity"],
        )

    def test_climatology_weather_seasonal_sanity(self):
        jan = climatology_weather_for_date(date(2026, 1, 15))
        jul = climatology_weather_for_date(date(2026, 7, 15))
        self.assertLess(jan["temp_max_f"], 40.0)
        self.assertGreater(jul["temp_max_f"], 78.0)

    def test_pinball_loss_behavior(self):
        y = np.array([100.0, 200.0, 300.0])
        self.assertAlmostEqual(pinball_loss(y, y, 0.5), 0.0)
        self.assertGreater(pinball_loss(y, y - 20.0, 0.9), pinball_loss(y, y + 20.0, 0.9))

    def test_two_way_fe_instruments_and_ece(self):
        df = pd.DataFrame(
            [
                {"listing_id": "A", "stay_date_obj": date(2026, 11, 7), "nightly_price": 400.0, "booked": 1, "min_nights": 3},
                {"listing_id": "A", "stay_date_obj": date(2026, 11, 8), "nightly_price": 200.0, "booked": 0, "min_nights": 1},
                {"listing_id": "B", "stay_date_obj": date(2026, 11, 7), "nightly_price": 200.0, "booked": 1, "min_nights": 3},
                {"listing_id": "B", "stay_date_obj": date(2026, 11, 8), "nightly_price": 100.0, "booked": 1, "min_nights": 1},
            ]
        )
        fe = compute_two_way_fe_and_instruments(df)
        # Both A and B doubled their price on 11/7 -> double-demeaned relative price should cancel to ~0!
        self.assertAlmostEqual(float(fe.loc[0, "double_demeaned_log_price"]), 0.0, places=5)
        self.assertAlmostEqual(float(fe.loc[0, "comps_booked_share"]), 1.0, places=5)
        self.assertAlmostEqual(float(fe.loc[0, "comps_min_stay_friction"]), 1.0, places=5)
        # Perfect calibration -> ECE = 0
        self.assertAlmostEqual(expected_calibration_error(np.array([0, 1, 0, 1]), np.array([0.0, 1.0, 0.0, 1.0])), 0.0)

    def test_extract_waterfront_flag(self):
        self.assertEqual(extract_waterfront_flag(["Wifi", "Waterfront", "Kitchen"]), 1)
        self.assertEqual(extract_waterfront_flag(["Lake access", "Fire pit"]), 1)
        self.assertEqual(extract_waterfront_flag(["Wifi"], "Cozy Lakefront Cottage"), 1)
        self.assertEqual(extract_waterfront_flag(["Wifi", "Kitchen"], "Downtown Bungalow"), 0)

    def test_pluggable_external_csv_ingestion_inside_airbnb_format(self):
        cfg = CityConfig("ann_arbor")
        sample = pd.DataFrame(
            {
                "id": ["ab_1", "ab_1"],
                "date": ["2026-09-12", "2026-09-13"],
                "price": ["$425.00", "$180.00"],
                "available": ["f", "t"],
                "lat": [42.268, 42.268],
                "lng": [-83.745, -83.745],
                "bedrooms": [2, 2],
                "bathrooms": [1.5, 1.5],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "airbnb_sample.csv"
            sample.to_csv(csv_path, index=False)
            with patch.object(CityConfig, "str_raw_data_dir", new=Path(tmpdir)):
                df, meta = load_external_str_csv(csv_path, cfg)

        self.assertEqual(meta["data_source"], "external_csv")
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df["booked"]), [1, 0])  # 'f' -> booked=1, 't' -> booked=0
        self.assertAlmostEqual(float(df.loc[0, "nightly_price"]), 425.0)
        self.assertGreater(float(df.loc[0, "LTR_Monthly_Baseline"]), 600.0)


class TestSTRTrainedModelAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app_module.app.test_client()

    def test_ann_arbor_str_model_quantiles_monotonicity_and_event_surge(self):
        cfg = CityConfig("ann_arbor")
        if not cfg.has_trained_str_model():
            self.skipTest("Ann Arbor STR model not trained yet")

        adr_model, occ_model, meta = load_str_models("ann_arbor")

        # Compare U-M vs MSU rivalry football Saturday vs quiet winter Wednesday
        gameday = predict_str_horizon(
            city_config=cfg,
            adr_model=adr_model,
            occ_model=occ_model,
            str_metadata=meta,
            lat=42.2684,
            lon=-83.7384,
            beds=3,
            baths=2.0,
            sqft=1400,
            property_type="Single Family",
            cluster_id=3,
            ltr_monthly_baseline=3300.0,
            start_date=date(2026, 11, 7),
            horizon_days=1,
            lead_time_days=45,
            allow_weather_network=False,
        )["check_in_night"]

        winter_midweek = predict_str_horizon(
            city_config=cfg,
            adr_model=adr_model,
            occ_model=occ_model,
            str_metadata=meta,
            lat=42.2684,
            lon=-83.7384,
            beds=3,
            baths=2.0,
            sqft=1400,
            property_type="Single Family",
            cluster_id=3,
            ltr_monthly_baseline=3300.0,
            start_date=date(2027, 1, 20),
            horizon_days=1,
            lead_time_days=10,
            allow_weather_network=False,
        )["check_in_night"]

        # Ordered quantiles
        self.assertLessEqual(gameday["quantiles"]["p10"], gameday["quantiles"]["p50"])
        self.assertLessEqual(gameday["quantiles"]["p50"], gameday["quantiles"]["p90"])

        # Gameday near Michigan Stadium should significantly outprice a quiet winter Wednesday
        self.assertGreater(gameday["optimal_price"], winter_midweek["optimal_price"] * 1.5)

        # Monotonic occupancy curve: higher asked price must never raise booking probability
        curve = gameday["elasticity_curve"]
        probs = [pt["occupancy_prob"] for pt in curve]
        for i in range(len(probs) - 1):
            self.assertGreaterEqual(probs[i], probs[i + 1] - 1e-6)

    def test_str_page_and_events_api(self):
        resp_page = self.client.get("/str")
        self.assertEqual(resp_page.status_code, 200)
        self.assertIn(b"STR Dynamic Pricing", resp_page.data)
        self.assertIn(b'id="is_waterfront"', resp_page.data)
        self.assertNotIn(b"&amp;middot;", resp_page.data)

        resp_ev = self.client.get("/api/str/events?city=ann_arbor&from_date=2026-01-01")
        self.assertEqual(resp_ev.status_code, 200)
        payload = resp_ev.get_json()
        self.assertEqual(payload["city"], "ann_arbor")
        self.assertGreater(len(payload["events"]), 5)

    def test_api_str_predict_endpoint(self):
        cfg = CityConfig("ann_arbor")
        if not cfg.has_trained_str_model():
            self.skipTest("Ann Arbor STR model not trained yet")

        with patch.object(app_module, "geocode_address", return_value=(42.2684, -83.7384)):
            resp = self.client.post(
                "/api/str/predict",
                json={
                    "address": "832 Packard St, Ann Arbor, MI 48104",
                    "beds": 2,
                    "baths": 1.5,
                    "sqft": 1000,
                    "property_type": "Single Family",
                    "check_in_date": "2026-11-07",
                    "horizon_days": 14,
                    "lead_time_days": 45,
                    "is_waterfront": True,
                    "fetch_weather": False,
                },
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["city"], "ann_arbor")
        self.assertTrue(data["is_waterfront"])
        self.assertEqual(data["horizon_days"], 14)
        self.assertEqual(len(data["calendar"]), 14)
        self.assertIn("optimal_price", data["check_in_night"])
        self.assertIn("quantiles", data["check_in_night"])
        self.assertIn("ltr_monthly_baseline", data["summary"])
        self.assertIn("annualized", data)
        self.assertEqual(len(data["annualized"]["monthly_breakdown"]), 12)
        self.assertIn("comparable_str_listings", data)
        self.assertEqual(data["check_in_night"]["event"]["category"], "football_rivalry")
        # Strict RFC 8259 JSON check (no bare NaN / Infinity)
        raw_text = resp.get_data(as_text=True)
        self.assertNotIn("NaN", raw_text)
        json.dumps(data, allow_nan=False)

    def test_api_str_predict_no_event_window_emits_strict_json_nulls(self):
        cfg = CityConfig("ann_arbor")
        if not cfg.has_trained_str_model():
            self.skipTest("Ann Arbor STR model not trained yet")

        # Mid-January window where every day has no configured event (pandas None -> NaN regression test)
        with patch.object(app_module, "geocode_address", return_value=(42.2684, -83.7384)):
            resp = self.client.post(
                "/api/str/predict",
                json={
                    "address": "832 Packard St, Ann Arbor, MI 48104",
                    "beds": 2,
                    "baths": 1.5,
                    "sqft": 1000,
                    "property_type": "Single Family",
                    "check_in_date": "2027-01-10",
                    "horizon_days": 30,
                    "fetch_weather": False,
                },
            )
        self.assertEqual(resp.status_code, 200)
        raw_text = resp.get_data(as_text=True)
        self.assertNotIn("NaN", raw_text)
        parsed = json.loads(raw_text)
        json.dumps(parsed, allow_nan=False)
        self.assertIsNone(parsed["check_in_night"]["event"]["name"])
        self.assertTrue(all(day["event"]["name"] is None for day in parsed["calendar"]))

    def test_api_str_predict_validation_errors(self):
        resp = self.client.post(
            "/api/str/predict",
            json={
                "address": "832 Packard St, Ann Arbor, MI 48104",
                "beds": 2,
                "baths": 1.5,
                "sqft": 1000,
                "property_type": "Single Family",
                "check_in_date": "not-a-date",
                "horizon_days": 999,
            },
        )
        self.assertEqual(resp.status_code, 400)
        err = resp.get_json()["error"]
        self.assertIn("check_in_date", err)
        self.assertIn("horizon_days", err)


if __name__ == "__main__":
    unittest.main()
