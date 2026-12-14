import unittest

import app as rent_app


class TestVpsApiSupport(unittest.TestCase):
    def setUp(self):
        self.client = rent_app.app.test_client()

    def test_health_endpoint_returns_trained_cities(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertIsInstance(payload["cities"], list)
        self.assertIn("ann_arbor", payload["cities"])
        self.assertIsInstance(payload["str_cities"], list)

    def test_allowed_origin_receives_cors_headers(self):
        resp = self.client.get(
            "/api/cities",
            headers={"Origin": "https://10brink.github.io"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.headers.get("Access-Control-Allow-Origin"),
            "https://10brink.github.io",
        )
        self.assertIn("Origin", resp.headers.get("Vary", ""))

    def test_options_preflight_returns_204_with_cors_headers(self):
        resp = self.client.options(
            "/api/predict",
            headers={"Origin": "http://localhost:4321"},
        )
        self.assertEqual(resp.status_code, 204)
        self.assertEqual(
            resp.headers.get("Access-Control-Allow-Origin"),
            "http://localhost:4321",
        )
        self.assertIn("POST", resp.headers.get("Access-Control-Allow-Methods", ""))

    def test_disallowed_origin_omits_cors_header(self):
        resp = self.client.get(
            "/api/cities",
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.headers.get("Access-Control-Allow-Origin"))


if __name__ == "__main__":
    unittest.main()
