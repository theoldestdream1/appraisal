"""API tests for the Appraisal FastAPI app (httpx / TestClient).

Covers the Gemini stress-test findings: input validation (DoS / cost-bomb caps),
judge validation (no silent fallback), rate limiting, and the endpoint contract.

Run:  python3 -m unittest -v test_api
"""
import unittest

from fastapi.testclient import TestClient

import api
from api import app, _rate_limited


class TestHealth(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_ok(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["service"], "appraisal")
        self.assertIn("gemini_configured", body)
        self.assertIsInstance(body["gemini_configured"], bool)


class TestAppraiseEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_appraise_mock_returns_structure(self):
        r = self.client.post("/appraise", json={
            "answer": "GreenLeaf Clinic is open Monday to Friday from 9am to 5pm.",
            "sources": ["GreenLeaf Clinic is open Monday to Friday from 9am to 5pm."],
            "judge": "mock",
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for key in ("verdict", "groundedness", "verdicts", "n_claims",
                    "n_supported", "n_contradicted", "n_unverifiable"):
            self.assertIn(key, body)
        self.assertGreaterEqual(body["n_claims"], 1)

    def test_invalid_judge_rejected_422(self):
        # judge must be Literal["mock","gemini"] -> invalid value is a hard 422,
        # never a silent fallback to the mock judge.
        r = self.client.post("/appraise", json={
            "answer": "Some claim text here.", "sources": ["src"], "judge": "gpt4",
        })
        self.assertEqual(r.status_code, 422)

    def test_oversized_answer_rejected_422(self):
        r = self.client.post("/appraise", json={
            "answer": "a" * (api.MAX_ANSWER_CHARS + 1),
            "sources": ["ok source."], "judge": "mock",
        })
        self.assertEqual(r.status_code, 422)

    def test_too_many_sources_rejected_422(self):
        r = self.client.post("/appraise", json={
            "answer": "Some claim text.",
            "sources": ["s"] * (api.MAX_SOURCES + 1), "judge": "mock",
        })
        self.assertEqual(r.status_code, 422)

    def test_oversized_source_rejected_422(self):
        r = self.client.post("/appraise", json={
            "answer": "Some claim text.",
            "sources": ["s" * (api.MAX_SOURCE_CHARS + 1)], "judge": "mock",
        })
        self.assertEqual(r.status_code, 422)

    def test_threshold_out_of_range_rejected_422(self):
        r = self.client.post("/appraise", json={
            "answer": "Some claim.", "sources": ["src"], "judge": "mock",
            "pass_threshold": 1.5,
        })
        self.assertEqual(r.status_code, 422)

    def test_missing_fields_rejected_422(self):
        r = self.client.post("/appraise", json={"sources": ["src"]})
        self.assertEqual(r.status_code, 422)


class TestRateLimiter(unittest.TestCase):
    def test_limited_after_max_hits(self):
        old_max = api._RATE_MAX
        api._RATE_MAX = 3
        ip = "test-rate-ip"
        api._rate_hits.pop(ip, None)
        try:
            results = [api._rate_limited(ip) for _ in range(5)]
            # first 3 within budget -> False (not limited); then True (limited)
            self.assertEqual(results, [False, False, False, True, True])
        finally:
            api._RATE_MAX = old_max
            api._rate_hits.pop(ip, None)

    def test_window_eviction_frees_budget(self):
        old_window = api._RATE_WINDOW
        api._RATE_WINDOW = 0  # every prior hit is immediately "expired"
        ip = "test-evict-ip"
        api._rate_hits.pop(ip, None)
        try:
            api._rate_limited(ip)
            api._rate_limited(ip)
            self.assertFalse(api._rate_limited(ip))  # never limited with a 0s window
        finally:
            api._RATE_WINDOW = old_window
            api._rate_hits.pop(ip, None)


if __name__ == "__main__":
    unittest.main()
