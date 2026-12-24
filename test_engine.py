"""Unit tests for the Appraisal core engine. Stdlib-only (unittest) - no installs.

Run:  python3 -m unittest -v test_engine
"""
import io
import json
import os
import unittest
from unittest import mock

import engine
from engine import (
    ClaimVerdict, appraise, decompose, gemini_judge, mock_judge, score, to_dict,
)


def _v(label, cid=1):
    return ClaimVerdict(claim_id=cid, claim="x", label=label, confidence=0.9, rationale="t")


class TestDecompose(unittest.TestCase):
    def test_splits_on_sentence_boundaries(self):
        self.assertEqual(decompose("One. Two! Three? Four."), ["One.", "Two!", "Three?", "Four."])

    def test_empty_and_whitespace(self):
        self.assertEqual(decompose("   "), [])
        self.assertEqual(decompose(""), [])

    def test_strips_outer_whitespace(self):
        self.assertEqual(decompose("  Hello world.  "), ["Hello world."])


class TestMockJudge(unittest.TestCase):
    def test_high_overlap_is_supported(self):
        r = mock_judge("GreenLeaf Clinic is open Monday to Friday",
                       ["GreenLeaf Clinic is open Monday to Friday from 9am to 5pm."])
        self.assertEqual(r["label"], "SUPPORTED")

    def test_low_overlap_is_unverifiable(self):
        r = mock_judge("The clinic was founded in 1987 and won awards",
                       ["The clinic specialises in family medicine."])
        self.assertEqual(r["label"], "UNVERIFIABLE")

    def test_empty_claim_is_unverifiable(self):
        self.assertEqual(mock_judge("", ["source"])["label"], "UNVERIFIABLE")

    def test_label_is_always_valid(self):
        for claim, src in [("x", "y"), ("clinic hours", "clinic hours now"), ("", "")]:
            self.assertIn(mock_judge(claim, [src])["label"], engine.LABELS)


class TestScore(unittest.TestCase):
    def test_all_supported_passes(self):
        g, v = score([_v("SUPPORTED")] * 4)
        self.assertEqual(v, "PASS")
        self.assertAlmostEqual(g, 1.0)

    def test_any_contradiction_escalates(self):
        g, v = score([_v("SUPPORTED")] * 4 + [_v("CONTRADICTED")])
        self.assertEqual(v, "ESCALATE")

    def test_no_support_abstains(self):
        g, v = score([_v("UNVERIFIABLE")] * 4)
        self.assertEqual(v, "ABSTAIN")
        self.assertAlmostEqual(g, 0.0)

    def test_empty_abstains(self):
        g, v = score([])
        self.assertEqual((g, v), (0.0, "ABSTAIN"))

    def test_middle_band_escalates(self):
        g, v = score([_v("SUPPORTED"), _v("UNVERIFIABLE")])  # 0.5 groundedness
        self.assertEqual(v, "ESCALATE")


class TestAppraise(unittest.TestCase):
    def test_end_to_end_pipeline(self):
        res = appraise("Clinic open 9to5. Founded in 1987.", ["Clinic open 9to5."], judge=mock_judge)
        self.assertEqual(res.n_claims, 2)
        self.assertEqual(res.n_supported, 1)
        self.assertEqual(res.n_unverifiable, 1)
        self.assertIn(res.verdict, ("ESCALATE", "ABSTAIN"))
        self.assertEqual(len(res.verdicts), 2)
        self.assertTrue(all(v.claim and v.label for v in res.verdicts))

    def test_audit_trail_is_json_serializable(self):
        res = appraise("A b c d.", ["A b c d."], judge=mock_judge)
        d = to_dict(res)
        self.assertIsInstance(d["verdicts"], list)
        json.dumps(d)  # must not raise


class TestGeminiJudgeOffline(unittest.TestCase):
    def test_missing_key_degrades_safely(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            r = gemini_judge("claim", ["src"])
        self.assertEqual(r["label"], "UNVERIFIABLE")
        self.assertIn("no api key", r["rationale"].lower())

    def test_parses_and_normalizes_response(self):
        inner = json.dumps({
            "label": "contradicted", "confidence": 0.8,
            "rationale": "sources say otherwise", "evidence": "src snippet",
        })
        canned = {"candidates": [{"content": {"parts": [{"text": inner}]}}]}
        body = json.dumps(canned).encode()
        with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(body)):
            r = gemini_judge("claim", ["src"], api_key="***")
        self.assertEqual(r["label"], "CONTRADICTED")  # normalized to upper
        self.assertAlmostEqual(r["confidence"], 0.8)
        self.assertEqual(r["evidence"], "src snippet")

    def test_network_error_degrades_safely(self):
        import urllib.error
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")):
            r = gemini_judge("claim", ["src"], api_key="***")
        self.assertEqual(r["label"], "UNVERIFIABLE")
        self.assertIn("judge error", r["rationale"].lower())


class TestDecomposeRobust(unittest.TestCase):
    """Gemini stress-test: decompose must not fragment on abbreviations,
    decimals, version strings, or single-letter initials."""

    def test_does_not_split_on_abbreviation(self):
        self.assertEqual(
            decompose("Dr. Smith arrived. He left early."),
            ["Dr. Smith arrived.", "He left early."])

    def test_does_not_split_on_decimal(self):
        self.assertEqual(
            decompose("Pi is 3.14. It matters."),
            ["Pi is 3.14.", "It matters."])

    def test_does_not_split_on_initials(self):
        self.assertEqual(
            decompose("J. R. Tolkien wrote it. It is famous."),
            ["J. R. Tolkien wrote it.", "It is famous."])

    def test_does_not_split_on_version(self):
        self.assertEqual(
            decompose("Use v1.2.3 now. Then upgrade."),
            ["Use v1.2.3 now.", "Then upgrade."])

    def test_does_not_split_on_us_abbreviation(self):
        self.assertEqual(
            decompose("The U.S. economy grew. Fast."),
            ["The U.S. economy grew.", "Fast."])


class TestMockJudgeGuard(unittest.TestCase):
    """Gemini flagged a potential ZeroDivisionError on stopword-only claims.
    The `if not ct` guard precedes the division — these tests confirm that
    finding was a false positive, now locked by coverage."""

    def test_stopword_only_claim_does_not_crash(self):
        r = mock_judge("AI is on", ["source text here"])
        self.assertEqual(r["label"], "UNVERIFIABLE")
        self.assertIn("no checkable content", r["rationale"])

    def test_short_words_only_claim(self):
        r = mock_judge("a an the of to", ["source"])
        self.assertEqual(r["label"], "UNVERIFIABLE")


class TestGeminiJudgeRobust(unittest.TestCase):
    """Gemini stress-test: gemini_judge must strip markdown fences, survive
    malformed responses, retry transient 429/5xx, and never leak the key."""

    def test_strips_markdown_fences(self):
        inner = json.dumps({"label": "supported", "confidence": 0.9,
                            "rationale": "ok", "evidence": None})
        wrapped = "```json\n" + inner + "\n```"
        canned = {"candidates": [{"content": {"parts": [{"text": wrapped}]}}]}
        with mock.patch("urllib.request.urlopen",
                        return_value=io.BytesIO(json.dumps(canned).encode())):
            r = gemini_judge("claim", ["src"], api_key="***")
        self.assertEqual(r["label"], "SUPPORTED")
        self.assertAlmostEqual(r["confidence"], 0.9)

    def test_malformed_json_degrades(self):
        canned = {"candidates": [{"content": {"parts": [{"text": "not json at all"}]}}]}
        with mock.patch("urllib.request.urlopen",
                        return_value=io.BytesIO(json.dumps(canned).encode())):
            r = gemini_judge("claim", ["src"], api_key="***")
        self.assertEqual(r["label"], "UNVERIFIABLE")
        self.assertIn("judge error", r["rationale"].lower())

    def test_retries_on_429_then_succeeds(self):
        import urllib.error
        inner = json.dumps({"label": "supported", "confidence": 0.8,
                            "rationale": "ok", "evidence": None})
        canned = {"candidates": [{"content": {"parts": [{"text": inner}]}}]}
        body = json.dumps(canned).encode()
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError("http://x", 429, "Too Many Requests", {}, None)
            return io.BytesIO(body)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                mock.patch("time.sleep"):
            r = gemini_judge("claim", ["src"], api_key="***", max_retries=2)
        self.assertEqual(r["label"], "SUPPORTED")
        self.assertEqual(calls["n"], 2)  # retried once after the 429

    def test_key_not_leaked_in_error(self):
        import urllib.error
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError(
                "http://x", 401, "Unauthorized", {}, None)):
            r = gemini_judge("claim", ["src"], api_key="***")
        self.assertEqual(r["label"], "UNVERIFIABLE")
        self.assertNotIn("sk-secret-123", r["rationale"])  # key never echoed
        self.assertIn("judge error", r["rationale"].lower())


class TestScoreBoundary(unittest.TestCase):
    """Gemini stress-test: abstain-boundary semantics are now explicit
    (at-or-below the abstain threshold -> ABSTAIN, not silently ESCALATE)."""

    def test_at_or_below_threshold_abstains(self):
        g, v = score([_v("SUPPORTED")] + [_v("UNVERIFIABLE")] * 3)  # 0.25
        self.assertAlmostEqual(g, 0.25)
        self.assertEqual(v, "ABSTAIN")

    def test_middle_band_escalates(self):
        g, v = score([_v("SUPPORTED")] * 2 + [_v("UNVERIFIABLE")] * 2)  # 0.5
        self.assertAlmostEqual(g, 0.5)
        self.assertEqual(v, "ESCALATE")


if __name__ == "__main__":
    unittest.main()
