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


if __name__ == "__main__":
    unittest.main()
