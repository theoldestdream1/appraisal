"""
Appraisal - core verification engine (MVP backend).

Pipeline (see skill: ai-verification-build):
    decompose -> route -> verify -> score -> correct/abstain/escalate -> audit

Design notes:
- The judge is pluggable. `gemini_judge` calls the Gemini API (real NLI-style
  verification). `mock_judge` is deterministic keyword-overlap, used for offline
  tests/demos (no API call, no rate limit, reproducible).
- No heavy local ML (this VPS has ~254 MiB free). Real deployment can add small
  NLI models (HHEM / MiniCheck / DeBERTa-NLI) or run the judge on a free tier/CI.
- Every verdict is traceable to a source snippet -> the audit trail / provenance.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

LABELS = ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE")


# --------------------------------------------------------------------------- #
# Data models
# --------------------------------------------------------------------------- #
@dataclass
class ClaimVerdict:
    claim_id: int
    claim: str
    label: str                 # SUPPORTED | CONTRADICTED | UNVERIFIABLE
    confidence: float          # 0..1
    rationale: str
    evidence: Optional[str] = None   # source snippet that supports/contradicts


@dataclass
class Appraisal:
    groundedness: float        # 0..1  (share of claims SUPPORTED)
    n_claims: int
    n_supported: int
    n_contradicted: int
    n_unverifiable: int
    verdict: str               # PASS | ESCALATE | ABSTAIN
    verdicts: list = field(default_factory=list)   # list[ClaimVerdict] = audit trail
    abstained: bool = False


def to_dict(appraisal: Appraisal) -> dict:
    return asdict(appraisal)


# --------------------------------------------------------------------------- #
# Stage 1: decompose  (answer -> atomic claims)
# --------------------------------------------------------------------------- #
def decompose(answer: str) -> list[str]:
    """Split an answer into atomic, individually-checkable claims.

    MVP: deterministic sentence split. Upgrade path: an LLM atomic-claim
    decomposer for finer granularity (one claim per assertion).
    """
    parts = re.split(r"(?<=[.!?])\s+", answer.strip())
    return [p.strip() for p in parts if p.strip()]


# --------------------------------------------------------------------------- #
# Stage 2/3: verify  (pluggable judges)
# --------------------------------------------------------------------------- #
_STOP = set(
    "a an the is are was were be been being of to in on for and or but if then "
    "that this these those it its as at by with from can can".split()
)


def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and len(w) > 2}


def mock_judge(claim: str, sources: list[str]) -> dict:
    """Deterministic keyword-overlap judge for offline tests/demos.

    NOT a real NLI model - it cannot detect contradiction, only lexical support.
    It exists so the pipeline can be exercised without an API key or rate limit.
    """
    ct = _tokens(claim)
    if not ct:
        return {"label": "UNVERIFIABLE", "confidence": 0.0,
                "rationale": "no checkable content", "evidence": None}

    best_overlap, best_src = 0.0, None
    for src in sources:
        st = _tokens(src)
        overlap = len(ct & st) / len(ct)
        if overlap > best_overlap:
            best_overlap, best_src = overlap, src

    if best_overlap >= 0.6:
        label, conf = "SUPPORTED", round(min(0.5 + best_overlap / 2, 0.99), 2)
    elif best_overlap >= 0.3:
        label, conf = "UNVERIFIABLE", 0.4
    else:
        label, conf = "UNVERIFIABLE", 0.2

    return {
        "label": label,
        "confidence": conf,
        "rationale": f"lexical overlap {best_overlap:.0%} with best source (mock judge)",
        "evidence": (best_src[:140] + "...") if best_src else None,
    }


def gemini_judge(claim: str, sources: list[str],
                 model: Optional[str] = None,
                 api_key: Optional[str] = None) -> dict:
    """Real NLI-style verification via the Gemini API.

    Returns {label, confidence, rationale, evidence}. Degrades gracefully to
    UNVERIFIABLE on any error so a failed judge never crashes an appraisal.
    """
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return {"label": "UNVERIFIABLE", "confidence": 0.0,
                "rationale": "no API key configured", "evidence": None}
    model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    source_block = "\n\n".join(f"[SOURCE {i + 1}]: {s}" for i, s in enumerate(sources))
    prompt = (
        "You are a strict factual verification engine. Given a CLAIM and SOURCE "
        "documents, decide whether the CLAIM is supported by the sources.\n"
        'Respond with ONLY JSON: {"label": "SUPPORTED|CONTRADICTED|UNVERIFIABLE", '
        '"confidence": 0.0-1.0, "rationale": "one sentence", '
        '"evidence": "the exact source snippet that supports or contradicts, or null"}\n'
        "SUPPORTED = the sources entail the claim. CONTRADICTED = the sources "
        "contradict the claim. UNVERIFIABLE = the sources do not provide enough "
        "information either way.\n\n"
        f"CLAIM: {claim}\n\n{source_block}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
    }).encode()
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode())
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        out = json.loads(text)
        label = str(out.get("label", "UNVERIFIABLE")).upper()
        if label not in LABELS:
            label = "UNVERIFIABLE"
        return {
            "label": label,
            "confidence": float(out.get("confidence", 0.0)),
            "rationale": out.get("rationale", ""),
            "evidence": out.get("evidence"),
        }
    except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, ValueError) as e:
        # Never leak the key; report a safe failure the caller can see + retry.
        return {"label": "UNVERIFIABLE", "confidence": 0.0,
                "rationale": f"judge error: {type(e).__name__}", "evidence": None}


# --------------------------------------------------------------------------- #
# Stage 4/5: score + verdict (correct / abstain / escalate)
# --------------------------------------------------------------------------- #
def score(verdicts: list[ClaimVerdict],
          pass_threshold: float = 0.75,
          abstain_threshold: float = 0.4) -> tuple[float, str]:
    n = len(verdicts)
    if n == 0:
        return 0.0, "ABSTAIN"

    n_sup = sum(1 for v in verdicts if v.label == "SUPPORTED")
    n_con = sum(1 for v in verdicts if v.label == "CONTRADICTED")
    groundedness = n_sup / n

    if n_con > 0:
        verdict = "ESCALATE"          # a contradiction was found -> human review
    elif groundedness >= pass_threshold:
        verdict = "PASS"
    elif groundedness < abstain_threshold:
        verdict = "ABSTAIN"           # too little support -> do not ship
    else:
        verdict = "ESCALATE"          # middle band -> human review
    return groundedness, verdict


# --------------------------------------------------------------------------- #
# Orchestrator: appraise (full pipeline -> audit trail)
# --------------------------------------------------------------------------- #
def appraise(answer: str, sources: list[str],
             judge: Callable = mock_judge,
             pass_threshold: float = 0.75,
             abstain_threshold: float = 0.4) -> Appraisal:
    claims = decompose(answer)
    verdicts: list[ClaimVerdict] = []
    for i, claim in enumerate(claims, 1):
        j = judge(claim, sources)
        verdicts.append(ClaimVerdict(
            claim_id=i, claim=claim, label=j["label"],
            confidence=j["confidence"], rationale=j["rationale"],
            evidence=j.get("evidence"),
        ))

    groundedness, verdict = score(verdicts, pass_threshold, abstain_threshold)
    return Appraisal(
        groundedness=round(groundedness, 3),
        n_claims=len(claims),
        n_supported=sum(1 for v in verdicts if v.label == "SUPPORTED"),
        n_contradicted=sum(1 for v in verdicts if v.label == "CONTRADICTED"),
        n_unverifiable=sum(1 for v in verdicts if v.label == "UNVERIFIABLE"),
        verdict=verdict,
        verdicts=verdicts,
        abstained=(verdict == "ABSTAIN"),
    )
