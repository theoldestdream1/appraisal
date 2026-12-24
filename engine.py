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
import time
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
# Titles/abbreviations whose trailing period must NOT split a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "rev", "sr", "jr", "st", "vs", "eg",
    "ie", "etc", "inc", "ltd", "co", "corp", "fig", "no", "nos", "vol",
    "pp", "approx", "dept", "est", "min", "max", "ave", "rd",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "u.s", "u.k", "a.m", "p.m", "ph.d", "m.d",
}


def _ends_sentence(fragment: str) -> bool:
    """True if `fragment` ends a real sentence (not an abbreviation, a lone
    initial, or a decimal). Prevents over-splitting on non-boundary periods."""
    m = re.search(r"([.!?])\s*$", fragment)
    if not m:
        return False
    if m.group(1) in "!?":
        return True
    before = fragment[: m.start()].rstrip()
    if not before:
        return False
    found = re.findall(r"[A-Za-z0-9.'-]+$", before)
    token = found[0].lower() if found else ""
    bare = token.rstrip(".")
    if re.fullmatch(r"[a-z]", bare):                 # lone initial, e.g. "J."
        return False
    if bare in _ABBREVIATIONS or token in _ABBREVIATIONS:
        return False
    return True


def decompose(answer: str) -> list[str]:
    """Split an answer into atomic, individually-checkable claims.

    Robust-ish sentence tokenizer with no heavy deps: avoids fragmenting on
    decimals (3.14), version strings (v1.2.3), single-letter initials
    (J. R. Tolkien) and common abbreviations (Dr., U.S., e.g.). Upgrade path:
    an LLM atomic-claim decomposer for finer granularity (one claim per assertion).
    """
    text = answer.strip()
    if not text:
        return []
    # 1) Mask decimal points / version dots so they never act as boundaries.
    masked = re.sub(r"(?<=\d)\.(?=\d)", "\x00", text)
    # 2) Split on sentence-ending punctuation followed by whitespace.
    raw = [p.strip() for p in re.split(r"(?<=[.!?])\s+", masked) if p.strip()]
    # 3) Re-join fragments that end in an abbreviation / initial / decimal.
    claims: list[str] = []
    buffer = ""
    for piece in raw:
        piece = piece.replace("\x00", ".")
        buffer = f"{buffer} {piece}".strip() if buffer else piece
        if _ends_sentence(buffer):
            claims.append(buffer)
            buffer = ""
    if buffer:
        claims.append(buffer)
    return claims


# --------------------------------------------------------------------------- #
# Stage 2/3: verify  (pluggable judges)
# --------------------------------------------------------------------------- #
_STOP = set(
    "a an the is are was were be been being of to in on for and or but if then "
    "that this these those it its as at by with from can".split()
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
        # Guard before any division: a claim with only stopwords/short words
        # yields an empty token set and must not reach len(ct) division.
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


def _extract_json_text(raw: str) -> str:
    """Pull the JSON object out of an LLM response that may be wrapped in
    markdown code fences or surrounded by conversational prose."""
    t = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", t, re.DOTALL)
    if fence:
        t = fence.group(1).strip()
    if not (t.startswith("{") or t.startswith("[")):
        brace = re.search(r"\{.*\}", t, re.DOTALL)
        if brace:
            t = brace.group(0)
    return t


def gemini_judge(claim: str, sources: list[str],
                 model: Optional[str] = None,
                 api_key: Optional[str] = None,
                 timeout: int = 30,
                 max_retries: int = 2) -> dict:
    """Real NLI-style verification via the Gemini API.

    Returns {label, confidence, rationale, evidence}. Degrades gracefully to
    UNVERIFIABLE on any error so a failed judge never crashes an appraisal.
    Retries transient HTTP 429/5xx with exponential backoff (free-tier throttling).
    The API key is sent via header only and never echoed in errors/rationale.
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

    transient = {429, 500, 502, 503, 504}
    last_err = "unknown"
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode())
            # Safe navigation: never assume the response shape.
            text = ""
            candidates = data.get("candidates") if isinstance(data, dict) else None
            if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
                content = candidates[0].get("content", {})
                parts = content.get("parts", []) if isinstance(content, dict) else []
                if isinstance(parts, list) and parts and isinstance(parts[0], dict):
                    text = parts[0].get("text", "") or ""
            out = json.loads(_extract_json_text(text))
            if not isinstance(out, dict):
                raise ValueError("judge output is not a JSON object")
            label = str(out.get("label", "UNVERIFIABLE")).upper()
            if label not in LABELS:
                label = "UNVERIFIABLE"
            try:
                conf = float(out.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            return {
                "label": label,
                "confidence": conf,
                "rationale": out.get("rationale", "") or "",
                "evidence": out.get("evidence"),
            }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code in transient and attempt < max_retries:
                time.sleep(min(2 ** attempt, 8))     # exponential backoff, capped
                continue
            return {"label": "UNVERIFIABLE", "confidence": 0.0,
                    "rationale": f"judge error: HTTP {e.code}", "evidence": None}
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError,
                ValueError, AttributeError, TypeError) as e:
            # Never leak the key; report a safe, sanitized failure.
            return {"label": "UNVERIFIABLE", "confidence": 0.0,
                    "rationale": f"judge error: {type(e).__name__}", "evidence": None}
    return {"label": "UNVERIFIABLE", "confidence": 0.0,
            "rationale": f"judge error: {last_err}", "evidence": None}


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

    # A contradiction is a specific conflict with the sources -> human review.
    # Deliberate: flag it for eyes rather than silently abstain.
    if n_con > 0:
        verdict = "ESCALATE"
    elif groundedness >= pass_threshold:
        verdict = "PASS"
    elif groundedness <= abstain_threshold:
        verdict = "ABSTAIN"           # at or below the bar -> do not ship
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
