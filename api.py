"""
Appraisal - FastAPI wrapper around the core engine.

Run locally:  uvicorn api:app --reload --port 8000
Then:         POST /appraise  {"answer": "...", "sources": ["..."], "judge": "mock"|"gemini"}
"""
import os
import time
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from engine import appraise, gemini_judge, mock_judge

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="Appraisal", version="0.1.0",
              description="Open-source epistemic verification layer: catches ungrounded AI claims.")

# Restrict CORS to the local dashboard origin. The dashboard is served same-origin
# from "/", so this only matters if the UI is opened from elsewhere. NOT a wildcard:
# a wildcard lets any page a visitor opens drive the local API + burn the Gemini key.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# --- Input limits (bound per-request cost; prevent DoS / Gemini cost bombs) ----
MAX_ANSWER_CHARS = int(os.environ.get("APPRAISAL_MAX_ANSWER_CHARS", "20000"))
MAX_SOURCES = int(os.environ.get("APPRAISAL_MAX_SOURCES", "10"))
MAX_SOURCE_CHARS = int(os.environ.get("APPRAISAL_MAX_SOURCE_CHARS", "20000"))

# --- Rate limiting (in-memory sliding window per client IP; single-worker MVP) --
_RATE_MAX = int(os.environ.get("APPRAISAL_RATE_LIMIT_MAX", "30"))
_RATE_WINDOW = int(os.environ.get("APPRAISAL_RATE_LIMIT_WINDOW", "60"))
_rate_hits: dict = defaultdict(deque)


def _rate_limited(ip: str) -> bool:
    """Return True if this IP has exceeded the window's request budget."""
    now = time.monotonic()
    q = _rate_hits[ip]
    while q and now - q[0] > _RATE_WINDOW:
        q.popleft()
    if len(q) >= _RATE_MAX:
        return True
    q.append(now)
    return False


class AppraiseRequest(BaseModel):
    answer: str = Field(..., max_length=MAX_ANSWER_CHARS)
    sources: list[str] = Field(..., max_length=MAX_SOURCES)
    judge: Literal["mock", "gemini"] = "mock"      # invalid value -> 422, no silent fallback
    pass_threshold: float = Field(0.75, ge=0.0, le=1.0)
    abstain_threshold: float = Field(0.4, ge=0.0, le=1.0)

    @field_validator("sources")
    @classmethod
    def _sources_within_size(cls, v: list[str]) -> list[str]:
        for s in v:
            if len(s) > MAX_SOURCE_CHARS:
                raise ValueError(f"each source must be <= {MAX_SOURCE_CHARS} characters")
        return v


@app.get("/health")
def health() -> dict:
    return {
        "ok": True, "service": "appraisal", "version": "0.1.0",
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    }


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the demo dashboard so the whole stack runs from one command."""
    return FileResponse(WEB_DIR / "index.html")


@app.post("/appraise")
def appraise_endpoint(req: AppraiseRequest, request: Request) -> dict:
    # Deliberately a sync `def`: FastAPI runs sync endpoints in a worker threadpool,
    # so the blocking urllib judge call does NOT stall the event loop (an `async def`
    # doing blocking I/O would). Rate limiting + input caps bound concurrency/cost.
    ip = request.client.host if request.client else "unknown"
    if _rate_limited(ip):
        raise HTTPException(status_code=429, detail="rate limit exceeded; try again shortly")
    judge = gemini_judge if req.judge == "gemini" else mock_judge
    result = appraise(
        req.answer, req.sources, judge=judge,
        pass_threshold=req.pass_threshold, abstain_threshold=req.abstain_threshold,
    )
    return asdict(result)
