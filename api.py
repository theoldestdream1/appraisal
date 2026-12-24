"""
Appraisal - FastAPI wrapper around the core engine.

Run locally:  uvicorn api:app --reload --port 8000
Then:         POST /appraise  {"answer": "...", "sources": ["..."], "judge": "mock"|"gemini"}
"""
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

WEB_DIR = Path(__file__).resolve().parent / "web"

from engine import appraise, gemini_judge, mock_judge
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Appraisal", version="0.1.0",
              description="Open-source epistemic verification layer: catches ungrounded AI claims.")

# Allow the demo dashboard (served separately or opened as a file) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppraiseRequest(BaseModel):
    answer: str
    sources: list[str]
    judge: str = "mock"          # "mock" (offline) | "gemini" (real NLI-style)
    pass_threshold: float = 0.75
    abstain_threshold: float = 0.4


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "appraisal", "version": "0.1.0"}


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the demo dashboard so the whole stack runs from one command."""
    return FileResponse(WEB_DIR / "index.html")


@app.post("/appraise")
def appraise_endpoint(req: AppraiseRequest) -> dict:
    judge = gemini_judge if req.judge == "gemini" else mock_judge
    result = appraise(
        req.answer, req.sources, judge=judge,
        pass_threshold=req.pass_threshold, abstain_threshold=req.abstain_threshold,
    )
    return asdict(result)
