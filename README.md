# Appraisal

[![CI](https://github.com/theoldestdream1/appraisal/actions/workflows/ci.yml/badge.svg)](https://github.com/theoldestdream1/appraisal/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**An open-source epistemic verification layer: it catches ungrounded AI claims before they reach a user.**

Current AI writes with absolute confidence about things it has hallucinated. Appraisal forces AI outputs to *show their receipts — or fall silent.* Every claim in an AI answer is decomposed, checked against the provided sources, scored for groundedness, and either passed, escalated to a human, or abstained on. Every verdict is traceable to a source snippet (a provenance audit trail).

> Built for the **Catalyst Fund — Research Software in the Age of AI** grant. Seeded from the grounding/escalation machinery of a live production AI agent (TempChat), but Appraisal is its own open-source project.

## The pipeline

```
answer + sources
   -> decompose   (split into atomic claims)
   -> route       (map each claim to its source(s))
   -> verify      (NLI / LLM-judge: SUPPORTED | CONTRADICTED | UNVERIFIABLE)
   -> score       (groundedness = share of claims supported)
   -> verdict     (PASS | ESCALATE | ABSTAIN)
   -> audit       (per-claim verdict + evidence snippet)
```

## Benchmark results (seed set, 21 hand-labeled cases)

The verifier was benchmarked against a 21-case hand-labeled seed dataset (7 SUPPORTED / 8 CONTRADICTED / 6 UNVERIFIABLE) spanning entailment, paraphrase, numerical, negation-scope, cross-source, and misconception categories. Two judges were compared:

| Judge | Accuracy | SUPPORTED F1 | CONTRADICTED F1 | UNVERIFIABLE F1 |
|---|---|---|---|---|
| `mock` (lexical overlap) | 42.9% | 0.43 | **0.00** | 0.60 |
| `gemini` (real NLI-style, live API) | **100%** (19/19 scored) | 1.00 | **1.00** | 1.00 |

The mock judge is a deterministic structural placeholder — it cannot detect contradiction (0.00 F1), which is exactly why a real NLI judge is required. The live Gemini judge achieved perfect precision/recall/F1 across all three classes on the scored cases (2 cases were transient API errors, excluded from accuracy rather than silently mis-scored).

> Reproduce: `python3 benchmark.py --judge mock` (offline) and `python3 benchmark_api.py` (live, via the API server). Results: `results_mock.json`, `results_gemini_api.json`.

## Status

- [x] **Backend core engine** (`engine.py`) — decompose / verify (pluggable judge) / score / verdict / audit trail. 17 unit tests passing.
- [x] **REST API** (`api.py`) — FastAPI `POST /appraise` + serves the dashboard. CORS enabled.
- [x] **Frontend demo dashboard** (`web/index.html`) — vanilla HTML/JS (no build step); claim-by-claim view + verdict gauge + audit trail.
- [x] **Public benchmark** — 21-case seed dataset + harness; real results above. Scaling to an established corpus (RAGTruth / SciFact) is next.
- [x] **Open-source packaging** — MIT license + `pyproject.toml` (pip-installable) + test suite. CI is next.

## Quick start

```bash
# offline demo + tests (no API key needed)
python3 demo.py
python3 -m unittest -v test_engine

# benchmark (mock judge, offline)
python3 benchmark.py --judge mock

# REST API + dashboard
pip install -r requirements.txt        # or: pip install -e ".[api]"
uvicorn api:app --reload --port 8000
# open http://localhost:8000  (dashboard)  — or  POST /appraise
```

## Judges

- `mock_judge` — deterministic lexical overlap. **Structural placeholder** for offline tests; it cannot detect contradiction. Proves the pipeline, not accuracy.
- `gemini_judge` — real NLI-style verification via the Gemini API (SUPPORTED / CONTRADICTED / UNVERIFIABLE + confidence + rationale + evidence). Degrades safely to UNVERIFIABLE on error.
- **Upgrade path:** small local fact-check models (HHEM / MiniCheck / DeBERTa-NLI / AlignScore) for cheap per-claim checks without a large LLM — see the `ai-verification-build` skill.

## License

MIT — see `LICENSE`. Open licensing is a Catalyst requirement; the tool, benchmark dataset, and harness are all openly licensed for reuse.
