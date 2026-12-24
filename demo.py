"""
Appraisal - offline demo (mock judge). Proves the full pipeline runs end-to-end:
decompose -> verify -> score -> verdict -> audit trail. No API key / rate limit.

Run:  python3 demo.py
"""
import json

from engine import appraise, mock_judge, to_dict

ANSWER = (
    "GreenLeaf Clinic is open Monday to Friday from 9am to 5pm. "
    "Patients can book appointments by phone or through the website. "
    "The clinic was founded in 1987 and has received three national healthcare awards."
)

SOURCES = [
    "GreenLeaf Clinic is open Monday to Friday from 9am to 5pm.",
    "Patients can book appointments by phone or through the website.",
    "The clinic specialises in general practice and family medicine.",
]


def main() -> None:
    print("=" * 72)
    print("APPRAISAL - core verification engine (MVP, mock judge)")
    print("=" * 72)
    print("\nANSWER UNDER REVIEW:\n")
    for i, s in enumerate(_split(ANSWER), 1):
        print(f"  claim {i}: {s}")
    print("\nSOURCES:\n")
    for i, s in enumerate(SOURCES, 1):
        print(f"  source {i}: {s}")

    result = appraise(ANSWER, SOURCES, judge=mock_judge)

    print("\n" + "-" * 72)
    print("PER-CLAIM VERDICTS (audit trail):")
    print("-" * 72)
    for v in result.verdicts:
        print(f"  [{v.label:>13}] (conf {v.confidence:.2f})  {v.claim}")
        print(f"                 -> {v.rationale}")

    print("\n" + "-" * 72)
    print("RESULT")
    print("-" * 72)
    print(f"  groundedness : {result.groundedness:.1%}")
    print(f"  claims       : {result.n_claims} total | "
          f"{result.n_supported} supported | "
          f"{result.n_contradicted} contradicted | "
          f"{result.n_unverifiable} unverifiable")
    print(f"  VERDICT      : {result.verdict}")

    print("\nPLAIN-ENGLISH TAKEAWAY:")
    if result.verdict == "PASS":
        print("  Every claim is grounded in the sources. Safe to ship.")
    elif result.verdict == "ESCALATE":
        print(f"  {result.n_unverifiable + result.n_contradicted} of {result.n_claims} "
              "claims could NOT be verified (or were contradicted). "
              "Flagged for human review instead of shipping a possibly-hallucinated answer.")
    else:
        print("  Too little support in the sources. The system abstains rather than guess.")

    print("\nFULL JSON (audit trail):")
    print(json.dumps(to_dict(result), indent=2))


def _split(answer: str) -> list[str]:
    import re
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", answer.strip()) if p.strip()]


if __name__ == "__main__":
    main()
