"""Appraisal benchmark over the running API server.

Routes each benchmark case through the live /appraise endpoint (which holds a
working Gemini key in its environment) instead of calling the judge in-process.
Use this when the foreground shell lacks the API key but the server has it.

Usage:  python3 benchmark_api.py [--base http://127.0.0.1:8000] [--delay 1.5]
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

from engine import LABELS
from benchmark import DEFAULT_DATASET, evaluate, is_error, load_dataset


def appraise_via_api(base, claim, sources, judge="gemini", timeout=90):
    payload = json.dumps({"answer": claim, "sources": sources, "judge": judge}).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/appraise", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--judge", default="gemini")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--out", default="results_gemini_api.json")
    args = ap.parse_args()

    data = load_dataset(args.dataset)
    cases = data["cases"]

    results, cases_results = [], []
    for i, case in enumerate(cases):
        try:
            resp = appraise_via_api(args.base, case["claim"], case["sources"], judge=args.judge)
            v = resp["verdicts"][0]
            err = is_error(v)
            pred = None if err else v["label"]
            rationale, conf = v.get("rationale"), v.get("confidence")
        except Exception as e:
            err, pred = True, None
            rationale, conf = f"request error: {type(e).__name__}", None
        cases_results.append((case["gold_label"], pred))
        results.append({
            "id": case["id"], "category": case.get("category", ""),
            "claim": case["claim"], "gold": case["gold_label"],
            "predicted": pred, "correct": (not err and pred == case["gold_label"]),
            "error": err, "confidence": conf, "rationale": rationale,
        })
        print(f"  [{case['id']:<7}] gold={case['gold_label']:<13} -> {'ERROR' if err else pred}")
        if args.delay and i < len(cases) - 1:
            time.sleep(args.delay)

    metrics = evaluate(cases_results)

    print("=" * 66)
    print(f"APPRAISAL BENCHMARK (via API) - judge={args.judge}  base={args.base}")
    print("=" * 66)
    print(f"cases: {metrics['total']}   scored: {metrics['scored']}   errors: {metrics['errors']}")
    print(f"accuracy: {metrics['accuracy']:.1%}  ({metrics['correct']}/{metrics['scored']})")
    print("\nper-class (precision / recall / F1):")
    for L in LABELS:
        c = metrics["per_class"][L]
        print(f"  {L:<14} P={c['precision']:.2f}  R={c['recall']:.2f}  "
              f"F1={c['f1']:.2f}  (tp{c['tp']} fp{c['fp']} fn{c['fn']})")
    print("\nconfusion matrix (rows=gold, cols=predicted):")
    cols = list(LABELS) + ["ERROR"]
    print("  " + " " * 14 + " ".join(f"{c[:4]:>5}" for c in cols))
    for g in LABELS:
        row = metrics["confusion"].get(g, {})
        print(f"  {g:<14}" + " ".join(f"{row.get(c, 0):>5}" for c in cols))

    wrong = [r for r in results if not r["correct"]]
    if wrong:
        print(f"\nmisclassifications ({len(wrong)}):")
        for r in wrong:
            tag = "ERROR" if r["error"] else f"{r['gold']}->{r['predicted']}"
            print(f"  [{r['id']}] ({r['category']}) {tag}: {r['claim'][:60]}")

    Path(args.out).write_text(json.dumps(
        {"judge": args.judge, "via": "api", "dataset": data.get("name"),
         "metrics": metrics, "results": results}, indent=2))
    print(f"\nfull results written to {args.out}")


if __name__ == "__main__":
    main()
