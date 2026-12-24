"""Appraisal benchmark harness.

Runs a claim-verification judge against a labeled seed dataset and reports
accuracy + per-class precision/recall/F1 + a confusion matrix. Judge errors
(rate limits, missing key) are reported as a FIRST-CLASS reliability metric —
error rate + accuracy over ALL cases — so failures are never hidden behind a
flattering "scored-only" accuracy.

Usage:
  python3 benchmark.py --judge mock
  python3 benchmark.py --judge gemini --delay 0.8 --out results_gemini.json
"""
import argparse
import json
import time
from pathlib import Path

from engine import LABELS, gemini_judge, mock_judge

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE / "benchmark_dataset.json"


def load_dataset(path):
    return json.loads(Path(path).read_text())


def is_error(result):
    r = (result.get("rationale") or "").lower()
    return r.startswith("judge error") or "no api key" in r


def evaluate(cases_results):
    """cases_results: list of (gold_label, predicted_label_or_None).

    Reports accuracy two ways so errors are never hidden:
      - accuracy:           correct / scored   (infra errors excluded)
      - accuracy_over_total: correct / total   (errors count as not-correct)
    plus error_rate as a first-class reliability metric.
    """
    total = len(cases_results)
    errors = sum(1 for _, p in cases_results if p is None)
    scored = [(g, p) for g, p in cases_results if p is not None]
    correct = sum(1 for g, p in scored if g == p)
    accuracy = correct / len(scored) if scored else 0.0
    accuracy_over_total = correct / total if total else 0.0
    error_rate = errors / total if total else 0.0

    per_class = {}
    for L in LABELS:
        tp = sum(1 for g, p in scored if g == L and p == L)
        fp = sum(1 for g, p in scored if g != L and p == L)
        fn = sum(1 for g, p in scored if g == L and p != L)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[L] = {"precision": round(prec, 3), "recall": round(rec, 3),
                        "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}

    cols = list(LABELS) + ["ERROR"]
    confusion = {g: {c: 0 for c in cols} for g in LABELS}
    for g, p in cases_results:
        confusion[g][p if p is not None else "ERROR"] += 1

    return {
        "total": total, "scored": len(scored), "errors": errors,
        "correct": correct, "accuracy": round(accuracy, 3),
        "accuracy_over_total": round(accuracy_over_total, 3),
        "error_rate": round(error_rate, 3),
        "per_class": per_class, "confusion": confusion,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["mock", "gemini"], default="mock")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--delay", type=float, default=0.0,
                    help="seconds to wait between gemini calls (rate-limit safety)")
    ap.add_argument("--out", default=None, help="write full results JSON here")
    args = ap.parse_args()

    data = load_dataset(args.dataset)
    cases = data["cases"]
    judge = gemini_judge if args.judge == "gemini" else mock_judge

    results, cases_results = [], []
    for i, case in enumerate(cases):
        r = judge(case["claim"], case["sources"])
        err = is_error(r)
        pred = None if err else r["label"]
        cases_results.append((case["gold_label"], pred))
        results.append({
            "id": case["id"], "category": case.get("category", ""),
            "claim": case["claim"], "gold": case["gold_label"],
            "predicted": pred, "correct": (not err and pred == case["gold_label"]),
            "error": err, "confidence": r.get("confidence"),
            "rationale": r.get("rationale"),
        })
        if args.judge == "gemini" and args.delay and i < len(cases) - 1:
            time.sleep(args.delay)

    metrics = evaluate(cases_results)

    print("=" * 66)
    print(f"APPRAISAL BENCHMARK - judge={args.judge}  "
          f"dataset={data.get('name','?')} v{data.get('version','?')}")
    print("=" * 66)
    print(f"cases: {metrics['total']}   scored: {metrics['scored']}   "
          f"judge errors: {metrics['errors']} ({metrics['error_rate']:.1%} error rate)")
    print(f"accuracy (over scored):    {metrics['accuracy']:.1%}  "
          f"({metrics['correct']}/{metrics['scored']})")
    print(f"accuracy (over ALL cases): {metrics['accuracy_over_total']:.1%}  "
          f"({metrics['correct']}/{metrics['total']})  <- errors count as not-correct")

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
        print(f"\nmisclassifications / errors ({len(wrong)}):")
        for r in wrong:
            tag = "ERROR" if r["error"] else f"{r['gold']}->{r['predicted']}"
            print(f"  [{r['id']}] ({r['category']}) {tag}: {r['claim'][:64]}")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"judge": args.judge, "dataset": data.get("name"),
             "metrics": metrics, "results": results}, indent=2))
        print(f"\nfull results written to {args.out}")


if __name__ == "__main__":
    main()
