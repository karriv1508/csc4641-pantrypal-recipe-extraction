"""How well do the review flag and the confidence point to wrong records?

Reads the saved per-line predictions (results/12types/predictions_<model>_<set>.jsonl), decodes each
predicted line again, and compares the review flag, the not-an-ingredient check, and the confidence
with whether the decoded quantity, unit, and ingredient are right (the field accuracy of
evaluate_12types.py). It runs no model, so the numbers can be checked on any machine.

  python scripts/evaluate_review.py
Writes results/12types/review.json and review.md.

A line's confidence is the lowest probability the tagger gave any labeled word (RoBERTa: the softmax
probability of the tag Viterbi chose; CRF: the marginal probability of the chosen tag). The saved
predictions keep that line value, which is all the review flag uses.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pantrypal.decode import decode  # noqa: E402

RESULTS = ROOT / "results" / "12types"
MODELS = ["rules", "crf", "roberta"]
SETS = ["tasteset-test", "unseen", "scraped"]
SET_NAMES = {"tasteset-test": "TASTEset test", "unseen": "unseen lines", "scraped": "Pinch of Yum"}
BANDS = [(0.0, 0.6), (0.6, 0.9), (0.9, 0.99), (0.99, 1.01)]  # 0.6 is the review threshold


def band_name(lo, hi):
    return f"{lo:g} to {hi:g}" if hi <= 1 else f"{lo:g} and above"


def reason_kind(reason):
    """'low confidence (0.458)' -> 'low confidence'; 'conditional: ...' -> 'conditional'."""
    return reason.split(" (")[0].split(":")[0]


def load(model, test_set, results=RESULTS):
    path = Path(results) / f"predictions_{model}_{test_set}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def review_stats(rows):
    n = len(rows)
    flagged = rejected = marked_n = errors = caught = 0
    reasons, reason_err = Counter(), Counter()
    bands = {band_name(*b): [0, 0] for b in BANDS}  # lines, field errors
    high_conf_errors = 0
    for r in rows:
        conf = r["confidence"]
        rec = decode(r["words"], r["pred"], probs=None if conf is None else [conf] * len(r["words"]), text=r["text"])
        assert rec["confidence"] == conf
        err = not r["fields_correct"]
        marked = rec["needs_review"] or not rec["is_ingredient"]
        flagged += rec["needs_review"]
        rejected += not rec["is_ingredient"]
        marked_n += marked  # a line the tagger found nothing in is both rejected and flagged
        errors += err
        caught += err and marked
        kinds = {reason_kind(x) for x in rec["review_reasons"]}
        if not rec["is_ingredient"]:
            kinds.add("not an ingredient")
        for k in kinds:
            reasons[k] += 1
            reason_err[k] += err
        if conf is not None:
            b = next(band_name(lo, hi) for lo, hi in BANDS if lo <= conf < hi)
            bands[b][0] += 1
            bands[b][1] += err
            high_conf_errors += err and conf >= 0.9
    out = {"lines": n, "flagged": flagged, "rejected": rejected, "marked": marked_n,
           "marked_rate": round(marked_n / n, 4), "field_errors": errors, "errors_caught": caught,
           "errors_among_marked": round(caught / marked_n, 4) if marked_n else None,
           "errors_among_unmarked": round((errors - caught) / (n - marked_n), 4),
           "by_reason": {k: {"lines": reasons[k], "field_errors": reason_err[k]} for k in sorted(reasons)}}
    if any(r["confidence"] is not None for r in rows):
        out["confidence_bands"] = {b: {"lines": v[0], "field_errors": v[1],
                                       "field_acc": round(1 - v[1] / v[0], 4) if v[0] else None}
                                   for b, v in bands.items()}
        out["errors_with_confidence_0.9_or_more"] = high_conf_errors
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    a = ap.parse_args()
    res = {m: {s: review_stats(load(m, s, a.results)) for s in SETS} for m in MODELS}
    out = Path(a.results)
    (out / "review.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    L = ["# Review flag and confidence", "",
         "Marked = flagged for review (`needs_review`) or marked as not an ingredient. A field error is a line whose",
         "decoded quantity, unit, or ingredient is wrong (the field accuracy of metrics.md).", "",
         "| Model | Test set | Lines | Marked | Field errors | Errors caught | Errors among marked | Errors among unmarked |",
         "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for s in SETS:
            r = res[m][s]
            L.append(f"| {m} | {SET_NAMES[s]} | {r['lines']} | {r['marked']} ({100 * r['marked_rate']:.1f}%) | "
                     f"{r['field_errors']} | {r['errors_caught']} of {r['field_errors']} | "
                     f"{100 * r['errors_among_marked']:.0f}% | {100 * r['errors_among_unmarked']:.1f}% |")
    L += ["", "## Reasons", "", "A line can have several reasons.", "",
          "| Model | Test set | Reason | Lines | Field errors |", "|---|---|---|---|---|"]
    for m in MODELS:
        for s in SETS:
            for k, v in res[m][s]["by_reason"].items():
                L.append(f"| {m} | {SET_NAMES[s]} | {k} | {v['lines']} | {v['field_errors']} |")
    L += ["", "## Confidence", "",
          "Confidence = the lowest probability the tagger gave any labeled word. The rules give none.", "",
          "| Model | Test set | " + " | ".join(f"conf. {band_name(*b)}: lines (wrong)" for b in BANDS)
          + " | Field errors with conf. 0.9 or more |", "|---|---|" + "---|" * len(BANDS) + "---|"]
    for m in ("crf", "roberta"):
        for s in SETS:
            r = res[m][s]
            cells = [f"{v['lines']} ({v['field_errors']})" for v in r["confidence_bands"].values()]
            L.append(f"| {m} | {SET_NAMES[s]} | " + " | ".join(cells)
                     + f" | {r['errors_with_confidence_0.9_or_more']} of {r['field_errors']} |")
    (out / "review.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
