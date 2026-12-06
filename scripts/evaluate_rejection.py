"""Does the extractor say "not an ingredient" to text that is not one, and keep real ingredient lines?

  non-ingredient set  data/eval/non_ingredient_lines.tsv: every other piece of text on a saved recipe page
                      (headings, instruction steps, recipe-card details, blog text, comments, menus), made by
                      scripts/build_non_ingredient_set.py. A line wrongly kept as an ingredient is a false accept;
                      a false accept that is not even flagged for review is a silent accept.
  ingredient sets     the TASTEset test split and the Pinch of Yum test set. A real ingredient line marked as
                      not an ingredient is a false reject.

  python scripts/evaluate_rejection.py [--models rules crf roberta]
Writes results/12types/rejection.json and rejection.md.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pantrypal.data import scraped_gold, tasteset  # noqa: E402
from pantrypal.decode import decode  # noqa: E402
from pantrypal.labels import repair  # noqa: E402
from pantrypal.taggers import load_tagger  # noqa: E402
from pantrypal.textproc import prepare  # noqa: E402

NEGATIVES = ROOT / "data" / "eval" / "non_ingredient_lines.tsv"


def load_negatives(path=NEGATIVES):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            cat, text = line.split("\t", 1)
            rows.append({"category": cat, "text": text})
    return rows


def records(tagger, items):
    """items: dicts with words and text -> decoded records."""
    out = tagger.predict([it["words"] for it in items])
    return [decode(it["words"], repair(tags), probs=conf, text=it["text"]) for it, (tags, conf) in zip(items, out)]


def evaluate(model, negatives, positives):
    tagger = load_tagger(model)
    neg_items = []
    for r in negatives:
        clean, words, _ = prepare(r["text"])
        neg_items.append({"words": words, "text": clean, "category": r["category"]})
    neg = records(tagger, neg_items)
    by_cat, acc_cat = Counter(it["category"] for it in neg_items), Counter()
    accepted = []
    for it, rec in zip(neg_items, neg):
        if rec["is_ingredient"]:
            acc_cat[it["category"]] += 1
            accepted.append({"category": it["category"], "text": it["text"], "ingredient": rec["ingredient"],
                             "flagged": rec["needs_review"]})
    silent = sum(not x["flagged"] for x in accepted)
    res = {"non_ingredient_lines": len(neg), "false_accepts": len(accepted),
           "false_accept_rate": round(len(accepted) / len(neg), 4),
           "silent_accepts": silent, "silent_accept_rate": round(silent / len(neg), 4),
           "by_category": {c: {"lines": by_cat[c], "false_accepts": acc_cat[c]} for c in sorted(by_cat)},
           "accepted_lines": accepted, "ingredient_sets": {}}
    for name, recs in positives.items():
        pos = records(tagger, recs)
        rejected = [{"text": r["text"], "reason": d["reject_reason"]} for r, d in zip(recs, pos) if not d["is_ingredient"]]
        res["ingredient_sets"][name] = {"lines": len(recs), "false_rejects": len(rejected),
                                        "false_reject_rate": round(len(rejected) / len(recs), 4),
                                        "rejected_lines": rejected}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rules", "crf", "roberta"])
    ap.add_argument("--out", default=str(ROOT / "results" / "12types"))
    a = ap.parse_args()
    negatives = load_negatives()
    positives = {"tasteset-test": tasteset("test"), "scraped": scraped_gold()}
    results = {m: evaluate(m, negatives, positives) for m in a.models}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rejection.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    cats = sorted(next(iter(results.values()))["by_category"])
    L = ["# Non-ingredient input", "",
         f"False accepts: non-ingredient lines kept as ingredients ({len(negatives)} lines from a saved recipe page).",
         "Silent accepts: false accepts that are not even flagged for review.",
         "False rejects: real ingredient lines marked as not an ingredient.", "",
         "| Model | False accepts | Silent accepts | " + " | ".join(f"{c} (false accepts)" for c in cats)
         + " | False rejects, TASTEset test | False rejects, Pinch of Yum |",
         "|---|---|---|" + "---|" * len(cats) + "---|---|"]
    for m, r in results.items():
        cells = [f"{r['by_category'][c]['false_accepts']}/{r['by_category'][c]['lines']}" for c in cats]
        ts, sc = r["ingredient_sets"]["tasteset-test"], r["ingredient_sets"]["scraped"]
        L.append(f"| {m} | {r['false_accepts']}/{r['non_ingredient_lines']} ({100 * r['false_accept_rate']:.1f}%) | "
                 f"{r['silent_accepts']} ({100 * r['silent_accept_rate']:.1f}%) | "
                 + " | ".join(cells) + f" | {ts['false_rejects']}/{ts['lines']} | {sc['false_rejects']}/{sc['lines']} |")
        print(L[-1], flush=True)
    for m, r in results.items():
        L += ["", f"## {m}: non-ingredient lines kept as ingredients", ""]
        L += [f"- ({x['category']}) {x['text']}  →  {x['ingredient']}" + ("" if x["flagged"] else "  (not flagged)")
              for x in r["accepted_lines"]] or ["- none"]
        rej = [x for s in r["ingredient_sets"].values() for x in s["rejected_lines"]]
        L += ["", f"## {m}: ingredient lines marked as not an ingredient", ""]
        L += [f"- {x['text']}  ({x['reason']})" for x in rej] or ["- none"]
    (out / "rejection.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out / 'rejection.json'} and {out / 'rejection.md'}")


if __name__ == "__main__":
    main()
