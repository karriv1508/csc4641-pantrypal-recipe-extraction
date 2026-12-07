"""PantryPal ingredient-line extractor: raw ingredient lines in, one structured record per line out.

Examples
  python predict.py "1 1/2 cups whole milk" "2 cloves garlic, minced"
  python predict.py --file my_recipe.txt --scale 2          # one ingredient per line
  python predict.py --model crf --tags "1 (15 oz) can black beans, drained"
  echo "salt and pepper to taste" | python predict.py --format json     # one JSON record per line
  python predict.py --format pretty "2 eggs"                            # the same, indented
  python predict.py --recipes data_processed/scraped_clean.jsonl --out results/12types/scraped_predictions.jsonl
  python predict.py --compare "3-4 boneless skinless chicken thighs, cut into bite-size pieces"
  python predict.py --url https://pinchofyum.com/banana-bread-muffins --scale 2
  python predict.py --html samples/scraped_raw_scraped-pinchofyum-0000.html   # offline copy of a page

Models: roberta (default, fine-tuned RoBERTa-base; the CRF is used if it is not downloaded),
crf (baseline), rules (baseline). --compare runs all three on the same lines side by side.
Output formats: view (default, one field per line), json (one record per line), pretty (indented JSON).
The JSON fields are described in the README, section "Output fields".
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pantrypal.decode import decode, scale  # noqa: E402
from pantrypal.labels import repair, spans  # noqa: E402
from pantrypal.taggers import load_tagger, roberta_dir  # noqa: E402
from pantrypal.textproc import detok, prepare  # noqa: E402

SHORT = {"QUANTITY": "QTY", "PHYSICAL_QUALITY": "QUALITY", "TRADE_NAME": "BRAND"}


def run(tagger, lines):
    prepped = [prepare(x) for x in lines]
    outs = tagger.predict([w for _, w, _ in prepped])
    recs = []
    for raw, (clean, words, offsets), (tags, conf) in zip(lines, prepped, outs):
        tags = repair(tags)
        rec = {"raw": raw, **decode(words, tags, probs=conf, text=clean)}
        rec["entities"] = [{"type": t, "text": detok(words[a:b]),
                            "start": offsets[a][0], "end": offsets[b - 1][1]}
                           for t, a, b in spans(tags)] if rec["is_ingredient"] else []
        recs.append((rec, words, tags))
    return recs


def marked(words, tags):
    """Words with each entity in brackets and its type after it: '[2]QTY [cups]UNIT [flour]FOOD'."""
    out, i = [], 0
    for t, a, b in spans(tags) + [(None, len(words), len(words))]:
        out += words[i:a]
        if t:
            out.append(f"[{detok(words[a:b])}]{SHORT.get(t, t)}")
        i = b
    return " ".join(out)


def amount_text(q):
    """The quantity as written, and its value when that reads differently: '1 1/2 (= 1.5)'."""
    if not q:
        return None
    if not q["scalable"]:
        return f"{q['text']} (no fixed amount)"
    text = q["text"] or "1"
    value = f"{q['min']:g}-{q['max']:g}" if q["min"] != q["max"] else f"{q['value']:g}"
    return text if value == text else f"{text} (= {value})"


def fields(rec, factor=1):
    """The record as (name, value) rows, named as in the JSON. Empty fields are left out, except the
    ingredient and the quantity, whose absence matters."""
    join = ", ".join
    rows = [("ingredient", rec["ingredient"] or "(none found)"),
            ("quantity", amount_text(rec["quantity"]) or "(none found)"),
            ("unit", rec["unit"]),
            ("package", rec["package"] and f"{rec['package']['quantity']:g} {rec['package']['unit']}"),
            ("preparation", join(rec["preparation"])), ("qualities", join(rec["qualities"])),
            ("purpose", rec["purpose"]), ("brand", join(rec["brand"])),
            ("alternatives", join(rec["alternatives"])), ("also", join(rec["also"])),
            ("optional", "yes" if rec["optional"] else None),
            ("notes", "; ".join(n for n in rec["notes"] if not (rec["optional"] and n.lower() == "optional")))]
    if factor != 1:
        scaled = scale(rec, factor) or "not scaled (no fixed amount)"
        if rec["conditions"]:
            scaled += "   (check: " + "; ".join(rec["conditions"]) + ")"
        rows.append((f"scaled x{factor:g}", scaled))
    conf, cov = rec["confidence"], rec["coverage"]
    rows.append(("confidence", ("n/a" if conf is None else f"{conf:g}")
                 + (f"   coverage {cov:g}" if cov is not None and cov < 1 else "")))
    if rec["needs_review"]:
        rows.append(("needs review", "; ".join(rec["review_reasons"])))
    return [(k, v) for k, v in rows if v]


def show(rec, words, tags, factor, with_tags=False):
    print(rec["raw"])
    if with_tags:
        print(f"  {'tags':13s} {marked(words, tags)}")
    if not rec["is_ingredient"]:
        print(f"  not an ingredient line ({rec['reject_reason']})" + ("; needs review" if rec["needs_review"] else ""))
    else:
        for k, v in fields(rec, factor):
            print(f"  {k:13s} {v}")
    print()


def compare(lines, model_path=None):
    """Run every available model on the same lines and print their tags and fields side by side."""
    taggers = []
    for name in ("rules", "crf", "roberta"):
        try:
            taggers.append(load_tagger(name, model_path if name == "roberta" else None))
        except (OSError, IOError, ImportError) as e:
            print(f"({name} skipped: {type(e).__name__}; see README, Saved RoBERTa model)\n")
    results = [run(t, lines) for t in taggers]
    for k, line in enumerate(lines):
        print(line)
        for t, recs in zip(taggers, results):
            rec, words, tags = recs[k]
            print(f"  {t.name:8s} {marked(words, tags)}")
            if not rec["is_ingredient"]:
                print(f"  {'':8s} -> not an ingredient line ({rec['reject_reason']})"
                      + (" | needs review" if rec["needs_review"] else ""))
                continue
            shown = [(n, v) for n, v in fields(rec) if n in
                     ("ingredient", "quantity", "unit", "package", "preparation", "notes")]
            print(f"  {'':8s} -> " + " | ".join(f"{n}: {v}" for n, v in shown)
                  + (" | needs review" if rec["needs_review"] else ""))
        print()


def recipe_lines(url=None, html_path=None):
    """Title and ingredient lines of one recipe page (schema.org data, read by recipe-scrapers)."""
    from recipe_scrapers import scrape_html
    if html_path:
        html = Path(html_path).read_text(encoding="utf-8")
    else:
        import requests
        html = requests.get(url, timeout=30, headers={"User-Agent": "MSOE-CSC4641-student-project"}).text
    sc = scrape_html(html, org_url=url or "https://example.com/", supported_only=False)
    return sc.title(), [x for x in sc.ingredients() if x.strip()]


def read_lines(a):
    """Ingredient lines from the command line, a page (--url/--html), a file, or stdin."""
    if a.lines:
        return a.lines
    if a.file:
        return [l.rstrip("\n") for l in open(a.file, encoding="utf-8")]
    return [l.rstrip("\n") for l in sys.stdin]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lines", nargs="*", help="ingredient lines (reads stdin if none and no --file)")
    ap.add_argument("--file", help="text file, one ingredient line per line")
    ap.add_argument("--recipes", help="JSONL of recipes with an 'ingredients' list (e.g. scraped_clean.jsonl)")
    ap.add_argument("--out", help="with --recipes: where to write the JSONL of records")
    ap.add_argument("--model", choices=["roberta", "crf", "rules"],
                    help="default: roberta, or crf if the RoBERTa model is not downloaded")
    ap.add_argument("--model-path", help="override the saved model location")
    ap.add_argument("--format", choices=["view", "json", "pretty"], default="view",
                    help="view: one field per line (default); json: one JSON record per line; pretty: indented JSON")
    ap.add_argument("--json", action="store_true", help="same as --format json")
    ap.add_argument("--tags", action="store_true", help="view: also show the tagged words")
    ap.add_argument("--scale", type=float, default=1.0, help="also show amounts scaled by this factor")
    ap.add_argument("--compare", action="store_true", help="run rules, CRF, and RoBERTa side by side")
    ap.add_argument("--url", help="a recipe web page: extract every ingredient line on it")
    ap.add_argument("--html", help="a saved recipe page (offline version of --url)")
    a = ap.parse_args()
    if a.json:
        a.format = "json"
    # always write UTF-8: on Windows, output sent to a pipe or a file is otherwise cp1252, which cannot
    # hold an emoji (the program crashed) and is not what JSON readers expect
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    if a.url or a.html:
        title, page_lines = recipe_lines(a.url, a.html)
        # with JSON output the title goes to stderr, so stdout stays valid JSON
        print(f"Recipe: {title}  ({len(page_lines)} ingredient lines)\n",
              file=sys.stdout if a.format == "view" else sys.stderr)
        a.lines = page_lines
    if a.compare:
        compare([l for l in read_lines(a) if l.strip()], a.model_path)
        return

    if a.model is None:
        a.model = "roberta" if a.model_path or roberta_dir().exists() else "crf"
        if a.model == "crf":
            print("(RoBERTa model not downloaded, so the CRF is used; see README, Saved RoBERTa model)\n",
                  file=sys.stderr)
    t0 = time.time()
    try:
        tagger = load_tagger(a.model, a.model_path)
    except OSError as e:
        sys.exit(f"Cannot load the {a.model} model ({e}).\n"
                 "Download it as described in the README (Saved RoBERTa model), or use --model crf.")
    load_s = time.time() - t0

    if a.recipes:
        recipes = [json.loads(l) for l in open(a.recipes, encoding="utf-8") if l.strip()]
        lines = [(r["id"], x) for r in recipes for x in r["ingredients"]]
        t = time.time()
        recs = run(tagger, [x for _, x in lines])
        secs = time.time() - t
        out = Path(a.out or ROOT / "results" / "12types" / f"{Path(a.recipes).stem}_{a.model}.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        stats = Counter()
        with open(out, "w", encoding="utf-8") as f:
            for (rid, _), (rec, _, _) in zip(lines, recs):
                f.write(json.dumps({"recipe": rid, **rec}, ensure_ascii=False) + "\n")
                stats["ingredient found"] += rec["ingredient"] is not None
                stats["scalable amount"] += rec["scalable"]
                stats["unit found"] += rec["unit"] is not None
                stats["needs review"] += rec["needs_review"]
                stats["not an ingredient"] += not rec["is_ingredient"]
        n = len(recs)
        print(f"{len(recipes)} recipes, {n} lines -> {out}  ({1000 * secs / n:.1f} ms/line, model load {load_s:.1f}s)")
        for k, v in stats.items():
            print(f"  {k:17s} {v:5d}  ({100 * v / n:.1f}%)")
        return

    lines = [l for l in read_lines(a) if l.strip()]
    for rec, words, tags in run(tagger, lines):
        if a.format == "view":
            show(rec, words, tags, a.scale, a.tags)
            continue
        if a.scale != 1:
            rec["scaled"] = scale(rec, a.scale)
        print(json.dumps(rec, ensure_ascii=False, indent=2 if a.format == "pretty" else None))


if __name__ == "__main__":
    main()
