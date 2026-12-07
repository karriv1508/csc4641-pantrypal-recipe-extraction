"""Build the non-ingredient test set: every other piece of text on a saved recipe page.

A user can paste anything into PantryPal, so the extractor must say "not an ingredient" for text that
is not one. This script takes the saved Pinch of Yum page in samples/ and keeps every visible text block
(headings, instruction steps, recipe-card details, blog text, comments, menus), split into sentences.
It drops the page's real ingredient lines and the single ingredient words of its "main ingredients"
list, because those are ingredients. Nothing is picked by hand, so rerunning gives the same file.

  python scripts/build_non_ingredient_set.py --out data/eval/non_ingredient_lines.tsv

Output: one line per row, "<category>\t<text>". Categories: heading, instruction, recipe-card, page-text.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from clean_data import clean_line  # noqa: E402

PAGE = ROOT / "samples" / "scraped_raw_scraped-pinchofyum-0000.html"
CARD = re.compile(r"^(Author|Total Time|Prep Time|Cook Time|Yield|Category|Method|Cuisine|Keywords)\b|\d(\.\d)? from \d+ reviews|Stars?\b")


def key(text):
    """Comparison key: lowercase, no space before punctuation ("butter , melted" = "butter, melted")."""
    return re.sub(r"\s+([,.;:)!?])", r"\1", clean_line(text).lower())


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text) if s.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default=str(PAGE))
    ap.add_argument("--out", default=str(ROOT / "data/eval/non_ingredient_lines.tsv"))
    a = ap.parse_args()

    from bs4 import BeautifulSoup
    from recipe_scrapers import scrape_html
    html = Path(a.page).read_text(encoding="utf-8")
    sc = scrape_html(html, org_url="https://pinchofyum.com/", supported_only=False)
    ingredients = {key(x) for x in sc.ingredients()}
    ingredient_words = {w for x in ingredients for w in re.findall(r"[a-z]+", x)}
    steps = sc.instructions_list()

    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    rows, seen = [], set()

    def add(category, text):
        text = clean_line(text)
        k = key(text)
        if len(text) < 2 or k in seen or k in ingredients:
            return
        if re.fullmatch(r"[a-z]+", k) and k in ingredient_words:  # "oats", "apples": ingredient words
            return
        seen.add(k)
        rows.append((category, text))

    for step in steps:  # instruction steps; a one-word step ("Blend") is the step's heading
        for s in sentences(step):
            add("heading" if len(s.split()) == 1 else "instruction", s)
    step_text = {key(s) for st in steps for s in sentences(st)}
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if tag.find(["p", "li"]):  # a container: its children are visited on their own
            continue
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        # an instruction step shown as "Prep: Preheat the oven..." is the same text as the step itself
        bare = re.sub(r"^\w+: (?=[A-Z])", "", text)
        if sentences(bare) and key(sentences(bare)[0]) in step_text:
            text = bare
        for s in sentences(text):
            c = clean_line(s)
            if key(c) in step_text:
                continue
            if tag.name.startswith("h") or c.endswith(":"):
                add("heading", c)
            elif CARD.search(c):
                add("recipe-card", c)
            else:
                add("page-text", c)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for cat, text in rows:
            f.write(f"{cat}\t{text}\n")
    counts = {c: sum(r[0] == c for r in rows) for c in ("heading", "instruction", "recipe-card", "page-text")}
    print(f"{len(rows)} non-ingredient lines -> {a.out}  {counts}")


if __name__ == "__main__":
    main()
