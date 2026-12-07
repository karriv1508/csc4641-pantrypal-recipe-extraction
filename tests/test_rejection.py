"""Tests the non-ingredient test set and the saved rejection results (results/12types/rejection.json)."""
import json
from pathlib import Path

import pytest

from evaluate_rejection import evaluate, load_negatives
from pantrypal.data import scraped_gold

ROOT = Path(__file__).resolve().parent.parent
SAVED = json.loads((ROOT / "results" / "12types" / "rejection.json").read_text(encoding="utf-8"))


def test_non_ingredient_set_has_no_ingredient_lines():
    rows = load_negatives()
    assert len(rows) >= 50
    assert {r["category"] for r in rows} == {"heading", "instruction", "recipe-card", "page-text"}
    assert len({r["text"].lower() for r in rows}) == len(rows)  # no duplicates
    # the page's own ingredient lines are left out (the page is not one of the 12 Pinch of Yum test recipes)
    page = json.loads((ROOT / "samples" / "scraped_processed_scraped-pinchofyum-0000.json").read_text(encoding="utf-8"))
    page_ingredients = {x.lower() for x in page["ingredients"]}
    assert len(page_ingredients) == 13 and not page_ingredients & {r["text"].lower() for r in rows}
    assert page["id"] not in {r["recipe"] for r in scraped_gold()}


@pytest.mark.parametrize("model", ["rules", "crf"])
def test_saved_rejection_results_are_reproduced(model):
    # the CRF and rules give the same tags on every machine, so their saved numbers must come back exactly;
    # the ingredient side uses the Pinch of Yum set only, because TASTEset is not in the repository
    res = evaluate(model, load_negatives(), {"scraped": scraped_gold()})
    saved = SAVED[model]
    assert res["false_accepts"] == saved["false_accepts"]
    assert res["silent_accepts"] == saved["silent_accepts"]
    assert res["by_category"] == saved["by_category"]
    assert res["ingredient_sets"]["scraped"] == saved["ingredient_sets"]["scraped"]
