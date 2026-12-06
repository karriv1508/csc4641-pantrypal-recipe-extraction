"""Tests that the saved review-flag and confidence numbers (results/12types/review.json) follow from the
saved predictions and the current decoding rules. Runs no model."""
import json
from pathlib import Path

import pytest

from evaluate_review import MODELS, SETS, load, review_stats

SAVED = json.loads((Path(__file__).resolve().parent.parent / "results" / "12types" / "review.json")
                   .read_text(encoding="utf-8"))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("test_set", SETS)
def test_review_numbers_follow_from_saved_predictions(model, test_set):
    assert review_stats(load(model, test_set)) == SAVED[model][test_set]


def test_review_counts_add_up():
    for model in MODELS:
        for test_set in SETS:
            r = SAVED[model][test_set]
            assert max(r["flagged"], r["rejected"]) <= r["marked"] <= min(r["flagged"] + r["rejected"], r["lines"])
            assert r["errors_caught"] <= min(r["field_errors"], r["marked"])
            if "confidence_bands" in r:
                assert sum(b["lines"] for b in r["confidence_bands"].values()) == r["lines"]
                assert sum(b["field_errors"] for b in r["confidence_bands"].values()) == r["field_errors"]
