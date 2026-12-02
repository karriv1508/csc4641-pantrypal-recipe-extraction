"""Tests that the saved models still give the saved predictions, and that the saved metrics follow
from the saved predictions. A change to the tokenizer, the taggers, or the scorer fails these tests."""
import json
from pathlib import Path

import pytest

from evaluate_12types import entity_scores
from pantrypal.labels import spans
from pantrypal.taggers import load_tagger

RESULTS = Path(__file__).resolve().parent.parent / "results" / "12types"
METRICS = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))


def load(model, test_set):
    path = RESULTS / f"predictions_{model}_{test_set}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.mark.parametrize("model", ["rules", "crf", "roberta"])
@pytest.mark.parametrize("test_set", ["tasteset-test", "unseen", "scraped"])
def test_metrics_follow_from_saved_predictions(model, test_set):
    rows = load(model, test_set)
    assert len(rows) == METRICS["sets"][test_set]["lines"]
    s = entity_scores([r["gold"] for r in rows], [r["pred"] for r in rows])
    saved = METRICS["models"][model][test_set]
    assert s["f1"] == pytest.approx(saved["f1"], abs=1e-4)
    assert s["p"] == pytest.approx(saved["p"], abs=1e-4)
    assert s["r"] == pytest.approx(saved["r"], abs=1e-4)


@pytest.mark.parametrize("model", ["rules", "crf"])
def test_saved_models_reproduce_saved_predictions(model):
    rows = load(model, "scraped")
    out = load_tagger(model).predict([r["words"] for r in rows])
    assert [tags for tags, _ in out] == [r["pred"] for r in rows]


def test_scraped_test_set_is_valid_bio():
    gold = [json.loads(l) for l in (RESULTS.parent.parent / "data" / "eval" / "scraped_gold.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(gold) == 151
    assert len({r["recipe"] for r in gold}) == 12
    for r in gold:
        assert len(r["words"]) == len(r["tags"])
        assert all(not t.startswith("I-") or i > 0 for i, t in enumerate(r["tags"]))
        assert spans(r["tags"])  # every line has at least one entity
