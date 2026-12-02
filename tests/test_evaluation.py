"""Tests the entity-level scorer, the line categories, and the paired bootstrap."""
import pytest

from build_scraped_eval import parse, to_bio
from evaluate_12types import bootstrap_diff, entity_scores, phenomena


def test_exact_match_scoring():
    gold = [["B-QUANTITY", "B-UNIT", "B-FOOD", "I-FOOD"]]
    assert entity_scores(gold, gold)["f1"] == 1.0
    s = entity_scores(gold, [["B-QUANTITY", "B-UNIT", "B-FOOD", "O"]])  # partial food span is wrong
    assert (s["p"], s["r"]) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert s["per_type"]["FOOD"]["f1"] == 0.0


def test_phenomena():
    assert "range" in phenomena("2-3 cloves garlic")
    assert "package size" in phenomena("1 (15 oz) can beans")
    assert "alternative (or)" in phenomena("butter or margarine")
    assert phenomena("1 cup sugar") == ["plain"]


def test_bootstrap_interval_of_identical_models_is_zero():
    gold = [["B-FOOD"], ["B-UNIT"], ["O"]]
    assert bootstrap_diff(gold, gold, gold, n=50) == (0.0, 0.0)


def test_hand_label_format_to_bio():
    text, sp = parse("{2|Q} {cups|U} {rolled oats|F}, {divided|P}")
    assert text == "2 cups rolled oats, divided"
    words, tags = to_bio(text, sp)
    assert words == ["2", "cups", "rolled", "oats", ",", "divided"]
    assert tags == ["B-QUANTITY", "B-UNIT", "B-FOOD", "I-FOOD", "O", "B-PROCESS"]
