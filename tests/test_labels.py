"""Tests the 12-type label set and the BIO helpers."""
from pantrypal.labels import LABELS, TYPES, merge_tag, repair, spans


def test_label_set_has_25_labels():
    assert len(TYPES) == 12
    assert len(LABELS) == 25 and LABELS[0] == "O"


def test_rare_types_merge_into_food():
    assert merge_tag("B-POSSIBLE_SUBSTITUTE") == "B-FOOD"
    assert merge_tag("I-EXCLUDED") == "I-FOOD"
    assert merge_tag("B-UNIT") == "B-UNIT"
    assert merge_tag("O") == "O"


def test_repair_turns_orphan_inside_tags_into_begin_tags():
    assert repair(["I-FOOD", "I-FOOD", "B-UNIT", "I-FOOD"]) == ["B-FOOD", "I-FOOD", "B-UNIT", "B-FOOD"]


def test_spans_are_type_start_end_exclusive():
    tags = ["B-QUANTITY", "I-QUANTITY", "B-UNIT", "O", "B-FOOD", "B-FOOD"]
    assert spans(tags) == [("QUANTITY", 0, 2), ("UNIT", 2, 3), ("FOOD", 4, 5), ("FOOD", 5, 6)]
    assert spans(["O", "O"]) == []
