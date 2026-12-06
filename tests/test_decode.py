"""Tests the rules that turn tagged words into a PantryPal record."""
import pytest

from pantrypal.decode import decode, fmt_number, normalize_unit, parse_number, parse_quantity, scale


@pytest.mark.parametrize("text,value", [("1 1/2", 1.5), ("3/4", 0.75), ("two", 2.0), ("2 14", None)])
def test_parse_number(text, value):
    assert parse_number(text) == value


def test_parse_quantity_ranges_and_to_taste():
    q = parse_quantity("2 - 3")
    assert (q["min"], q["max"], q["value"], q["scalable"]) == (2, 3, 2.5, True)
    assert parse_quantity("about 1")["value"] == 1
    assert parse_quantity("to taste")["scalable"] is False


@pytest.mark.parametrize("text,unit", [("lbs.", "pound"), ("Tbsp", "tablespoon"), ("T", "tablespoon"),
                                       ("t", "teaspoon"), ("cups", "cup"), ("oz", "ounce")])
def test_normalize_unit(text, unit):
    assert normalize_unit(text) == unit


def test_fmt_number_uses_kitchen_fractions():
    assert fmt_number(1.5) == "1 1/2"
    assert fmt_number(0.333) == "1/3"
    assert fmt_number(4.0) == "4"


def test_package_size_is_separate_from_the_count():
    words = ["2", "(", "15", "oz", ")", "cans", "chickpeas", ",", "drained"]
    tags = ["B-QUANTITY", "O", "B-QUANTITY", "B-UNIT", "O", "B-UNIT", "B-FOOD", "O", "B-PROCESS"]
    rec = decode(words, tags)
    assert rec["ingredient"] == "chickpeas"
    assert rec["quantity"]["value"] == 2 and rec["unit"] == "can"
    assert rec["package"] == {"quantity": 15, "unit": "ounce"}
    assert rec["preparation"] == ["drained"]
    assert scale(rec, 2) == "4 cans"


def test_color_joins_the_name_and_second_food_is_kept():
    words = ["salt", "and", "black", "pepper", ",", "to", "taste"]
    tags = ["B-FOOD", "O", "B-COLOR", "B-FOOD", "O", "B-QUANTITY", "I-QUANTITY"]
    rec = decode(words, tags)
    assert rec["ingredient"] == "salt"
    assert rec["also"] == ["pepper"]  # only the main ingredient takes its COLOR word
    assert rec["scalable"] is False and scale(rec, 2) is None


def test_alternative_after_or():
    words = ["1", "cup", "butter", "or", "margarine"]
    tags = ["B-QUANTITY", "B-UNIT", "B-FOOD", "O", "B-FOOD"]
    rec = decode(words, tags)
    assert rec["ingredient"] == "butter" and rec["alternatives"] == ["margarine"]


def test_low_confidence_or_no_food_needs_review():
    assert decode(["2", "cups"], ["B-QUANTITY", "B-UNIT"])["needs_review"] is True
    rec = decode(["2", "eggs"], ["B-QUANTITY", "B-FOOD"], probs=[0.99, 0.4])
    assert rec["confidence"] == 0.4 and rec["needs_review"] is True


# Peer-review finding: text the tagger leaves unlabeled must not disappear from the record.
MISO = ("1 to 2 tablespoons white miso ( or tahini ) , depending on saltiness".split(),
        ["B-QUANTITY", "I-QUANTITY", "I-QUANTITY", "B-UNIT", "B-COLOR", "B-FOOD", "O", "O", "B-FOOD", "O", "O",
         "O", "O", "O"])


def test_unlabeled_words_are_kept_as_notes_and_flag_a_condition():
    rec = decode(*MISO, probs=[0.99] * 14)
    assert rec["ingredient"] == "white miso" and rec["alternatives"] == ["tahini"]
    assert rec["notes"] == ["depending on saltiness"]
    assert rec["conditions"] == ["depending on saltiness"]
    assert rec["coverage"] == 0.75  # "depending" and "saltiness" are the unlabeled content words
    assert rec["needs_review"] is True and rec["review_reasons"] == ["conditional: depending on saltiness"]


def test_unlabeled_parenthetical_is_kept_whole():
    words = "1 cup broth ( use water if you don't have any )".split()
    tags = ["B-QUANTITY", "B-UNIT", "B-FOOD"] + ["O"] * 9
    rec = decode(words, tags, probs=[0.99] * 12)
    assert rec["notes"] == ["use water if you don't have any"]
    assert rec["coverage"] < 0.5
    assert rec["review_reasons"][0].startswith("many unlabeled words")


def test_filler_words_alone_are_not_notes():
    words = ["1", "cup", "of", "butter", "or", "margarine"]
    tags = ["B-QUANTITY", "B-UNIT", "O", "B-FOOD", "O", "B-FOOD"]
    rec = decode(words, tags, probs=[0.99] * 6)
    assert rec["notes"] == [] and rec["coverage"] == 1.0 and rec["needs_review"] is False


def test_optional_is_kept_but_not_flagged():
    words = ["1", "teaspoon", "cardamom", "(", "optional", ")"]
    tags = ["B-QUANTITY", "B-UNIT", "B-FOOD", "O", "O", "O"]
    rec = decode(words, tags, probs=[0.99] * 6)
    assert rec["notes"] == ["optional"] and rec["optional"] is True
    assert rec["needs_review"] is False and rec["review_reasons"] == []


def test_line_without_food_or_amount_is_not_an_ingredient():
    # RoBERTa tags this whole instruction as PROCESS; it used to come out as a stray "prep" entry
    words = ["Preheat", "the", "oven", "to", "350", "degrees", "."]
    rec = decode(words, ["B-PROCESS"] + ["I-PROCESS"] * 5 + ["O"])
    assert rec["is_ingredient"] is False and rec["reject_reason"] == "no food or amount found"
    assert rec["preparation"] == [] and rec["ingredient"] is None and rec["notes"] == []
    assert rec["needs_review"] is True and rec["review_reasons"] == ["no food or amount found"]
    assert decode(["The", "weather", "is", "nice"], ["O"] * 4)["is_ingredient"] is False


def test_real_line_the_tagger_missed_stays_flagged():
    # RoBERTa finds nothing in "kosher salt"; the line is rejected but must not disappear without a flag
    rec = decode(["kosher", "salt"], ["O", "O"])
    assert (rec["is_ingredient"], rec["needs_review"]) == (False, True)


def test_section_heading_is_not_an_ingredient():
    # RoBERTa tags "For" as a quantity here, so the rule looks for a digit, not for a QUANTITY tag
    rec = decode(["For", "the", "Streusel", ":"], ["B-QUANTITY", "O", "O", "O"])
    assert (rec["is_ingredient"], rec["reject_reason"]) == (False, "section heading")
    assert rec["quantity"] is None
    assert rec["needs_review"] is False and rec["review_reasons"] == []  # a heading is not flagged


def test_colon_line_with_a_food_is_not_a_heading():
    rec = decode(["Salt", "and", "pepper", ":"], ["B-FOOD", "O", "B-FOOD", "O"])
    assert rec["is_ingredient"] is True and rec["ingredient"] == "Salt" and rec["also"] == ["pepper"]


@pytest.mark.parametrize("words,tags", [
    (["2", "cups"], ["B-QUANTITY", "B-UNIT"]),                       # an amount alone: kept, flagged
    (["salt"], ["B-FOOD"]),                                           # a food alone
    (["Salt", ":", "1", "teaspoon"], ["B-FOOD", "O", "B-QUANTITY", "B-UNIT"]),  # a colon, but a number
])
def test_lines_with_a_food_or_an_amount_are_kept(words, tags):
    rec = decode(words, tags)
    assert rec["is_ingredient"] is True and rec["reject_reason"] is None

