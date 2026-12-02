"""Tests that new input is tokenized the same way as the gold training data."""
from pantrypal.textproc import detok, gold_words, prepare


def test_prepare_returns_clean_text_words_and_offsets():
    clean, words, offsets = prepare("1½ cups whole milk")
    assert clean == "1 1/2 cups whole milk"
    assert words == ["1", "1/2", "cups", "whole", "milk"]
    assert [clean[a:b] for a, b in offsets] == words


def test_gold_words_splits_mixed_fraction_token_and_continues_its_tag():
    rec = {"norm_tokens": ["1 1/2", "cups", "milk"], "tags": ["B-QUANTITY", "B-UNIT", "B-FOOD"]}
    words, tags = gold_words(rec)
    assert words == ["1", "1/2", "cups", "milk"]
    assert tags == ["B-QUANTITY", "I-QUANTITY", "B-UNIT", "B-FOOD"]


def test_detok_restores_readable_spacing():
    assert detok(["2", "(", "15", "oz", ")", "cans", ",", "drained"]) == "2 (15 oz) cans, drained"
    assert detok(["bite", "-", "size"]) == "bite-size"
