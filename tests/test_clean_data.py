"""Tests the line cleaning and the tokenizer that the training data and new input share."""
from clean_data import clean_line, norm_token, tokenize


def test_unicode_fractions_become_ascii():
    assert clean_line("1½ cups milk") == "1 1/2 cups milk"
    assert clean_line("¾ cup sugar") == "3/4 cup sugar"
    assert clean_line("1⁄2 tsp salt") == "1/2 tsp salt"  # fraction slash


def test_html_bullets_and_symbols_are_removed():
    assert clean_line("&bull; 2 cups <b>flour</b>") == "2 cups flour"
    assert clean_line("- 2 cups <b>flour</b>") == "2 cups flour"
    assert clean_line("1 can Rotel®") == "1 can Rotel"
    assert clean_line("  2   eggs ,") == "2 eggs"


def test_curly_quotes_become_straight():
    assert clean_line("Trader Joe’s gnocchi") == "Trader Joe's gnocchi"
    assert norm_token("Joe’s") == "Joe's"


def test_norm_token_splits_mixed_fractions():
    assert norm_token("1½") == "1 1/2"
    assert norm_token("½") == "1/2"
    assert norm_token("cups") == "cups"


def test_tokenize_keeps_numbers_fractions_and_offsets():
    text = "1 1/2 cups (12-oz) brown-sugar, packed"
    toks = tokenize(text)
    words = [t for t, _, _ in toks]
    assert words == ["1", "1/2", "cups", "(", "12", "-", "oz", ")", "brown-sugar", ",", "packed"]
    assert all(text[a:b] == t for t, a, b in toks)
