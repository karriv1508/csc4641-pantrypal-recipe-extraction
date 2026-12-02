"""Tests the three taggers: every model returns one valid BIO tag per word."""
import numpy as np
import pytest

from conftest import needs_roberta
from pantrypal.labels import LABELS
from pantrypal.taggers import CRFTagger, RuleTagger, load_tagger, viterbi
from pantrypal.textproc import prepare

LINES = ["2 (15 oz) cans chickpeas, drained and rinsed", "salt to taste", "Juice of 1 lemon"]
BATCH = [prepare(x)[1] for x in LINES]


def check(out):
    assert len(out) == len(BATCH)
    for (tags, _), words in zip(out, BATCH):
        assert len(tags) == len(words)
        assert set(tags) <= set(LABELS)


def test_rules_tag_quantity_unit_and_to_taste():
    out = RuleTagger().predict(BATCH)
    check(out)
    tags = out[1][0]
    assert tags[-2:] == ["B-QUANTITY", "I-QUANTITY"]  # "to taste"
    assert out[0][0][:1] == ["B-QUANTITY"]


def test_crf_tags_package_line_and_gives_confidences():
    out = CRFTagger().predict(BATCH)
    check(out)
    tags, conf = out[0]
    assert tags[:6] == ["B-QUANTITY", "O", "B-QUANTITY", "B-UNIT", "O", "B-UNIT"]
    assert all(0 <= c <= 1 for c in conf)


def test_load_tagger_by_name():
    assert load_tagger("rules").name == "rules"
    assert load_tagger("crf").name == "crf"
    with pytest.raises(KeyError):
        load_tagger("gpt")


def test_viterbi_follows_transition_scores():
    logp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    free = np.zeros((2, 2))
    assert viterbi(logp, free, np.zeros(2)).tolist() == [0, 0]
    no_repeat = np.array([[-50.0, 0.0], [0.0, -50.0]])  # label 0 may not follow label 0
    assert viterbi(logp, no_repeat, np.zeros(2)).tolist() in ([0, 1], [1, 0])


@needs_roberta
def test_roberta_tags_new_lines():
    out = load_tagger("roberta").predict(BATCH)
    check(out)
    assert out[0][0][6] == "B-FOOD"  # chickpeas
