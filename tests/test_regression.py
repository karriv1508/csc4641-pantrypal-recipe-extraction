"""Regression tests: fixed ingredient lines whose output must not change by accident.

The lines are the three tests from the peer review of our prototype, two more lines with text the tagger
does not label, the README examples, and three lines that are not ingredients. Each line is run through the CRF (always) and RoBERTa (when its
model is downloaded). The tags and every field of the record must equal tests/regression_cases.json.
Confidence may differ by up to 0.02 between machines; everything else must match exactly. A second test
checks what the reviewers praised: the same line gives the same output every time, alone or in a batch.

When a change is meant to alter an output, regenerate the file and review the diff before committing:

    python tests/test_regression.py --update
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from conftest import needs_roberta  # noqa: E402
from pantrypal.decode import scale  # noqa: E402
from pantrypal.taggers import load_tagger  # noqa: E402
from predict import marked, run  # noqa: E402

CASES_FILE = ROOT / "tests" / "regression_cases.json"
LINES = [
    ("2 (15 oz) cans chickpeas, drained and rinsed", "peer review test 1 (README example)"),
    ("3/4 cup plain Greek yogurt, stirred until smooth", "peer review test 2"),
    ("1 to 2 tablespoons white miso (or tahini), depending on saltiness", "peer review test 3"),
    ("2 cups flour, plus more if the dough is sticky", "unlabeled condition"),
    ("1 cup broth (use water if you don't have any)", "unlabeled substitute"),
    ("salt and freshly ground black pepper, to taste", "README example"),
    ("1½ cups unsweetened almond milk (or any non-dairy milk)", "README example, a known mistake"),
    ("Preheat the oven to 350 degrees.", "not an ingredient: instruction (peer review)"),
    ("For the Streusel:", "not an ingredient: section heading"),
    ("Salt and pepper:", "ends with a colon but names foods: an ingredient (code review)"),
    ("Click here to subscribe to our newsletter", "not an ingredient: page text"),
]
MODELS = ["crf", "roberta"]
CONF_TOLERANCE = 0.02


@lru_cache(maxsize=None)
def tagger(name):
    return load_tagger(name)


def reason_kind(reason):
    """'low confidence (0.458)' -> 'low confidence'; 'conditional: ...' -> 'conditional'."""
    return reason.split(" (")[0].split(":")[0]


def snapshot(rec, words, tags):
    q = rec["quantity"]
    return {"tags": marked(words, tags), "ingredient": rec["ingredient"],
            "quantity": None if not q else {k: q[k] for k in ("text", "value", "min", "max", "scalable")},
            "unit": rec["unit"], "package": rec["package"], "preparation": rec["preparation"],
            "qualities": rec["qualities"], "purpose": rec["purpose"], "brand": rec["brand"],
            "alternatives": rec["alternatives"], "also": rec["also"], "notes": rec["notes"],
            "conditions": rec["conditions"], "optional": rec["optional"], "scaled_x2": scale(rec, 2),
            "coverage": rec["coverage"], "needs_review": rec["needs_review"],
            "review": [reason_kind(r) for r in rec["review_reasons"]], "confidence": rec["confidence"],
            "is_ingredient": rec["is_ingredient"], "reject_reason": rec["reject_reason"]}


def load_cases():
    if not CASES_FILE.exists():  # only before the first --update; test_cases_file_covers_every_line fails then
        return []
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))


def params():
    out = []
    for case in load_cases():
        for model in MODELS:
            marks = [needs_roberta] if model == "roberta" else []
            out.append(pytest.param(model, case, marks=marks, id=f"{model}: {case['line'][:40]}"))
    return out


@pytest.mark.parametrize("model,case", params())
def test_output_matches_saved_case(model, case):
    rec, words, tags = run(tagger(model), [case["line"]])[0]
    got, want = snapshot(rec, words, tags), dict(case[model])
    got_conf, want_conf = got.pop("confidence"), want.pop("confidence")
    assert got == want
    if want_conf is None:
        assert got_conf is None
    else:
        assert abs(got_conf - want_conf) <= CONF_TOLERANCE


@pytest.mark.parametrize("model", ["crf", pytest.param("roberta", marks=needs_roberta)])
def test_same_line_same_output_alone_or_in_a_batch(model):
    lines = [c["line"] for c in load_cases()]
    t = tagger(model)
    batch = run(t, lines)
    reversed_batch = run(t, lines[::-1])[::-1]
    alone = [run(t, [line])[0] for line in lines]
    for a, b, c in zip(batch, reversed_batch, alone):
        assert a[2] == b[2] == c[2]  # tags
        assert a[0] == b[0] == c[0]  # the whole record, confidence included


def test_cases_file_covers_every_line():
    assert [c["line"] for c in load_cases()] == [line for line, _ in LINES]


def update():
    """Rewrite tests/regression_cases.json from the current code (RoBERTa must be downloaded)."""
    old = {c["line"]: c for c in load_cases()}
    cases = []
    for line, source in LINES:
        case = {"line": line, "source": source}
        for model in MODELS:
            rec, words, tags = run(tagger(model), [line])[0]
            case[model] = snapshot(rec, words, tags)
            if line in old and old[line].get(model) != case[model]:
                print(f"changed ({model}): {line}")
        cases.append(case)
    CASES_FILE.write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {CASES_FILE}")


if __name__ == "__main__":
    if "--update" not in sys.argv:
        sys.exit("usage: python tests/test_regression.py --update")
    import warnings
    warnings.filterwarnings("ignore")
    update()
