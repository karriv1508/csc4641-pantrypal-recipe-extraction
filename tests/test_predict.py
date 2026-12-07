"""Tests the command-line program: the field view, JSON, scaling, side-by-side comparison, and recipe pages."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def cli(*args, stdin=None):
    r = subprocess.run([sys.executable, "-W", "ignore", "predict.py", *args], cwd=ROOT, input=stdin,
                       capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_field_view_with_scaling():
    out = cli("--model", "crf", "--scale", "2", "2 (15 oz) cans chickpeas, drained and rinsed")
    lines = out.splitlines()
    assert lines[1:7] == ["  ingredient    chickpeas", "  quantity      2", "  unit          can",
                          "  package       15 ounce", "  preparation   drained, rinsed", "  scaled x2     4 cans"]
    assert lines[7].startswith("  confidence    0.9")
    assert "tags" not in out
    assert "  tags          [2]QTY ( [15]QTY [oz]UNIT )" in cli("--model", "crf", "--tags", "2 (15 oz) cans chickpeas")


def test_view_names_match_the_json_fields():
    line = "1 to 2 tablespoons white miso (or tahini), depending on saltiness"
    rec = json.loads(cli("--model", "crf", "--format", "json", line))
    names = [l.split("  ")[1].strip() for l in cli("--model", "crf", line).splitlines()[1:] if l.strip()]
    assert names == ["ingredient", "quantity", "unit", "alternatives", "notes", "confidence", "needs review"]
    assert all(n.replace(" ", "_") in rec for n in names)


def test_pretty_json_is_the_same_record():
    line = "1 1/2 cups whole milk"
    pretty = cli("--model", "crf", "--format", "pretty", line)
    assert pretty.startswith("{\n  \"raw\": ") and json.loads(pretty) == json.loads(cli("--model", "crf", "--json", line))


def test_json_output_from_stdin():
    out = cli("--model", "crf", "--json", stdin="1 1/2 cups whole milk\nsalt to taste\n")
    recs = [json.loads(l) for l in out.splitlines()]
    assert recs[0]["quantity"]["value"] == 1.5 and recs[0]["unit"] == "cup"
    assert recs[1]["scalable"] is False
    assert all(e["start"] < e["end"] for e in recs[0]["entities"])


def test_compare_shows_every_available_model():
    out = cli("--compare", "8 oz Trader Joe's frozen gnocchi")
    assert "rules" in out and "crf" in out
    assert "ingredient: gnocchi" in out  # the CRF finds the food after the brand


def test_saved_recipe_page():
    out = cli("--model", "crf", "--html", "samples/scraped_raw_scraped-pinchofyum-0000.html")
    assert out.startswith("Recipe: Apple Streusel Meal Prep Muffins  (13 ingredient lines)")
    assert out.count("  ingredient    ") == 13


def test_recipe_file_batch(tmp_path):
    src = tmp_path / "recipes.jsonl"
    src.write_text(json.dumps({"id": "r1", "ingredients": ["2 eggs", "1 cup flour"]}) + "\n", encoding="utf-8")
    dst = tmp_path / "out.jsonl"
    cli("--model", "crf", "--recipes", str(src), "--out", str(dst))
    recs = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines()]
    assert [r["ingredient"] for r in recs] == ["eggs", "flour"] and recs[0]["recipe"] == "r1"


def test_unlabeled_context_reaches_the_output():
    line = "1 to 2 tablespoons white miso (or tahini), depending on saltiness"
    rec = json.loads(cli("--model", "crf", "--json", line))
    assert rec["notes"] == ["depending on saltiness"] and rec["needs_review"] is True
    out = cli("--model", "crf", "--scale", "2", line)
    assert "  notes         depending on saltiness" in out
    assert "(check: depending on saltiness)" in out
    assert "  needs review  conditional: depending on saltiness" in out


def test_non_ingredient_input_is_rejected_with_empty_fields():
    out = cli("--model", "crf", "--json", stdin="Preheat the oven to 350 degrees.\nFor the Streusel:\n2 eggs\n")
    recs = [json.loads(l) for l in out.splitlines()]
    assert [r["is_ingredient"] for r in recs] == [False, False, True]
    assert [r["reject_reason"] for r in recs[:2]] == ["no food or amount found", "section heading"]
    assert recs[0]["preparation"] == [] and recs[0]["entities"] == []
    assert [r["needs_review"] for r in recs[:2]] == [True, False]  # no food or amount: flagged; heading: not
    view = cli("--model", "crf", "Preheat the oven to 350 degrees.")
    assert "  not an ingredient line (no food or amount found); needs review" in view and "ingredient  " not in view


def test_recipe_page_as_json_is_valid_json_lines():
    out = cli("--model", "crf", "--format", "json", "--html", "samples/scraped_raw_scraped-pinchofyum-0000.html")
    assert len([json.loads(l) for l in out.splitlines()]) == 13  # the recipe title goes to stderr


def test_missing_model_gives_a_message_not_a_traceback(tmp_path):
    r = subprocess.run([sys.executable, "-W", "ignore", "predict.py", "--model", "roberta", "--model-path",
                        str(tmp_path / "none"), "2 eggs"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "Traceback" not in r.stderr and "--model crf" in r.stderr


def test_output_is_utf8_even_where_the_default_is_not():
    # on Windows, output sent to a pipe is cp1252 unless the program says otherwise; this forces that
    # setting on any machine and checks the program still writes UTF-8 (it used to crash on the emoji)
    import os
    line = "not necessary, but chocolate chips are 👌🏼 (I don’t mind)"
    r = subprocess.run([sys.executable, "-W", "ignore", "predict.py", "--model", "crf", "--format", "json", line],
                       cwd=ROOT, capture_output=True, timeout=600, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert json.loads(r.stdout.decode("utf-8"))["raw"] == line

