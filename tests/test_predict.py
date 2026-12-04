"""Tests the command-line program: tables, JSON, scaling, side-by-side comparison, and recipe pages."""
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


def test_table_output_with_scaling():
    out = cli("--model", "crf", "--scale", "2", "2 (15 oz) cans chickpeas, drained and rinsed")
    assert "item  : chickpeas" in out
    assert "package: 15 ounce" in out
    assert "x2    : 4 cans" in out


def test_json_output_from_stdin():
    out = cli("--model", "crf", "--json", stdin="1 1/2 cups whole milk\nsalt to taste\n")
    recs = [json.loads(l) for l in out.splitlines()]
    assert recs[0]["quantity"]["value"] == 1.5 and recs[0]["unit"] == "cup"
    assert recs[1]["scalable"] is False
    assert all(e["start"] < e["end"] for e in recs[0]["entities"])


def test_compare_shows_every_available_model():
    out = cli("--compare", "8 oz Trader Joe's frozen gnocchi")
    assert "rules" in out and "crf" in out
    assert "item: gnocchi" in out  # the CRF finds the food after the brand


def test_saved_recipe_page():
    out = cli("--model", "crf", "--html", "samples/scraped_raw_scraped-pinchofyum-0000.html")
    assert out.startswith("Recipe: Apple Streusel Meal Prep Muffins  (13 ingredient lines)")
    assert out.count("item  :") == 13


def test_recipe_file_batch(tmp_path):
    src = tmp_path / "recipes.jsonl"
    src.write_text(json.dumps({"id": "r1", "ingredients": ["2 eggs", "1 cup flour"]}) + "\n", encoding="utf-8")
    dst = tmp_path / "out.jsonl"
    cli("--model", "crf", "--recipes", str(src), "--out", str(dst))
    recs = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines()]
    assert [r["ingredient"] for r in recs] == ["eggs", "flour"] and recs[0]["recipe"] == "r1"
