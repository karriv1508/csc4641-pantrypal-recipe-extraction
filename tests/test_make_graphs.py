"""Tests that one command makes every graph from the saved results."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRAPHS = ["f1_by_test_set.png", "field_accuracy.png", "per_type_f1.png", "phenomena_field_accuracy.png",
          "learning_curve.png"]


def test_make_graphs_writes_all_graphs(tmp_path):
    subprocess.run([sys.executable, "scripts/make_graphs.py", "--out", str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True)
    for name in GRAPHS:
        assert (tmp_path / name).stat().st_size > 10_000, name
