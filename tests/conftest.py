"""Shared setup: run the tests from any folder, and skip RoBERTa tests when its model is not downloaded."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def roberta_available():
    from pantrypal.taggers import roberta_dir
    return (roberta_dir() / "config.cfg").exists()


needs_roberta = pytest.mark.skipif(not roberta_available(),
                                   reason="RoBERTa model not downloaded (see README, Saved RoBERTa model)")
