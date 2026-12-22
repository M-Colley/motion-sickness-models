"""The version is stated in three files."""

import tomllib
from pathlib import Path

import msmodels as ms

ROOT = Path(__file__).parents[1]


def test_version_is_the_same_everywhere():
    with open(ROOT / "pyproject.toml", "rb") as fh:
        assert tomllib.load(fh)["project"]["version"] == ms.__version__
    assert f"\nversion: {ms.__version__}\n" in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
