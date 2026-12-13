"""Checkout paths used by workspace and installed-distribution checks."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
HARNESS_SUPPORT = (
    "__init__.py",
    "_support/__init__.py",
    "_support/extension_contracts.py",
    "_support/harness.py",
    "_support/model_catalog.py",
    "_support/spec.py",
)
