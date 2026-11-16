"""Reject a recursive run that would ignore the independent project configurations."""

import pytest


def pytest_configure():
    raise pytest.UsageError(
        "tests/ contains independent pytest projects. "
        "Run `python tools/test_projects.py` or `pytest tests/<kind>/<owner>`; "
        "do not collect multiple projects in one pytest process."
    )
