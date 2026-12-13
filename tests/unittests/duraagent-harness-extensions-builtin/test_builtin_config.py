"""Builtin extension configuration validation."""

import pytest

from duraagent.harness.extensions.builtin import builtin
from tests._support.spec import spec


@spec(
    given="recursive or invalid approval names",
    when="building builtin",
    then="raise ValueError",
)
@pytest.mark.contract
@pytest.mark.parametrize("names", [("inquire",), ("delete", "inquire"), ("",), (" ",), "delete"])
def test_builtin_rejects_recursive_or_invalid_approval_configuration(names):
    with pytest.raises(ValueError):
        builtin(require_approval=names)
