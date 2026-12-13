"""Shared runtime example configuration and contract checks."""

import logging
from unittest.mock import AsyncMock

import pytest

from tests._support.shared_runtime_example import shared_runtime
from tests._support.spec import spec


@spec(
    given="a failure in shared_runtime.run",
    when="main runs",
    then="it logs and returns its code",
)
@pytest.mark.parametrize(
    ("failure", "level", "message", "code"),
    [
        (KeyboardInterrupt(), logging.WARNING, "Interrupted", 130),
        (ValueError("Invalid runtime"), logging.ERROR, "error: Invalid runtime", 1),
        (TimeoutError(), logging.ERROR, "error: TimeoutError", 1),
    ],
)
def test_example_failures_are_logged_with_original_exit_codes(
    failure, level, message, code, tmp_path, monkeypatch, capsys, caplog
):
    run = AsyncMock(side_effect=failure)
    monkeypatch.setattr(shared_runtime, "run", run)
    assert shared_runtime.main(["--runtime", f"left={tmp_path}"]) == code
    assert caplog.record_tuples == [(shared_runtime.__name__, level, message)]
    assert capsys.readouterr() == ("", "")
    run.assert_awaited_once_with({"left": tmp_path})


@spec(
    given="invalid or duplicate --runtime args",
    when="main runs",
    then="it exits 2 before startup",
)
@pytest.mark.parametrize(
    "arguments",
    [
        ["--runtime", "missing-separator"],
        ["--runtime", "=store"],
        ["--runtime", "left="],
        ["--runtime", "left=one", "--runtime", "left=two"],
    ],
)
def test_host_validates_locations_before_starting_runtimes(arguments, monkeypatch):
    start = AsyncMock()
    monkeypatch.setattr(shared_runtime, "run", start)
    with pytest.raises(SystemExit) as error:
        shared_runtime.main(arguments)
    assert error.value.code == 2
    start.assert_not_called()
