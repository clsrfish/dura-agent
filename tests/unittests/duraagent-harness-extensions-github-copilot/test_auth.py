"""GitHub Copilot authentication token resolution and error handling."""

import json
import logging
from pathlib import Path

import pytest

from duraagent.harness.extensions.github_copilot import auth
from tests._support.copilot import authenticated as authenticated
from tests._support.copilot import litellm as litellm
from tests._support.spec import spec


@spec(
    given="login command",
    when="authenticating",
    then="cached JSON prints without token",
)
def test_login_is_separate_and_does_not_print_the_credential(
    litellm, monkeypatch, capsys, caplog, tmp_path
):
    from litellm.llms.github_copilot.authenticator import Authenticator

    def login(self):
        Path(self.access_token_file).write_text("offline-login-token")
        return "offline-login-token"

    monkeypatch.setattr(Authenticator, "get_access_token", login)
    assert auth.main(["login"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"authentication": "cached", "model_access_verified": False}
    assert "offline-login-token" not in output.out
    assert output.err == "" and caplog.records == []


@spec(
    given="a failing login",
    when="running auth CLI",
    then="error is logged with exit 1",
)
@pytest.mark.parametrize(
    "failure",
    [
        ValueError("Invalid authentication response"),
        LookupError("Missing authentication data"),
        OSError("Credentials unavailable"),
        TimeoutError(),
    ],
)
def test_login_failures_are_logged_without_success_output(failure, monkeypatch, capsys, caplog):

    def login():
        raise failure

    monkeypatch.setattr(auth, "login", login)
    assert auth.main(["login"]) == 1
    assert caplog.record_tuples == [
        (auth.__name__, logging.ERROR, f"error: {str(failure) or type(failure).__name__}")
    ]
    assert capsys.readouterr() == ("", "")
