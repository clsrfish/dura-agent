"""Client-owned transport regressions; no Service or Harness implementation imports."""

import logging
from unittest.mock import Mock

import pytest

from duraagent.clients.web import create_app, host


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://user:password@localhost",
        "http://localhost/v1",
        "http://localhost?url=elsewhere",
        "http://localhost#fragment",
        "/relative",
        "http://localhost:invalid",
    ],
)
def test_upstream_is_one_explicit_http_origin(url):
    with pytest.raises(ValueError):
        create_app(url)


def test_web_startup_validation_is_logged_before_starting_server(monkeypatch, capsys, caplog):
    run_app = Mock()
    monkeypatch.setattr(host.web, "run_app", run_app)
    assert host.main(["--service-url", "file:///invalid"]) == 1
    assert caplog.record_tuples == [
        (
            host.__name__,
            logging.ERROR,
            "error: --service-url must be an HTTP(S) origin without credentials or a path",
        )
    ]
    assert capsys.readouterr() == ("", "")
    run_app.assert_not_called()
