"""Host parsing and process-composition checks; files stay outside the domain."""

import logging
from unittest.mock import Mock

import pytest

from duraagent.services import bootstrap

TOKEN = "test-only-service-token-not-a-credential"


def test_explicit_toml_and_allowlisted_registration(tmp_path):
    path = tmp_path / "duraagent.toml"
    path.write_text(
        """
[session]
system_prompt = "global"
max_operations_per_run = 8
tools = ["inquire"]

[session.model]
reasoning_effort = "high"

[approval]
require_approval = ["add"]
""",
        encoding="utf-8",
    )
    config = bootstrap.load_toml_config(path)
    profile = config.select_profile()
    assert profile.session.model.name == "default"
    assert profile.session.model.reasoning_effort == "high"
    assert profile.session.tools == ("inquire",)
    assert profile.session.max_operations_per_run == 8
    selected, declarations = bootstrap._extensions(
        ["duraagent.harness.extensions.builtin:register"],
        profile.extension_config,
    )
    by_id = {ext.id: ext for ext in selected.resolve_all(declarations)}
    assert by_id["builtin"].config == {
        "require_approval": ["add"],
        "default_action": "allow",
        "rules": [],
    }
    with pytest.raises(bootstrap.ConfigError):
        bootstrap.load_toml_config(tmp_path / "missing.toml")


@pytest.mark.parametrize(
    "raw",
    [
        "[unknown]\nx = 1\n",
        "[session]\nunknown = 1\n",
        "[session]\nmax_operations_per_run = true\n",
        "[session.model]\ncontext_window_tokens = true\n",
        '[service]\nauth_token = "test-secret-not-a-credential"\n',
        '[extensions."unknown.module:factory"]\nx = 1\n',
        "not valid toml = [\n",
    ],
)
def test_invalid_file_fails_before_server_or_storage(tmp_path, monkeypatch, capsys, caplog, raw):
    path = tmp_path / "duraagent.toml"
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)

    def forbidden(*args, **kwargs):
        pytest.fail("An invalid configuration must not start the host")

    monkeypatch.setattr(bootstrap.web, "run_app", forbidden)
    assert (
        bootstrap.main(
            [
                "--config",
                str(path),
                "--data-dir",
                str(tmp_path / "store"),
                "--extension",
                "duraagent.harness.extensions.builtin:register",
                "serve",
            ]
        )
        == 1
    )
    assert not (tmp_path / "store").exists()
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.name == bootstrap.__name__ and record.levelno == logging.ERROR
    assert record.getMessage().startswith("error: ")
    assert "test-secret-not-a-credential" not in record.getMessage()
    assert capsys.readouterr() == ("", "")


def test_short_service_token_is_logged_before_starting_server(monkeypatch, capsys, caplog):
    monkeypatch.setenv("DURA_AGENT_TOKEN", "too-short")
    run_app = Mock()
    monkeypatch.setattr(bootstrap.web, "run_app", run_app)
    assert bootstrap.main(["serve"]) == 1
    assert caplog.record_tuples == [
        (
            bootstrap.__name__,
            logging.ERROR,
            "error: Set DURA_AGENT_TOKEN to a random secret of at least 32 characters",
        )
    ]
    assert capsys.readouterr() == ("", "")
    run_app.assert_not_called()


def test_missing_service_token_starts_local_unauthenticated_server(monkeypatch, tmp_path):
    monkeypatch.delenv("DURA_AGENT_TOKEN", raising=False)
    captured = {}

    def run_app(coro, **kwargs):
        captured["kwargs"] = kwargs
        coro.close()

    monkeypatch.setattr(bootstrap.web, "run_app", run_app)
    assert bootstrap.main(["--data-dir", str(tmp_path), "serve"]) == 0
    assert captured["kwargs"]["host"] == "127.0.0.1"


async def test_runtime_lifetime_starts_and_closes_runtime():
    events: list[str] = []

    class FakeRuntime:
        def __init__(self, *, close_error: Exception | None = None):
            self.close_error = close_error
            self.store = Mock()

        async def start(self) -> None:
            events.append("start")

        async def close(self) -> None:
            events.append("close")
            if self.close_error is not None:
                raise self.close_error

    runtime = FakeRuntime(close_error=RuntimeError("boom"))
    app = bootstrap.create_app(
        runtime,  # type: ignore[arg-type]
        token=TOKEN,
    )
    app.freeze()
    await app.startup()
    with pytest.raises(RuntimeError, match="boom"):
        await app.cleanup()
    assert events == ["start", "close"]


@pytest.mark.parametrize(
    "origin",
    [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "https://app.example.com",
        "https://app.example.com:443",
        "http://app.example.com:80",
        "HTTP://LocalHost:5173",
        "http://[::1]:5173",
    ],
)
def test_create_app_accepts_valid_allowed_origins(origin):
    app = bootstrap.create_app(
        Mock(),
        token=TOKEN,
        allowed_origins=(origin,),
    )
    assert app is not None


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "http://*",
        "http://*.example.com",
        "http://127.0.0.1:5173/",
        "http://127.0.0.1:5173/api",
        "http://127.0.0.1:5173?a=1",
        "http://127.0.0.1:5173?",
        "http://127.0.0.1:5173#frag",
        "http://user:pass@127.0.0.1:5173",
        "http://user@127.0.0.1:5173",
        "http://@127.0.0.1:5173",
        "",
        "   ",
        " http://127.0.0.1:5173",
        "http://127.0.0.1:5173 ",
        "ftp://example.com",
        "ws://localhost:5173",
        "null",
        "http://:5173",
        "http://example.com:99999",
        "http://example.com:0",
        "http://127.0.0.1:5173\\foo",
    ],
)
def test_create_app_rejects_invalid_allowed_origins(origin):
    with pytest.raises(ValueError):
        bootstrap.create_app(
            Mock(),
            token=TOKEN,
            allowed_origins=(origin,),
        )


def test_create_app_rejects_bare_string_allowed_origins():
    with pytest.raises(ValueError):
        bootstrap.create_app(
            Mock(),
            token=TOKEN,
            allowed_origins="http://127.0.0.1:5173",
        )


async def test_cli_parses_repeatable_allow_origin(tmp_path, monkeypatch):
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)
    captured: dict[str, object] = {}

    async def fake_create_service_runtime(location, **kwargs):
        captured["location"] = location
        return Mock()

    def fake_create_app(runtime, *, token, allowed_origins=(), web_dir=None, **_kwargs):
        captured["token"] = token
        captured["allowed_origins"] = allowed_origins
        captured["web_dir"] = web_dir
        return Mock()

    def fake_run_app(app_coro, **kwargs):
        captured["app_coro"] = app_coro

    monkeypatch.setattr(bootstrap, "create_service_runtime", fake_create_service_runtime)
    monkeypatch.setattr(bootstrap, "create_app", fake_create_app)
    monkeypatch.setattr(bootstrap.web, "run_app", fake_run_app)

    assert (
        bootstrap.main(
            [
                "--data-dir",
                str(tmp_path / "store"),
                "--allow-origin",
                "http://127.0.0.1:5173",
                "--allow-origin",
                "https://app.example.com:443",
                "serve",
            ]
        )
        == 0
    )
    app_coro = captured["app_coro"]
    assert app_coro is not None
    await app_coro  # type: ignore[misc]
    assert captured["location"] == tmp_path / "store"
    assert captured["token"] == TOKEN
    assert captured["allowed_origins"] == ("http://127.0.0.1:5173", "https://app.example.com")


def test_cli_rejects_invalid_allow_origin_before_starting_server(
    tmp_path, monkeypatch, capsys, caplog
):
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)
    run_app = Mock()
    monkeypatch.setattr(bootstrap.web, "run_app", run_app)

    assert (
        bootstrap.main(
            [
                "--data-dir",
                str(tmp_path / "store"),
                "--allow-origin",
                "*",
                "serve",
            ]
        )
        == 1
    )
    assert not (tmp_path / "store").exists()
    run_app.assert_not_called()
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR
    assert caplog.records[0].getMessage().startswith("error: ")
    assert capsys.readouterr() == ("", "")


def test_extensions_loader_expands_single_entry_point_bundles():
    _, builtin_specs = bootstrap._extensions(["duraagent.harness.extensions.builtin:register"])
    builtin_ids = {spec.id for spec in builtin_specs}
    assert {"builtin", "builtin.skills", "builtin.memory", "builtin.triggers"} <= builtin_ids

    _, default_provider_specs = bootstrap._extensions(
        ["duraagent.harness.extensions.providers:register"]
    )
    assert {spec.id for spec in default_provider_specs} == {
        "providers.openai",
        "providers.anthropic",
    }

    _, provider_specs = bootstrap._extensions(
        ["duraagent.harness.extensions.providers:register"],
        {
            "providers.openai-compatible": {
                "provider_id": "local-vllm",
                "base_url": "http://127.0.0.1:8000/v1",
            }
        },
    )
    provider_ids = {spec.id for spec in provider_specs}
    assert provider_ids == {
        "providers.openai",
        "providers.openai-compatible",
        "providers.anthropic",
    }
