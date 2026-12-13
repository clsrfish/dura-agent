"""Host parsing and process-composition checks; files stay outside the domain."""

import logging
from unittest.mock import Mock

import pytest
from aiohttp import web

from duraagent.services import bootstrap
from duraagent.services.application.triggers import TriggerManager
from duraagent.services.config import ConfigError, load_toml_config
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"


@spec(
    given="a valid TOML file and missing path",
    when="loaded",
    then="settings apply or raise error",
)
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
    config = load_toml_config(path)
    profile = config.select_profile()
    assert profile.session.model.name == "default"
    assert profile.session.model.reasoning_effort == "high"
    assert profile.session.tools == ("inquire",)
    assert profile.session.max_operations_per_run == 8
    selected, declarations, _ = bootstrap.reconcile_service_extensions(
        tmp_path / "store",
        profile_overrides=profile.extension_overrides(),
    )
    by_id = {ext.id: ext for ext in selected.resolve_all(declarations)}
    assert by_id["builtin"].config == {
        "require_approval": ["add"],
        "default_action": "allow",
        "rules": [],
    }
    with pytest.raises(ConfigError):
        load_toml_config(tmp_path / "missing.toml")


@spec(
    given="an invalid TOML file",
    when="serve runs",
    then="it exits 1 before starting or storage",
)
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

    monkeypatch.setattr(web, "run_app", forbidden)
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


@spec(
    given="a short service token",
    when="serve runs",
    then="it logs an error and skips startup",
)
def test_short_service_token_is_logged_before_starting_server(monkeypatch, capsys, caplog):
    monkeypatch.setenv("DURA_AGENT_TOKEN", "too-short")
    run_app = Mock()
    monkeypatch.setattr(web, "run_app", run_app)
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


@spec(
    given="no DURA_AGENT_TOKEN",
    when="serve runs locally",
    then="it binds to 127.0.0.1",
)
def test_missing_service_token_starts_local_unauthenticated_server(monkeypatch, tmp_path):
    monkeypatch.delenv("DURA_AGENT_TOKEN", raising=False)
    captured = {}

    def run_app(coro, **kwargs):
        captured["kwargs"] = kwargs
        coro.close()

    monkeypatch.setattr(web, "run_app", run_app)
    assert bootstrap.main(["--data-dir", str(tmp_path), "serve"]) == 0
    assert captured["kwargs"]["host"] == "127.0.0.1"


@spec(
    given="a web app runtime",
    when="startup and cleanup run",
    then="it starts and closes",
)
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


@spec(
    given="a valid allowed origin",
    when="create_app is called",
    then="the application is created",
)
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


@spec(
    given="an invalid allowed origin",
    when="create_app is called",
    then="ValueError is raised",
)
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


@spec(
    given="a bare string allowed_origins",
    when="create_app is called",
    then="ValueError is raised",
)
def test_create_app_rejects_bare_string_allowed_origins():
    with pytest.raises(ValueError):
        bootstrap.create_app(
            Mock(),
            token=TOKEN,
            allowed_origins="http://127.0.0.1:5173",
        )


@spec(
    given="repeatable --allow-origin flags",
    when="serve runs",
    then="origins are normalized",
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
    monkeypatch.setattr(web, "run_app", fake_run_app)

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


@spec(
    given="an invalid --allow-origin flag",
    when="serve runs",
    then="it exits 1 before startup",
)
def test_cli_rejects_invalid_allow_origin_before_starting_server(
    tmp_path, monkeypatch, capsys, caplog
):
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)
    run_app = Mock()
    monkeypatch.setattr(web, "run_app", run_app)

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


@spec(
    given="extension overrides",
    when="reconciled",
    then="bundles load and disabled stay off",
)
def test_reconcile_service_extensions_auto_discovers_installed_bundles_and_respects_disable(
    tmp_path,
):
    from duraagent.harness.extensions.api import ExtensionConfigOverride

    registry, specs, records = bootstrap.reconcile_service_extensions(
        tmp_path / "store",
        profile_overrides={
            "builtin.compaction": ExtensionConfigOverride(enabled=False, config={}),
            "providers.openai-compatible": ExtensionConfigOverride(
                enabled=True,
                config={
                    "provider_id": "local-vllm",
                    "base_url": "http://127.0.0.1:8000/v1",
                },
            ),
        },
    )
    active_ids = {spec.id for spec in specs}
    assert {
        "builtin",
        "builtin.skills",
        "builtin.memory",
        "builtin.triggers",
        "providers.openai-compatible",
    } <= active_ids
    assert "builtin.compaction" not in active_ids
    assert "providers.openai" not in active_ids
    assert "providers.anthropic" not in active_ids
    assert "github-copilot" not in active_ids

    by_record_id = {record.id: record for record in records}
    assert by_record_id["builtin.compaction"].status == "disabled"
    assert by_record_id["builtin.compaction"].enabled is False
    assert by_record_id["providers.openai"].status == "disabled"
    assert by_record_id["providers.anthropic"].status == "disabled"
    assert by_record_id["github-copilot"].status == "disabled"

    # TriggerManager is exposed explicitly via Extension.services rather than start.__self__.
    by_ext_id = {ext.id: ext for ext in registry.resolve_all(specs)}
    assert any(
        isinstance(service, TriggerManager) for service in by_ext_id["builtin.triggers"].services
    )
