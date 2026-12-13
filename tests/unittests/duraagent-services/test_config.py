"""Unit tests for duraagent.toml parsing, env expansion, validation, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from duraagent.services import bootstrap
from duraagent.services.config import (
    ConfigError,
    expand_env_string,
    load_toml_config,
    parse_toml_config,
    render_initial_toml,
)
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"


@spec(
    given="a full single-user TOML config",
    when="parsed",
    then="all settings are resolved",
)
def test_parse_full_single_user_toml(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    toml_text = """
[service]
host = "127.0.0.1"
port = 9100
allowed_origins = ["http://127.0.0.1:5173", "https://app.example.com:443"]
shutdown_timeout_seconds = 15.0
log_level = "debug"

[service.auth]
token_env = "CUSTOM_TOKEN"
required = true

[storage]
data_dir = "${DATA_ROOT}/store"

[session]
system_prompt = "helpful"
max_operations_per_run = 12
tools = ["inquire"]

[session.model]
reasoning_effort = "high"

[approval]
require_approval = ["write_file", "run_shell"]

[workspace]
root = "./workspace"
max_output_chars = 16000

[providers.openai]
type = "openai"
api_key_env = "MY_OPENAI_KEY"
models = ["gpt-4o"]

[providers.local]
type = "openai-compatible"
vendor = "ollama"
base_url = "http://127.0.0.1:11434/v1"
models = ["llama3.2"]

[[mcp.servers]]
name = "docs"
transport = "stdio"
command = "python"
args = ["-m", "docs_mcp"]
cwd = "./workspace"
env_vars = { DOCS_TOKEN = "DOCS_API_TOKEN" }

[extensions.retry]
max_attempts = 4

[extensions.compaction]
enabled = false
trigger_ratio = 0.7
"""
    env = {"DATA_ROOT": str(tmp_path), "CUSTOM_TOKEN": TOKEN}
    cfg = parse_toml_config(toml_text, base_dir=tmp_path, env=env)

    assert cfg.service.host == "127.0.0.1"
    assert cfg.service.port == 9100
    assert cfg.service.allowed_origins == ("http://127.0.0.1:5173", "https://app.example.com")
    assert cfg.service.shutdown_timeout_seconds == 15.0
    assert cfg.service.log_level == "DEBUG"
    assert cfg.service.auth.token_env == "CUSTOM_TOKEN"
    assert cfg.service.auth.required is True
    assert cfg.service.auth.resolve_token(env, host=cfg.service.host) == TOKEN

    profile = cfg.select_profile()
    assert profile.name == "default"
    assert profile.data_dir == tmp_path / "store"
    assert profile.session.system_prompt == "helpful"
    assert profile.session.max_operations_per_run == 12
    assert profile.session.model.reasoning_effort == "high"
    assert profile.session.tools == ("inquire",)
    assert profile.extension_config["builtin"] == {"require_approval": ["write_file", "run_shell"]}
    assert profile.extension_config["workspace"]["root"] == str(ws.resolve())
    assert profile.extension_config["providers.openai"]["provider_id"] == "openai"
    assert profile.extension_config["providers.openai"]["api_key_env"] == "MY_OPENAI_KEY"
    assert profile.extension_config["providers.openai-compatible"]["provider_id"] == "local"
    assert profile.extension_config["mcp"]["servers"][0]["cwd"] == str(ws.resolve())
    assert "builtin.retry" in profile.extension_config
    assert "builtin.compaction" not in profile.extension_config
    assert set(profile.referenced_env_vars) == {"MY_OPENAI_KEY", "DOCS_API_TOKEN"}


@spec(
    given="a multi-profile TOML",
    when="selected",
    then="known profiles load and unknown fail",
)
def test_parse_multi_profile_toml_and_selection(tmp_path: Path):
    toml_text = """
[service]
default_profile = "personal"

[profiles.personal.storage]
data_dir = "./personal-data"

[profiles.personal.approval]
require_approval = ["run_shell"]

[profiles.work.storage]
data_dir = "./work-data"

[profiles.work.providers.copilot]
type = "github-copilot"
provider_id = "work-copilot"
timeout = 45.0
"""
    cfg = parse_toml_config(toml_text, base_dir=tmp_path, env={})
    personal = cfg.select_profile()
    work = cfg.select_profile("work")

    assert personal.name == "personal"
    assert personal.data_dir == (tmp_path / "personal-data").resolve()
    assert work.name == "work"
    assert work.data_dir == (tmp_path / "work-data").resolve()
    assert work.extension_config["github-copilot"] == {
        "instances": [{"provider_id": "work-copilot", "timeout": 45.0}]
    }

    with pytest.raises(ConfigError, match="Unknown profile 'missing'"):
        cfg.select_profile("missing")


@spec(
    given="env placeholders",
    when="expanded",
    then="defaults/escapes resolve and bad syntax fails",
)
def test_env_expansion_defaults_escaping_and_errors():
    env = {"HOST_NAME": "127.0.0.1", "EMPTY_VAR": ""}
    assert expand_env_string("${HOST_NAME}", env, path="service.host") == "127.0.0.1"
    assert expand_env_string("${MISSING:-fallback}", env, path="a") == "fallback"
    assert expand_env_string("${EMPTY_VAR:-fallback}", env, path="a") == "fallback"
    assert expand_env_string("cost=$$100", env, path="a") == "cost=$100"

    with pytest.raises(ConfigError, match="Environment variable 'MISSING' is not set"):
        expand_env_string("${MISSING}", env, path="storage.data_dir")

    with pytest.raises(ConfigError, match="Unclosed environment variable placeholder"):
        expand_env_string("${UNCLOSED", env, path="storage.data_dir")

    with pytest.raises(ConfigError, match="Invalid environment variable name"):
        expand_env_string("${123BAD}", env, path="storage.data_dir")


@spec(
    given="invalid TOML or inline secrets",
    when="parsed",
    then="ConfigError hides secrets",
)
@pytest.mark.parametrize(
    ("toml_text", "expected_fragment"),
    [
        ("not = [valid toml", "Invalid TOML syntax"),
        ("unknown_root = 1", "Unknown field(s): unknown_root"),
        ("[service]\nport = 0", "port must be an integer between 1 and 65535"),
        ("[service]\nport = true", "port must be an integer between 1 and 65535"),
        ('[service]\nallowed_origins = ["*"]', "service.allowed_origins[0]"),
        ('[service]\nlog_level = "VERBOSE"', "Unsupported log_level"),
        ('[service.auth]\ntoken = "inline-secret-value"', "Plaintext secret field 'token'"),
        (
            '[providers.openai]\ntype = "openai"\napi_key = "sk-inline-secret"',
            "Plaintext secret field 'api_key'",
        ),
        ('[providers.bad]\ntype = "unknown-vendor"', "Unknown provider type"),
        (
            '[providers.a]\ntype = "openai"\n[providers.b]\ntype = "openai"',
            "Duplicate provider type 'openai'",
        ),
        ("[workspace]\nmax_results = 10", "workspace.root is required"),
        (
            '[approval]\nrequire_approval = ["a"]\n[extensions.builtin]\nrequire_approval = ["b"]',
            "defined in both [approval] and [extensions.builtin]",
        ),
        (
            '[extensions."bad.module:register"]\nfoo = 1',
            "Invalid extension id 'bad.module:register'",
        ),
        (
            '[storage]\ndata_dir = "./a"\n[profiles.p1.storage]\ndata_dir = "./b"',
            "Cannot mix top-level runtime section",
        ),
        ("[profiles]", "must define at least one named profile"),
    ],
)
def test_validation_errors_are_actionable_and_never_leak_secrets(
    tmp_path: Path, toml_text: str, expected_fragment: str
):
    with pytest.raises(ConfigError) as exc_info:
        parse_toml_config(toml_text, base_dir=tmp_path, env={})
    message = str(exc_info.value)
    assert expected_fragment in message
    assert "inline-secret-value" not in message
    assert "sk-inline-secret" not in message


@spec(
    given="a non-loopback host",
    when="resolving auth token",
    then="missing tokens fail",
)
def test_non_loopback_host_requires_auth_token(tmp_path: Path):
    cfg = parse_toml_config('[service]\nhost = "0.0.0.0"\n', base_dir=tmp_path, env={})
    with pytest.raises(ConfigError, match="Non-loopback bind host"):
        cfg.service.auth.resolve_token({}, host=cfg.service.host)
    resolved = cfg.service.auth.resolve_token({"DURA_AGENT_TOKEN": TOKEN}, host=cfg.service.host)
    assert resolved == TOKEN


@spec(
    given="a short required auth token",
    when="resolved",
    then="ConfigError hides the secret value",
)
def test_short_token_rejected_without_leaking_value(tmp_path: Path):
    cfg = parse_toml_config("[service.auth]\nrequired = true\n", base_dir=tmp_path, env={})
    with pytest.raises(ConfigError, match="at least 32 characters") as exc_info:
        cfg.service.auth.resolve_token({"DURA_AGENT_TOKEN": "too-short-secret"}, host="127.0.0.1")
    assert "too-short-secret" not in str(exc_info.value)


@spec(
    given="a missing TOML file path",
    when="loaded",
    then="ConfigError reports it was not found",
)
def test_load_missing_toml_file_raises_actionable_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="Configuration file not found"):
        load_toml_config(tmp_path / "missing.toml")


@spec(
    given="valid and bad configs",
    when="validate and doctor run",
    then="results match",
)
def test_cli_validate_and_doctor_commands(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        f"""
[service]
host = "127.0.0.1"
port = 8765

[service.auth]
token_env = "DURA_AGENT_TOKEN"
required = true

[storage]
data_dir = "{(tmp_path / "data").as_posix()}"

[workspace]
root = "{ws.as_posix()}"

[approval]
require_approval = ["run_shell"]
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)

    # validate stays silent on success without --json
    assert bootstrap.main(["validate", "--config", str(config_file)]) == 0
    assert capsys.readouterr() == ("", "")

    # validate --json returns structured output
    assert bootstrap.main(["--config", str(config_file), "validate", "--json"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    parsed = json.loads(out)
    assert parsed["ok"] is True
    assert parsed["auth_enabled"] is True
    assert {"builtin", "workspace", "builtin.skills", "builtin.triggers"} <= set(
        parsed["extensions"]
    )

    # doctor --json succeeds
    assert bootstrap.main(["doctor", "--config", str(config_file), "--json"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    report = json.loads(out)
    assert report["ok"] is True
    assert any(c["check"] == "workspace" and c["status"] == "ok" for c in report["checks"])

    # invalid config fails validate with exit 1 and actionable stderr
    bad_file = tmp_path / "bad.toml"
    bad_file.write_text("[service]\nport = 99999\n", encoding="utf-8")
    assert bootstrap.main(["validate", "--config", str(bad_file)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "service.port" in err


@spec(
    given="--config without a subcommand",
    when="main runs",
    then="it defaults to serving",
)
def test_cli_defaults_to_serve_when_command_omitted(tmp_path: Path, monkeypatch):
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        f'[storage]\ndata_dir = "{(tmp_path / "data").as_posix()}"\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("DURA_AGENT_TOKEN", raising=False)
    captured: dict[str, object] = {}

    def fake_run_app(coro, **kwargs):
        captured["kwargs"] = kwargs
        coro.close()

    monkeypatch.setattr(bootstrap.web, "run_app", fake_run_app)
    assert bootstrap.main(["--config", str(config_file)]) == 0
    assert captured["kwargs"]["host"] == "127.0.0.1"
    assert captured["kwargs"]["port"] == 8765


@spec(
    given="an unreachable URL",
    when="status --json runs",
    then="it exits 1 with an error payload",
)
def test_cli_status_command_handles_unreachable_service(capsys):
    code = bootstrap.main(["status", "--url", "http://127.0.0.1:1", "--timeout", "0.2", "--json"])
    assert code == 1
    out, err = capsys.readouterr()
    assert err == ""
    payload = json.loads(out)
    assert payload["ok"] is False
    assert "Unable to reach service" in payload["error"]


@spec(
    given="healthy probe endpoints",
    when="status --json runs",
    then="it exits 0 with JSON status",
)
def test_cli_status_command_reports_healthy_service(monkeypatch, capsys):

    def fake_probe(url: str, *, timeout: float):
        if url.endswith("/healthz"):
            return 200, {"status": "ok", "ready": True}
        return 200, {"status": "ready"}

    monkeypatch.setattr(bootstrap, "_probe_json_endpoint", fake_probe)
    code = bootstrap.main(["status", "--url", "http://127.0.0.1:8765", "--json"])
    assert code == 0
    out, err = capsys.readouterr()
    assert err == ""
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["healthz"]["status"] == "ok"
    assert payload["readyz"]["status"] == "ready"
    assert not any(ch == "\x1b" for ch in out)


@spec(
    given="each supported provider",
    when="render_initial_toml runs",
    then="TOML validates",
)
@pytest.mark.parametrize("provider", ["openai", "anthropic", "openai-compatible", "github-copilot"])
def test_render_initial_toml_passes_validation_for_all_providers(tmp_path: Path, provider: str):
    rendered = render_initial_toml(
        provider=provider,
        data_dir=(tmp_path / "data").as_posix(),
        workspace_root=tmp_path.as_posix(),
        web_dir=(tmp_path / "web").as_posix(),
    )
    parsed = parse_toml_config(rendered, base_dir=tmp_path, env={})
    assert parsed.service.host == "127.0.0.1"
    assert parsed.service.port == 8765
    assert parsed.service.web_dir == (tmp_path / "web")
    profile = parsed.select_profile()
    assert profile.data_dir == (tmp_path / "data")
    assert "workspace" in profile.extension_config


@spec(
    given="init CLI args",
    when="run",
    then="it writes valid TOML and guards overwrites",
)
def test_cli_init_scaffolds_valid_config_and_guards_overwrite(tmp_path: Path, capsys):
    out_file = tmp_path / "duraagent.toml"
    assert bootstrap.main(["init", "--output", str(out_file), "--provider", "openai"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert str(out_file) in out
    assert out_file.is_file()

    # Generated config immediately passes validate
    assert bootstrap.main(["validate", "--config", str(out_file)]) == 0
    assert capsys.readouterr() == ("", "")

    # Refuses to overwrite without --force
    assert bootstrap.main(["init", "--output", str(out_file)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "--force" in err

    # Overwrites cleanly with --force and --json
    assert (
        bootstrap.main(
            [
                "init",
                "--output",
                str(out_file),
                "--provider",
                "anthropic",
                "--force",
                "--json",
            ]
        )
        == 0
    )
    out, err = capsys.readouterr()
    assert err == ""
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["provider"] == "anthropic"
    assert "ANTHROPIC_API_KEY" in out_file.read_text(encoding="utf-8")


@spec(
    given="a configured web_dir",
    when="doctor runs",
    then="it fails until index.html exists",
)
def test_doctor_reports_web_dir_status(tmp_path: Path, capsys):
    web_dir = tmp_path / "dist"
    web_dir.mkdir()
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        f'[service]\nweb_dir = "{web_dir.as_posix()}"\n'
        f'[storage]\ndata_dir = "{(tmp_path / "data").as_posix()}"\n',
        encoding="utf-8",
    )

    # Fails when index.html is missing
    assert bootstrap.main(["doctor", "--config", str(config_file), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert any(c["check"] == "web_ui" and c["status"] == "fail" for c in report["checks"])

    # Passes once index.html exists
    (web_dir / "index.html").write_text("<!doctype html><html></html>", encoding="utf-8")
    assert bootstrap.main(["doctor", "--config", str(config_file), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert any(c["check"] == "web_ui" and c["status"] == "ok" for c in report["checks"])


@spec(
    given="third-party and disabled extensions in TOML",
    when="parsed",
    then="both persist",
)
def test_toml_allows_third_party_extensions_without_register_and_preserves_disabled(tmp_path: Path):
    cfg = parse_toml_config(
        """
[extensions.acme-plugin]
endpoint = "https://acme.example.com"

[extensions.compaction]
enabled = false
""",
        base_dir=tmp_path,
        env={},
    )
    profile = cfg.select_profile()
    assert profile.extensions == ()
    assert profile.extension_config == {"acme-plugin": {"endpoint": "https://acme.example.com"}}
    assert profile.disabled_extensions == frozenset({"builtin.compaction"})
    overrides = profile.extension_overrides()
    assert overrides["acme-plugin"].enabled is True
    assert overrides["acme-plugin"].config == {"endpoint": "https://acme.example.com"}
    assert overrides["builtin.compaction"].enabled is False


@spec(
    given="declarative approval rules in TOML",
    when="loaded",
    then="builtin config preserves them",
)
def test_approval_declarative_rules_and_default_action_from_toml(tmp_path: Path):
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        """
[approval]
default_action = "ask"
require_approval = ["write_file"]

[[approval.rules]]
action = "deny"
tool = "run_shell"
reason = "Blocked rm"
match = { command = "rm -rf*" }

[[approval.rules]]
action = "allow"
tool = "read_*"
""".strip(),
        encoding="utf-8",
    )
    loaded = load_toml_config(config_file)
    builtin_cfg = loaded.select_profile().extension_config["builtin"]
    assert builtin_cfg["default_action"] == "ask"
    assert builtin_cfg["require_approval"] == ["write_file"]
    assert builtin_cfg["rules"] == [
        {
            "action": "deny",
            "tool": "run_shell",
            "match": {"command": "rm -rf*"},
            "reason": "Blocked rm",
        },
        {"action": "allow", "tool": "read_*"},
    ]


@spec(
    given="an invalid approval default_action in TOML",
    when="loaded",
    then="ConfigError is raised",
)
def test_approval_rules_reject_invalid_action_in_toml(tmp_path: Path):
    config_file = tmp_path / "duraagent.toml"
    config_file.write_text(
        """
[approval]
default_action = "invalid"
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="default_action"):
        load_toml_config(config_file)
