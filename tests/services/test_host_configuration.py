"""Host parsing and process-composition checks; files stay outside the domain."""

import asyncio
import json

import pytest
from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import SessionChoices
from duraagent.services import bootstrap

TOKEN = "test-only-service-token-not-a-credential"


def test_explicit_file_and_allowlisted_registration(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "session": {
                    "system_prompt": "global",
                    "model": {"reasoning_effort": "high"},
                    "max_operations_per_run": 8,
                    "tools": ["inquire"],
                },
                "extensions": {"builtin": {"require_approval": ["add"]}},
            }
        )
    )
    defaults, values = bootstrap._configuration(path)
    assert defaults.model.name == "default" and defaults.model.reasoning_effort == "high"
    assert defaults.tools == ("inquire",) and defaults.max_operations_per_run == 8
    selected, declarations = bootstrap._extensions(
        ["duraagent.harness.extensions.builtin:register"],
        values,
    )
    assert selected.resolve_all(declarations)[0].config == {"require_approval": ["add"]}
    assert bootstrap._configuration(None) == (SessionChoices(), {})
    with pytest.raises(FileNotFoundError):
        bootstrap._configuration(tmp_path / "missing.json")


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '{"session":[]}',
        '{"session":{"unknown":1}}',
        '{"session":{"max_operations_per_run":true}}',
        '{"session":{"model":{"context_window_tokens":true}}}',
        '{"extensions":{"builtin":[]}}',
        '{"extensions":{"builtin":{"x":NaN}}}',
        '{"session":{},"session":{}}',
        '{"session":{"model":{"x":1e999}}}',
        '{"service_token":"test-secret-not-a-credential"}',
        '{"extensions":{"builtin":{"service_token":"test-secret-not-a-credential"}}}',
        '{"extensions":{"unknown.module:factory":{}}}',
    ],
)
def test_invalid_file_fails_before_server_or_storage(tmp_path, monkeypatch, capsys, raw):
    path = tmp_path / "config.json"
    path.write_text(raw)
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)

    def forbidden(*args, **kwargs):
        pytest.fail("An invalid configuration must not start the host")

    monkeypatch.setattr(bootstrap.web, "run_app", forbidden)
    assert (
        bootstrap.main(
            [
                "--config",
                str(path),
                "--runtime",
                f"main={tmp_path / 'store'}",
                "--extension",
                "duraagent.harness.extensions.builtin:register",
                "serve",
            ]
        )
        == 1
    )
    assert not (tmp_path / "store").exists()
    assert "test-secret-not-a-credential" not in capsys.readouterr().err


def test_service_command_wires_file_values_into_public_session_creation(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "session": {
                    "system_prompt": "from host file",
                    "model": {"reasoning_effort": "high"},
                    "max_operations_per_run": 5,
                },
                "extensions": {"builtin": {"require_approval": ["delete"]}},
            }
        )
    )
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)

    completed = []

    def run_app(application, **kwargs):
        async def exercise():
            async with TestServer(await application) as server:
                connection = HttpConnection(
                    str(server.make_url("/")),
                    runtime="main",
                    token=TOKEN,
                )
                resource = await connection.create(session_id="saved", model="chosen")
                assert resource["config"]["system_prompt"] == "from host file"
                assert resource["config"]["max_operations_per_run"] == 5
                assert resource["config"]["model"]["reasoning_effort"] == "high"
                assert resource["config"]["extension_config"] == {
                    "builtin": {"require_approval": ["delete"]},
                }
                assert TOKEN not in json.dumps(await connection.history(session_id="saved"))
                completed.append(True)

        asyncio.run(exercise())

    monkeypatch.setattr(bootstrap.web, "run_app", run_app)
    assert (
        bootstrap.main(
            [
                "--config",
                str(path),
                "--runtime",
                f"main={tmp_path / 'store'}",
                "--extension",
                "duraagent.harness.extensions.builtin:register",
                "serve",
            ]
        )
        == 0
    )
    assert completed == [True]
