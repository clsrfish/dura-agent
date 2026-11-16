"""Host parsing and process-composition checks; files stay outside the domain."""

import asyncio
import json

from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.services import bootstrap

TOKEN = "test-only-service-token-not-a-credential"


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
