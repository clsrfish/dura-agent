"""Host parsing and process-composition checks; files stay outside the domain."""

import asyncio
import json

from aiohttp import web
from aiohttp.test_utils import TestServer

from duraagent.clients.cli.transport import HttpConnection
from duraagent.services import bootstrap
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"


@spec(
    given="a config file for serve",
    when="creating a session",
    then="defaults apply safely",
)
def test_service_command_wires_file_values_into_public_session_creation(tmp_path, monkeypatch):
    path = tmp_path / "duraagent.toml"
    path.write_text(
        """
[session]
system_prompt = "from host file"
max_operations_per_run = 5

[session.model]
reasoning_effort = "high"

[approval]
require_approval = ["delete"]
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("DURA_AGENT_TOKEN", TOKEN)

    completed = []

    def run_app(application, **kwargs):
        async def exercise():
            async with TestServer(await application) as server:
                connection = HttpConnection(
                    str(server.make_url("/")),
                    token=TOKEN,
                )
                resource = await connection.create(session_id="saved", model="chosen")
                assert resource["config"]["system_prompt"] == "from host file"
                assert resource["config"]["max_operations_per_run"] == 5
                assert resource["config"]["model"]["reasoning_effort"] == "high"
                assert resource["config"]["extension_config"]["builtin"] == {
                    "require_approval": ["delete"],
                    "default_action": "allow",
                    "rules": [],
                }
                assert TOKEN not in json.dumps(await connection.history(session_id="saved"))
                completed.append(True)

        asyncio.run(exercise())

    monkeypatch.setattr(web, "run_app", run_app)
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
        == 0
    )
    assert completed == [True]
