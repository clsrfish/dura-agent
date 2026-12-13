"""Tests for unified Extension Actions control plane."""

from __future__ import annotations

import pytest
from aiohttp.test_utils import TestClient, TestServer

from duraagent.harness.extensions.api import Extension, ExtensionAction, Json
from duraagent.harness.extensions.builtin.memory import MemoryConfig, SqliteMemoryStore, memory
from duraagent.services.bootstrap import create_app, create_service_runtime
from tests._support.spec import spec


@spec(
    given="a typed extension action",
    when="invoked over HTTP",
    then="valid and error paths work",
)
async def test_extension_actions_advertised_and_invoked_over_http(tmp_path):

    async def ping(arguments: dict[str, Json]) -> Json:
        return {"pong": arguments.get("message", "ok")}

    ext = Extension(
        id="demo.control",
        version="1",
        actions=(
            ExtensionAction(
                name="ping",
                description="Echo a message.",
                input_schema={
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "additionalProperties": False,
                },
                handler=ping,
            ),
        ),
    )
    runtime = await create_service_runtime(tmp_path / "store", extensions=(ext,))
    app = create_app(runtime)

    async with TestClient(TestServer(app)) as client:
        async with client.get("/v1/extensions") as resp:
            assert resp.status == 200
            payload = await resp.json()
        entry = next(item for item in payload["extensions"] if item["id"] == "demo.control")
        assert entry["capabilities"]["actions"] == [
            {
                "name": "ping",
                "description": "Echo a message.",
                "input_schema": {
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "additionalProperties": False,
                },
            }
        ]

        async with client.post(
            "/v1/extensions/demo.control/actions/ping",
            json={"arguments": {"message": "hello"}},
        ) as resp:
            assert resp.status == 200
            assert await resp.json() == {
                "extension_id": "demo.control",
                "action": "ping",
                "result": {"pong": "hello"},
            }

        # Schema violation -> 400 invalid_request
        async with client.post(
            "/v1/extensions/demo.control/actions/ping",
            json={"arguments": {"unexpected": 1}},
        ) as resp:
            assert resp.status == 400
            assert (await resp.json())["error"]["code"] == "invalid_request"

        # Unknown action -> 404 extension_action_not_found
        async with client.post(
            "/v1/extensions/demo.control/actions/missing",
            json={},
        ) as resp:
            assert resp.status == 404
            assert (await resp.json())["error"]["code"] == "extension_action_not_found"

        # Unknown extension -> 404 extension_not_found
        async with client.post(
            "/v1/extensions/nope/actions/ping",
            json={},
        ) as resp:
            assert resp.status == 404
            assert (await resp.json())["error"]["code"] == "extension_not_found"


@spec(
    given="seeded builtin memory",
    when="list, search, and delete run via HTTP",
    then="all work",
)
async def test_builtin_memory_control_plane_actions_end_to_end(tmp_path):
    store = SqliteMemoryStore(str(tmp_path / "memory.sqlite3"))
    store.initialize()
    saved = store.remember(namespace="default", content="User prefers pnpm over npm", key="pkg_mgr")
    mem_ext = memory(MemoryConfig(db_path=str(tmp_path / "memory.sqlite3")), store=store)

    runtime = await create_service_runtime(tmp_path / "store", extensions=(mem_ext,))
    app = create_app(runtime)

    async with TestClient(TestServer(app)) as client:
        async with client.post(
            "/v1/extensions/builtin.memory/actions/list",
            json={"arguments": {"namespace": "default"}},
        ) as resp:
            assert resp.status == 200
            listed = (await resp.json())["result"]
            assert listed["count"] == 1
            assert listed["entries"][0]["memory_id"] == saved.memory_id

        async with client.post(
            "/v1/extensions/builtin.memory/actions/search",
            json={"arguments": {"query": "pnpm"}},
        ) as resp:
            assert resp.status == 200
            searched = (await resp.json())["result"]
            assert searched["count"] == 1
            assert searched["hits"][0]["key"] == "pkg_mgr"

        async with client.post(
            "/v1/extensions/builtin.memory/actions/delete",
            json={"arguments": {"key": "pkg_mgr"}},
        ) as resp:
            assert resp.status == 200
            assert (await resp.json())["result"]["deleted"] == 1

        async with client.post(
            "/v1/extensions/builtin.memory/actions/list",
            json={},
        ) as resp:
            assert resp.status == 200
            assert (await resp.json())["result"]["count"] == 0


@spec(
    given="duplicate action names on an Extension",
    when="constructed",
    then="ValueError is raised",
)
def test_extension_rejects_duplicate_action_names():

    async def noop(_args: dict[str, Json]) -> Json:
        return None

    with pytest.raises(ValueError, match="Duplicate extension action name"):
        Extension(
            id="dup.ext",
            version="1",
            actions=(
                ExtensionAction(name="ping", handler=noop),
                ExtensionAction(name="ping", handler=noop),
            ),
        )
