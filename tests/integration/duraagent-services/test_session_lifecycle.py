"""Service & CLI integration tests for session lifecycle (auto-title, rename, archive, search)."""

from __future__ import annotations

import asyncio
import json
import os
import sys

import pytest

from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.runtime import ModelResponse
from duraagent.harness.testing import MockModelProvider
from duraagent.services.protocol import RequestError
from tests._support.spec import spec

TOKEN = "test-only-service-token-not-a-credential"

pytestmark = pytest.mark.contract


def _client(url: str) -> HttpConnection:
    return HttpConnection(url, token=TOKEN)


async def _run_cli(url: str, *args: str) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "duraagent.clients.cli",
        "--url",
        url,
        *args,
        env={**os.environ, "DURA_AGENT_TOKEN": TOKEN},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout=15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode or 0, out.decode(), err.decode()


@spec(
    given="Service lifecycle endpoints",
    when="Sessions are renamed, archived, unarchived, and searched across Runtime restarts",
    then="preserve state and store isolation",
)
async def test_service_lifecycle_rename_archive_search_and_restart_persistence(
    make_runtime, make_store, serve
):
    shared_store = make_store("lifecycle")
    other_store = make_store("other-tenant")
    provider = MockModelProvider([ModelResponse(session_id="t", call_id="t", content="ok")])
    runtime, _ = await make_runtime(provider, store=shared_store)
    other_runtime, _ = await make_runtime(MockModelProvider([]), store=other_store)
    url = await serve(runtime)
    other_url = await serve(other_runtime)

    conn = _client(url)
    other_conn = _client(other_url)

    await conn.create(session_id="s-alpha", model="mock/vendor/model")
    await conn.create(session_id="s-beta", model="mock/vendor/model")
    await other_conn.create(session_id="s-alpha-other", model="mock/vendor/model")

    # Rename updates title durably without losing history and rejects blank titles
    renamed = await conn.rename(session_id="s-alpha", title="Quarterly Planning", event_id="ren-1")
    assert renamed["metadata"]["title"] == "Quarterly Planning"
    idempotent = await conn.rename(
        session_id="s-alpha", title="Quarterly Planning", event_id="ren-1"
    )
    assert idempotent["metadata"]["title"] == "Quarterly Planning"
    with pytest.raises(RequestError):
        await conn.rename(session_id="s-alpha", title="   ")

    # Archive excludes from default listing but preserves inspection and include_archived=true
    archived = await conn.archive(session_id="s-alpha", event_id="arch-1")
    assert archived["metadata"]["archived"] is True
    assert isinstance(archived["metadata"]["archived_at"], str)

    default_list = await conn.sessions()
    assert [item["session_id"] for item in default_list] == ["s-beta"]

    full_list = await conn.sessions(include_archived=True)
    assert [item["session_id"] for item in full_list] == ["s-alpha", "s-beta"]

    # Archived session remains durably inspectable
    resource = await conn.status(session_id="s-alpha")
    assert resource["metadata"]["archived"] is True
    assert resource["metadata"]["title"] == "Quarterly Planning"

    # Search filters by title and session ID, scoped strictly to this Runtime's store
    assert [item["session_id"] for item in await conn.sessions(query="quarterly")] == []
    assert [
        item["session_id"] for item in await conn.sessions(include_archived=True, query="quarterly")
    ] == ["s-alpha"]
    assert [item["session_id"] for item in await conn.sessions(query="BETA")] == ["s-beta"]
    assert [item["session_id"] for item in await other_conn.sessions(query="alpha")] == [
        "s-alpha-other"
    ]

    # Restarting Runtime over the same store preserves archive state and title
    restarted, _ = await make_runtime(MockModelProvider([]), store=make_store("lifecycle"))
    restarted_url = await serve(restarted)
    restarted_conn = _client(restarted_url)
    assert [item["session_id"] for item in await restarted_conn.sessions()] == ["s-beta"]
    restored_list = await restarted_conn.sessions(include_archived=True)
    assert [item["session_id"] for item in restored_list] == ["s-alpha", "s-beta"]
    assert restored_list[0]["metadata"]["title"] == "Quarterly Planning"

    # Unarchive restores to default list
    unarchived = await restarted_conn.unarchive(session_id="s-alpha", event_id="unarch-1")
    assert "archived" not in unarchived["metadata"]
    assert [item["session_id"] for item in await restarted_conn.sessions()] == ["s-alpha", "s-beta"]


@spec(
    given="builtin.session enabled on the Service",
    when="a turn runs",
    then="expose session state to the model and persist model-initiated title updates",
)
async def test_service_session_extension_lets_model_update_session_title(make_runtime, serve):
    from duraagent.harness.domain import ModelToolCall
    from duraagent.harness.extensions.api import ExtensionRegistry, ExtensionSpec
    from duraagent.harness.extensions.builtin import register as register_builtin

    registry = ExtensionRegistry()
    register_builtin(registry)
    session_ext = registry.resolve(
        registry.configure(ExtensionSpec(id="builtin.session", version="1"))
    )

    provider = MockModelProvider(
        [
            ModelResponse(
                session_id="t",
                call_id="t",
                content="",
                tool_calls=(
                    ModelToolCall(
                        tool_call_id="tc-title",
                        name="update_session_metadata",
                        arguments={"title": "Memory Leak Investigation"},
                    ),
                ),
            ),
            ModelResponse(session_id="t", call_id="t", content="done"),
        ]
    )
    runtime, _ = await make_runtime(provider, extensions=(session_ext,))
    url = await serve(runtime)
    conn = _client(url)

    await conn.create(session_id="s-auto", model="mock/vendor/model")
    await conn.send(session_id="s-auto", content="Debug memory leak")
    await runtime.wait_idle(session_id="s-auto")

    resource = await conn.status(session_id="s-auto")
    assert resource["metadata"]["title"] == "Memory Leak Investigation"
    assert "(untitled)" in provider.requests[0].system_prompt
    assert "'Memory Leak Investigation'" in provider.requests[1].system_prompt


@spec(
    given="Service Sessions",
    when=(
        "CLI rename, archive, unarchive, and list --include-archived --query run in plain text and "
        "JSON modes"
    ),
    then="reflect lifecycle state cleanly",
)
async def test_cli_lifecycle_subcommands_plain_text_and_json(make_runtime, serve):
    runtime, _ = await make_runtime(MockModelProvider([]))
    await runtime.create_session(session_id="s1")
    await runtime.create_session(session_id="s2", metadata={"title": "Keep Active"})
    url = await serve(runtime)

    # Rename (plain text, no ANSI escape codes)
    code, out, err = await _run_cli(url, "session", "rename", "s1", "Incident Triage")
    assert code == 0 and err == ""
    assert "\x1b[" not in out
    assert "s1" in out and 'title="Incident Triage"' in out

    # Archive (--json)
    code, out, err = await _run_cli(url, "session", "archive", "s1", "--json")
    assert code == 0 and err == ""
    archived_payload = json.loads(out)
    assert archived_payload["session_id"] == "s1"
    assert archived_payload["metadata"]["archived"] is True

    # Default list excludes archived; --include-archived + --query finds it
    code, out, err = await _run_cli(url, "session", "list", "--json")
    assert code == 0 and err == ""
    assert [item["session_id"] for item in json.loads(out)] == ["s2"]

    code, out, err = await _run_cli(url, "session", "list", "--include-archived", "-q", "triage")
    assert code == 0 and err == ""
    assert "\x1b[" not in out
    assert "s1" in out and "archived=yes" in out

    # Unarchive restores s1 to default list
    code, out, err = await _run_cli(url, "session", "unarchive", "s1", "--json")
    assert code == 0 and err == ""
    assert "archived" not in json.loads(out)["metadata"]

    code, out, err = await _run_cli(url, "session", "list", "--json")
    assert code == 0 and err == ""
    assert [item["session_id"] for item in json.loads(out)] == ["s1", "s2"]
