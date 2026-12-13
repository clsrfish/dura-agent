"""Behavioral tests for CLI HTTP and WebSocket wire contract validation via HttpConnection."""

from typing import get_args

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from jsonschema import ValidationError

from duraagent.clients.cli.transport import HttpConnection, ServiceError
from duraagent.services.protocol.contracts import (
    CancelSessionResult,
    DeleteTriggerResult,
    EphemeralKind,
    EphemeralUpdateItem,
    ExtensionActionResource,
    ExtensionReloadPolicy,
    ExtensionResource,
    ExtensionStatus,
    InvokeExtensionActionResult,
    MisfirePolicy,
    RuntimeObservationItem,
    RuntimeObservationKind,
    SessionExecutionState,
    SessionUsageMetrics,
    TriggerKind,
    TriggerResource,
    TriggerStatus,
)
from tests._support.cli_resources import snapshot as snapshot
from tests._support.spec import spec


@spec(
    given="valid and mismatched session, summary, and receipt payloads",
    when="HttpConnection decodes them",
    then="valid payloads succeed and mismatched or extra fields raise ValidationError",
)
async def test_resources_and_admission_receipts_have_distinct_wire_contracts(snapshot):
    receipt = {"session_id": "session", "event_id": "input", "created": True}
    summary = {
        "session_id": "session",
        "model": "mock/vendor/model",
        "metadata": {},
        "execution_state": "idle",
        "waiting_call_count": 0,
        "pending_input_count": 0,
        "last_wake_source": None,
        "needs_attention": False,
        "can_resume": False,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    responses: dict[str, object] = {
        "status": snapshot,
        "send": receipt,
        "sessions": [summary],
    }

    async def get_status(_request):
        return web.json_response(responses["status"])

    async def post_send(_request):
        return web.json_response(responses["send"])

    async def get_sessions(_request):
        return web.json_response(responses["sessions"])

    app = web.Application()
    app.router.add_get("/v1/sessions/session", get_status)
    app.router.add_post("/v1/sessions/session/messages", post_send)
    app.router.add_get("/v1/sessions", get_sessions)

    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("/")), token="test")
        assert (await conn.status(session_id="session"))["session_id"] == "session"
        assert (await conn.send(session_id="session", content="hi"))["event_id"] == "input"
        assert len(await conn.sessions()) == 1

        responses["status"] = receipt
        with pytest.raises((ServiceError, ValidationError)):
            await conn.status(session_id="session")

        responses["send"] = snapshot
        with pytest.raises((ServiceError, ValidationError)):
            await conn.send(session_id="session", content="hi")

        responses["sessions"] = [snapshot]
        with pytest.raises((ServiceError, ValidationError)):
            await conn.sessions()

        for extra in ("state", "latest_model_result", "admission"):
            responses["status"] = {**snapshot, extra: None}
            with pytest.raises((ServiceError, ValidationError)):
                await conn.status(session_id="session")


@spec(
    given=(
        "valid and invalid runtime observation WebSocket frames covering every protocol "
        "RuntimeObservationKind"
    ),
    when="HttpConnection streams runtime_events",
    then=(
        "every declared kind yields and invalid kinds, missing required keys, or extra fields fail "
        "validation"
    ),
)
async def test_runtime_observation_item_wire_contract():
    valid = {
        "kind": "session_created",
        "session_id": "s1",
        "summary": {
            "session_id": "s1",
            "model": "mock/vendor/model",
            "metadata": {},
            "execution_state": "idle",
            "waiting_call_count": 0,
            "pending_input_count": 0,
            "last_wake_source": "external:email/received",
            "needs_attention": False,
            "can_resume": False,
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
        },
        "timestamp": "2026-01-01T00:00:00+00:00",
    }
    assert set(valid) == RuntimeObservationItem.__required_keys__
    current_item: dict[str, object] = {"item": valid}

    async def ws_handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "ready"})
        await ws.send_json({"type": "observation", "item": current_item["item"]})
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/events", ws_handler)

    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("/")), token="test")
        for kind in get_args(RuntimeObservationKind.__value__):
            candidate = {**valid, "kind": kind}
            current_item["item"] = candidate
            async with conn.runtime_events() as stream:
                received = [item async for item in stream]
            assert received == [candidate]

        for bad in (
            {**valid, "kind": "unknown"},
            {**valid, "session_id": "   "},
            {**valid, "timestamp": ""},
            {**valid, "extra": True},
            *(
                {key: value for key, value in valid.items() if key != missing}
                for missing in RuntimeObservationItem.__required_keys__
            ),
        ):
            current_item["item"] = bad
            with pytest.raises((ServiceError, ValidationError)):
                async with conn.runtime_events() as stream:
                    _ = [item async for item in stream]


@spec(
    given="TriggerResource and DeleteTriggerResult payloads matching protocol contracts",
    when=(
        "HttpConnection decodes them across all TriggerKind, TriggerStatus, and MisfirePolicy enums"
    ),
    then="valid payloads succeed and missing keys, extra keys, or unknown enum values fail",
)
async def test_trigger_and_delete_trigger_wire_contract_parity():
    valid_trigger: dict[str, object] = {
        "trigger_id": "trig-1",
        "namespace": "default",
        "session_id": "session",
        "kind": "cron",
        "name": "nightly",
        "status": "active",
        "event_name": "tick",
        "payload": {"step": 1},
        "timezone": "UTC",
        "misfire_policy": "fire_once",
        "has_webhook_secret": False,
        "signature_header": "X-DuraAgent-Signature",
        "fire_count": 0,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "cron": "0 0 * * *",
        "interval_seconds": None,
        "run_at": None,
        "next_fire_at": "2026-01-02T00:00:00+00:00",
        "last_fired_at": None,
    }
    valid_delete: dict[str, object] = {"trigger_id": "trig-1", "deleted": True}
    assert set(valid_trigger) == TriggerResource.__required_keys__
    assert set(valid_delete) == DeleteTriggerResult.__required_keys__
    responses: dict[str, object] = {"trigger": valid_trigger, "delete": valid_delete}

    async def get_trigger(_request):
        return web.json_response(responses["trigger"])

    async def delete_trigger(_request):
        return web.json_response(responses["delete"])

    app = web.Application()
    app.router.add_get("/v1/triggers/trig-1", get_trigger)
    app.router.add_delete("/v1/triggers/trig-1", delete_trigger)

    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("/")), token="test")
        for kind in get_args(TriggerKind.__value__):
            responses["trigger"] = {**valid_trigger, "kind": kind}
            assert (await conn.get_trigger(trigger_id="trig-1"))["kind"] == kind
        for status in get_args(TriggerStatus.__value__):
            responses["trigger"] = {**valid_trigger, "status": status}
            assert (await conn.get_trigger(trigger_id="trig-1"))["status"] == status
        for policy in get_args(MisfirePolicy.__value__):
            responses["trigger"] = {**valid_trigger, "misfire_policy": policy}
            assert (await conn.get_trigger(trigger_id="trig-1"))["misfire_policy"] == policy

        assert await conn.delete_trigger(trigger_id="trig-1") == valid_delete

        for bad_trigger in (
            {**valid_trigger, "kind": "unknown"},
            {**valid_trigger, "status": "unknown"},
            {**valid_trigger, "misfire_policy": "unknown"},
            {**valid_trigger, "extra": True},
            *(
                {key: value for key, value in valid_trigger.items() if key != missing}
                for missing in TriggerResource.__required_keys__
            ),
        ):
            responses["trigger"] = bad_trigger
            with pytest.raises((ServiceError, ValidationError)):
                await conn.get_trigger(trigger_id="trig-1")

        for bad_delete in (
            {**valid_delete, "extra": True},
            *(
                {key: value for key, value in valid_delete.items() if key != missing}
                for missing in DeleteTriggerResult.__required_keys__
            ),
        ):
            responses["delete"] = bad_delete
            with pytest.raises((ServiceError, ValidationError)):
                await conn.delete_trigger(trigger_id="trig-1")


@spec(
    given="CancelSessionResult and SessionUsageMetrics matching protocol contracts",
    when="HttpConnection decodes cancel and status responses across every SessionExecutionState",
    then="valid payloads succeed and missing keys, extra keys, or unknown states fail validation",
)
async def test_cancel_session_and_usage_metrics_wire_contract_parity(snapshot):
    valid_cancel: dict[str, object] = {
        "session_id": "session",
        "cancelled": True,
        "execution_state": "idle",
        "event_id": "cancel-1",
    }
    valid_usage: dict[str, object] = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "latest_input_tokens": 40,
        "context_window_tokens": 8192,
        "model_call_count": 2,
        "tool_call_count": 1,
        "compaction_count": 0,
        "tool_durations_ms": {"ping": 12},
    }
    assert set(valid_cancel) == CancelSessionResult.__required_keys__
    assert set(valid_usage) == SessionUsageMetrics.__required_keys__
    responses: dict[str, object] = {
        "cancel": valid_cancel,
        "status": {**snapshot, "usage": valid_usage},
    }

    async def post_cancel(_request):
        return web.json_response(responses["cancel"])

    async def get_status(_request):
        return web.json_response(responses["status"])

    app = web.Application()
    app.router.add_post("/v1/sessions/session/cancel", post_cancel)
    app.router.add_get("/v1/sessions/session", get_status)

    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("/")), token="test")
        for state in get_args(SessionExecutionState.__value__):
            responses["cancel"] = {**valid_cancel, "execution_state": state}
            assert (await conn.cancel(session_id="session"))["execution_state"] == state
        assert (await conn.status(session_id="session")).get("usage") == valid_usage

        for bad_cancel in (
            {**valid_cancel, "execution_state": "unknown"},
            {**valid_cancel, "extra": True},
            *(
                {key: value for key, value in valid_cancel.items() if key != missing}
                for missing in CancelSessionResult.__required_keys__
            ),
        ):
            responses["cancel"] = bad_cancel
            with pytest.raises((ServiceError, ValidationError)):
                await conn.cancel(session_id="session")

        for bad_usage in (
            {**valid_usage, "extra": 1},
            *(
                {key: value for key, value in valid_usage.items() if key != missing}
                for missing in SessionUsageMetrics.__required_keys__
            ),
        ):
            responses["status"] = {**snapshot, "usage": bad_usage}
            with pytest.raises((ServiceError, ValidationError)):
                await conn.status(session_id="session")


@spec(
    given="EphemeralUpdateItem WebSocket frames covering every protocol EphemeralKind",
    when="HttpConnection streams session events",
    then=(
        "valid frames reach on_ephemeral and invalid kinds, missing required keys, or extra keys "
        "fail validation"
    ),
)
async def test_ephemeral_update_item_wire_contract_parity():
    valid: dict[str, object] = {
        "session_id": "session",
        "call_id": "call-1",
        "kind": "model_delta",
        "text": "hello",
        "data": {"chunk": 1},
        "timestamp": "2026-01-01T00:00:00+00:00",
    }
    assert set(valid) == EphemeralUpdateItem.__required_keys__
    current_item: dict[str, object] = {"item": valid}

    async def ws_handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "checkpoint", "cursor": -1})
        await ws.send_json({"type": "ephemeral", "item": current_item["item"]})
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/v1/sessions/session/events", ws_handler)

    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("/")), token="test")
        for kind in get_args(EphemeralKind.__value__):
            candidate = {**valid, "kind": kind}
            current_item["item"] = candidate
            seen: list[object] = []
            async with conn.events(session_id="session", on_ephemeral=seen.append) as stream:
                _ = [item async for item in stream]
            assert seen == [candidate]

        for bad in (
            {**valid, "kind": "unknown"},
            {**valid, "extra": True},
            *(
                {key: value for key, value in valid.items() if key != missing}
                for missing in EphemeralUpdateItem.__required_keys__
            ),
        ):
            current_item["item"] = bad
            with pytest.raises((ServiceError, ValidationError)):
                async with conn.events(session_id="session", on_ephemeral=lambda _: None) as stream:
                    _ = [item async for item in stream]


@spec(
    given=(
        "ExtensionResource, ExtensionActionResource, and InvokeExtensionActionResult payloads "
        "matching protocol contracts across all ExtensionStatus and ExtensionReloadPolicy enums"
    ),
    when="HttpConnection decodes them",
    then="valid payloads succeed and contract drift fails validation",
)
async def test_extension_action_and_invoke_result_wire_contract_parity():
    valid_action: dict[str, object] = {
        "name": "ping",
        "description": "Check health",
        "input_schema": {"type": "object"},
    }
    valid_extension: dict[str, object] = {
        "id": "builtin.demo",
        "version": "1",
        "status": "active",
        "enabled": True,
        "config_schema": {"type": "object"},
        "defaults": {},
        "config": {},
        "reload_policy": "immediate",
        "capabilities": {"actions": [valid_action]},
    }
    valid_invoke: dict[str, object] = {
        "extension_id": "builtin.demo",
        "action": "ping",
        "result": {"ok": True},
    }
    assert set(valid_action) == ExtensionActionResource.__required_keys__
    assert ExtensionResource.__required_keys__.issubset(valid_extension)
    assert set(valid_invoke) == InvokeExtensionActionResult.__required_keys__
    responses: dict[str, object] = {
        "extensions": {"extensions": [valid_extension]},
        "invoke": valid_invoke,
    }

    async def get_extensions(_request):
        return web.json_response(responses["extensions"])

    async def post_invoke(_request):
        return web.json_response(responses["invoke"])

    app = web.Application()
    app.router.add_get("/v1/extensions", get_extensions)
    app.router.add_post("/v1/extensions/builtin.demo/actions/ping", post_invoke)

    async with TestServer(app) as server:
        conn = HttpConnection(str(server.make_url("/")), token="test")
        for status in get_args(ExtensionStatus.__value__):
            responses["extensions"] = {"extensions": [{**valid_extension, "status": status}]}
            assert (await conn.list_extensions())[0]["status"] == status
        for policy in get_args(ExtensionReloadPolicy.__value__):
            responses["extensions"] = {"extensions": [{**valid_extension, "reload_policy": policy}]}
            assert (await conn.list_extensions())[0]["reload_policy"] == policy
        assert (
            await conn.invoke_extension_action(
                extension_id="builtin.demo", action="ping", arguments={}
            )
            == valid_invoke
        )

        for bad_extension in (
            {**valid_extension, "status": "unknown"},
            {**valid_extension, "reload_policy": "unknown"},
            {**valid_extension, "extra": True},
            *(
                {
                    **valid_extension,
                    "capabilities": {
                        "actions": [
                            {key: value for key, value in valid_action.items() if key != missing}
                        ]
                    },
                }
                for missing in ExtensionActionResource.__required_keys__
            ),
        ):
            responses["extensions"] = {"extensions": [bad_extension]}
            with pytest.raises((ServiceError, ValidationError)):
                await conn.list_extensions()

        for bad_invoke in (
            {**valid_invoke, "extra": True},
            *(
                {key: value for key, value in valid_invoke.items() if key != missing}
                for missing in InvokeExtensionActionResult.__required_keys__
            ),
        ):
            responses["invoke"] = bad_invoke
            with pytest.raises((ServiceError, ValidationError)):
                await conn.invoke_extension_action(
                    extension_id="builtin.demo", action="ping", arguments={}
                )
