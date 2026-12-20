"""Installed-client recovery across host restarts.

Independently installed CLI, browser, and Service processes recover pending
approvals, preserve session-scoped Skills, approval policies, and OTLP
telemetry settings across restarts, and keep client histories aligned without
replaying completed effects.
"""

import asyncio
import json
import os
import shutil
from contextlib import AsyncExitStack
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.parse import quote

import pytest
from aiohttp import ClientSession
from playwright.async_api import expect

from tests._support.browser import (
    TOKEN,
    choose_runtime,
    open_debug_tab,
    refresh,
    running_web,
    screenshot,
    select_model,
    select_session,
)
from tests._support.browser import browser_page as browser_page
from tests._support.distribution import wheels as wheels
from tests._support.installed_product import (
    command,
    free_port,
    invoke,
    process_environment,
    processes,
    ready,
)
from tests._support.installed_product import installed_product as installed_product
from tests._support.otlp import attributes, logs, spans
from tests._support.otlp import collector as collector
from tests._support.spec import spec

pytestmark = [pytest.mark.contract, pytest.mark.acceptance]


@spec(
    given=[
        (
            "independently installed Service, CLI, and Web processes configured with a "
            "multi-provider model catalog, pinned Skills, tool-approval gates for load_skill and "
            "read_skill_resource, and OTLP HTTP telemetry"
        ),
        (
            "two active Sessions—one inheriting global defaults with no telemetry content capture "
            "and one overriding Skill root, provider instance, and telemetry service name with "
            "content capture—paused on pending read_skill_resource approval after load_skill "
            "completes"
        ),
    ],
    when=[
        (
            "the Service and Web hosts stop, global defaults switch to new Skills, unguarded "
            "tools, and a new telemetry service name, and the hosts restart"
        ),
        (
            "duplicate message and approval receipts are replayed, pending approvals are answered "
            "via CLI and Web (including while Web observation is stopped and reconnected), new "
            "Sessions run including one against an HTTP 503 OTLP collector, invalid extension "
            "configurations are submitted, and pinned Skill files are later modified or deleted "
            "before another restart"
        ),
    ],
    then=[
        (
            "existing Sessions restore their persisted configuration, pending approval inquiries, "
            "and identical CLI, API, and Web histories without re-executing completed model or "
            "Skill calls, and duplicate receipts return created=false"
        ),
        (
            "completed Sessions export isolated OTLP traces and committed-event logs under their "
            "own service names and content-capture policies without leaking secrets, while OTLP "
            "503 errors do not block Session completion"
        ),
        (
            "new Sessions adopt the updated global defaults, invalid extension configurations "
            "return HTTP 400 without creating Sessions, and mutating or deleting pinned Skill "
            "files causes subsequent turns on pinned Sessions to fail with HTTP 409 "
            "binding_mismatch without altering history or blocking unaffected Sessions"
        ),
    ],
)
async def test_installed_combination_preserves_scoped_effects_approval_and_telemetry_on_restart(
    installed_product, tmp_path, browser_page, collector
):
    directory, interpreters = installed_product
    requests, behavior = collector
    page = browser_page
    invocations = tmp_path / "combined-invocations.jsonl"
    env = process_environment(tmp_path, token=TOKEN)
    host_env = {
        **env,
        "PYTHONPATH": str(directory),
        "OTEL_EXPORTER_OTLP_ENDPOINT": os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"],
        "OTEL_EXPORTER_OTLP_HEADERS": os.environ["OTEL_EXPORTER_OTLP_HEADERS"],
    }
    assert host_env["OTEL_EXPORTER_OTLP_ENDPOINT"].startswith("http://127.0.0.1:")
    service_port, web_port = free_port(), free_port()
    url, address = f"http://127.0.0.1:{service_port}", f"http://127.0.0.1:{web_port}"
    prefix = "/v1/sessions"
    names = {"inherited": "\u5206\u6790", "scoped": "\u5ba1\u9605", "fresh": "\u65b0\u6280\u80fd"}
    providers = {"inherited": "work/\u7814\u7a76", "scoped": "personal %", "fresh": "today"}
    selectors = {
        key: f"{quote(value, safe='')}/test%20vendor/skill%2Fmodel"
        for key, value in providers.items()
    }
    assert selectors["inherited"] == "work%2F%E7%A0%94%E7%A9%B6/test%20vendor/skill%2Fmodel"
    assert selectors["scoped"] == "personal%20%25/test%20vendor/skill%2Fmodel"
    resources = {}
    for identity, name in names.items():
        skill = tmp_path / identity / name
        (skill / "scripts").mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Combined {name} sample. \U0001f989\n"
            "allowed-tools: load_skill read_skill_resource python\n"
            f"metadata: {{'\U0001f989': '{name}'}}\n---\n"
            f"COMBINED_INSTRUCTIONS_{name}: use scripts/\u53c2\u8003.py.\n",
            encoding="utf-8",
        )
        resources[identity] = (
            "from pathlib import Path\n"
            f"Path({str(tmp_path / f'{identity}-script-executed')!r}).touch()\n"
            f"# COMBINED_RESOURCE_{name}\n"
        )
        (skill / "scripts" / "\u53c2\u8003.py").write_text(resources[identity], encoding="utf-8")
    source_hashes = {
        str(path.relative_to(tmp_path)): sha256(path.read_bytes()).hexdigest()
        for identity in names
        for path in (tmp_path / identity).rglob("*")
        if path.is_file()
    }
    configuration = tmp_path / "combined.json"

    def write_defaults(*, fresh=False):
        identity = "fresh" if fresh else "inherited"
        instances = [{"provider_id": providers[identity], "skill": names[identity]}]
        if not fresh:
            instances.insert(0, {"provider_id": providers["scoped"], "skill": names["inherited"]})
        configuration.write_text(
            json.dumps(
                {
                    "session": {"max_operations_per_run": 64},
                    "extensions": {
                        "combined-provider": {
                            "instances": instances,
                            "invocations": str(invocations),
                        },
                        "builtin": {
                            "require_approval": []
                            if fresh
                            else ["load_skill", "read_skill_resource"]
                        },
                        "builtin.skills": {
                            "roots": [str(tmp_path / identity)],
                            "selected": [names[identity]],
                            "pin_snapshot": not fresh,
                        },
                        "builtin.telemetry": {
                            "enabled": True,
                            "exporter": "otlp_http",
                            "service_name": "combined-new" if fresh else "combined-global",
                            "export_timeout": 10.0,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

    write_defaults()
    host_arguments = [
        command(interpreters["host"], "dura-agent-service"),
        "--data-dir",
        str(tmp_path / "combined-store"),
        "--port",
        str(service_port),
        "--allow-origin",
        address,
        "--config",
        str(configuration),
        "--extension",
        "host:register_combined_provider",
        "--extension",
        "duraagent.harness.extensions.builtin:register",
        "--extension",
        "duraagent.harness.extensions.builtin.skills:register",
        "--extension",
        "duraagent.harness.extensions.builtin.telemetry:register",
        "serve",
    ]

    async def cli(*arguments):
        result = await invoke(
            [command(interpreters["client"], "dura-agent"), "--url", url, *arguments],
            tmp_path,
            env,
        )
        assert result.stderr == ""
        return json.loads(result.stdout)

    def journal(identity=None):
        entries = (
            [json.loads(line) for line in invocations.read_text().splitlines()]
            if invocations.exists()
            else []
        )
        return [entry for entry in entries if identity is None or entry["session_id"] == identity]

    def records(history, kind):
        return [
            item["event"]["record"]["fields"]
            for item in history
            if item["event"]["record"]["type"] == kind
        ]

    async with (
        processes(tmp_path) as start,
        AsyncExitStack() as web_stack,
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
    ):

        async def api(method, path, *, body=None, status=200):
            async with http.request(method, url + path, json=body) as response:
                value = await response.json()
                assert response.status == status, value
                return value

        async def waiting(identity, tool):
            async with asyncio.timeout(15):
                while True:
                    state = await api("GET", f"{prefix}/{identity}")
                    guarded = [
                        call
                        for call in state["calls"]
                        if call["request"]["record"]["fields"].get("name") == tool
                    ]
                    inquiry = [
                        call
                        for call in state["calls"]
                        if call["request"]["record"]["fields"].get("name") == "inquire"
                        and call["start"] is not None
                        and call["result"] is None
                    ]
                    if guarded and inquiry and not state["pending_inputs"]:
                        assert len(guarded) == len(inquiry) == 1
                        assert guarded[0]["start"] is None and guarded[0]["result"] is None
                        origin = inquiry[0]["request"]["record"]["fields"]["origin"]["fields"]
                        assert origin["call_id"] == guarded[0]["call_id"]
                        return state, inquiry[0]["call_id"]
                    await asyncio.sleep(0.02)

        async def completed(identity, skill_identity=None):
            name = names[identity if skill_identity is None else skill_identity]
            async with asyncio.timeout(15):
                while True:
                    state = await api("GET", f"{prefix}/{identity}")
                    history = await api("GET", f"{prefix}/{identity}/history")
                    if (
                        not state["calls"]
                        and not state["pending_inputs"]
                        and any(
                            record["content"] == f"Combined {name} completed."
                            for record in records(history, "ModelResultEvent")
                        )
                    ):
                        return history
                    await asyncio.sleep(0.02)

        async def agrees_with_clients(identity):
            history = await cli("session", "history", identity)
            assert history == await api("GET", f"{prefix}/{identity}/history")
            await expect(page.locator("#selected")).to_have_text(identity)
            await expect(page.locator("#history li")).to_have_count(len(history))
            shown = [
                json.loads(text) for text in await page.locator("#history pre").all_text_contents()
            ]
            assert shown == history
            assert [item["index"] for item in history] == list(range(len(history)))
            return history

        async def answer_web(call_id):
            row = page.locator(".inquiry").filter(has_text=call_id)
            await expect(row.get_by_label("Answer", exact=True)).to_be_enabled()
            await row.get_by_role("button", name="Use boolean true", exact=True).click()
            async with page.expect_response(
                lambda response: (
                    response.request.method == "POST"
                    and f"/calls/{quote(call_id, safe='')}/receipts" in response.url
                )
            ) as sent:
                await row.get_by_role("button", name="Submit answer", exact=True).click()
            response = await sent.value
            assert response.status == 200
            receipt = await response.json()
            assert receipt["created"]
            return receipt

        async def exported(identity, history):
            deadline = monotonic() + 10
            while True:
                actual = [
                    entry
                    for entry in logs(requests)
                    if attributes(entry)["duraagent.session.id"].string_value == identity
                    and entry.event_name == "duraagent.event.committed"
                ]
                if len(actual) >= len(history):
                    return
                if monotonic() >= deadline:
                    received = {
                        attributes(entry)["duraagent.event.index"].int_value for entry in actual
                    }
                    missing = [
                        (item["index"], item["event"]["record"]["type"])
                        for item in history
                        if item["index"] not in received
                    ]
                    pytest.fail(f"Missing OTLP committed logs for {identity}: {missing}")
                await asyncio.sleep(0.01)

        service = start(host_arguments, host_env, "installed-combined-service-1")
        await ready(service, url + "/v1/sessions", token=TOKEN)
        await web_stack.enter_async_context(running_web(port=web_port))
        catalog = await cli("model", "list", "--json")
        assert {item["name"] for item in catalog} == {selectors["inherited"], selectors["scoped"]}
        assert {item["provider_type"] for item in catalog} == {"installed-combination"}
        assert all(
            item["name"]
            == selectors[
                next(key for key, value in providers.items() if value == item["provider_id"])
            ]
            for item in catalog
        )
        original = {
            "inherited": await cli(
                "session", "create", "--session-id", "inherited", "--model", selectors["inherited"]
            ),
            "scoped": await cli(
                "session",
                "create",
                "--session-id",
                "scoped",
                "--model",
                selectors["scoped"],
                "--extension-config",
                json.dumps(
                    {
                        "combined-provider": {
                            "instances": [
                                {"provider_id": providers["scoped"], "skill": names["scoped"]}
                            ]
                        },
                        "builtin.skills": {
                            "roots": [str(tmp_path / "scoped")],
                            "selected": [names["scoped"]],
                            "pin_snapshot": True,
                        },
                        "builtin.telemetry": {
                            "service_name": "combined-session",
                            "capture_content": "SPAN_AND_EVENT",
                        },
                    }
                ),
            ),
        }
        await choose_runtime(page, address, url)
        await select_session(page, "scoped")
        for identity in original:
            config = original[identity]["config"]
            assert config["model"]["name"] == selectors[identity]
            assert config["extension_config"]["builtin"]["require_approval"] == [
                "load_skill",
                "read_skill_resource",
            ]
            assert config["extension_config"]["builtin.skills"] == {
                "roots": [str(tmp_path / identity)],
                "selected": [names[identity]],
                "pin_snapshot": True,
            }
            assert config["extension_config"]["combined-provider"]["invocations"] == str(
                invocations
            )
        assert (
            original["inherited"]["config"]["extension_config"]["builtin.telemetry"][
                "capture_content"
            ]
            == "NO_CONTENT"
        )
        receipts = {}
        receipts["input-inherited"] = await cli(
            "session",
            "send",
            "inherited",
            "PRIVATE_PROMPT_inherited",
            "--event-id",
            "input-inherited",
        )
        await page.get_by_label("User message", exact=True).fill("PRIVATE_PROMPT_scoped")
        async with page.expect_response(
            lambda response: (
                response.request.method == "POST" and "/sessions/scoped/messages" in response.url
            )
        ) as sent:
            await page.get_by_role("button", name="Send message", exact=True).click()
        receipts["input-scoped"] = await (await sent.value).json()
        initial_inquiries = {}
        for identity in original:
            _, initial_inquiries[identity] = await waiting(identity, "load_skill")
            assert [entry["kind"] for entry in journal(identity)] == ["model"]
        await agrees_with_clients("scoped")
        receipts["load-scoped"] = await answer_web(initial_inquiries["scoped"])
        receipts["load-inherited"] = await cli(
            "session", "receipt", "inherited", initial_inquiries["inherited"], '{"answer":true}'
        )
        pending, inquiries, before = {}, {}, {}
        for identity in original:
            pending[identity], inquiries[identity] = await waiting(identity, "read_skill_resource")
            before[identity] = await cli("session", "history", identity)
            assert [(entry["kind"], entry.get("tool")) for entry in journal(identity)] == [
                ("model", None),
                ("tool", "load_skill"),
                ("model", None),
            ]
        assert await agrees_with_clients("scoped") == before["scoped"]
        await screenshot(page, "installed-combined-pending.png")
        recorded_before = invocations.read_bytes()
        old_pid = service.process.pid
        await service.stop()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "reconnecting")
        await web_stack.aclose()
        write_defaults(fresh=True)
        assert all(
            sha256((tmp_path / path).read_bytes()).hexdigest() == digest
            for path, digest in source_hashes.items()
        )
        service = start(host_arguments, host_env, "installed-combined-service-2")
        assert service.process.pid != old_pid
        await ready(service, url + "/v1/sessions", token=TOKEN)
        for identity in original:
            restored, inquiry = await waiting(identity, "read_skill_resource")
            assert inquiry == inquiries[identity]
            assert restored["config"] == original[identity]["config"]
            assert restored["calls"] == pending[identity]["calls"]
            assert await cli("session", "history", identity) == before[identity]
            repeated = await cli(
                "session",
                "send",
                identity,
                f"PRIVATE_PROMPT_{identity}",
                "--event-id",
                receipts[f"input-{identity}"]["event_id"],
            )
            assert repeated == {**receipts[f"input-{identity}"], "created": False}
            repeated = await cli(
                "session", "receipt", identity, initial_inquiries[identity], '{"answer":true}'
            )
            assert repeated == {**receipts[f"load-{identity}"], "created": False}
            assert await cli("session", "history", identity) == before[identity]
        assert invocations.read_bytes() == recorded_before
        await web_stack.enter_async_context(running_web(port=web_port))
        await page.reload()
        await expect(page.get_by_role("status")).to_contain_text("Disconnected")
        await expect(page.get_by_label("Service token", exact=True)).to_have_value("")
        await expect(page.locator("#history")).to_be_empty()
        assert await page.evaluate("localStorage.length + sessionStorage.length") == 0
        assert await page.context.cookies() == []
        await choose_runtime(page, address, url)
        await expect(page.locator("#input-panel")).to_have_attribute("data-mode", "new-session")
        await select_session(page, "scoped")
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        assert await agrees_with_clients("scoped") == before["scoped"]
        await open_debug_tab(page, "Protocol")
        await page.get_by_role("button", name="Stop observation", exact=True).click()
        receipts["resource-scoped"] = await cli(
            "session", "receipt", "scoped", inquiries["scoped"], '{"answer":true}'
        )
        histories = {"scoped": await completed("scoped")}
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "stopped")
        await expect(page.locator("#history li")).to_have_count(len(before["scoped"]))
        await page.get_by_role("button", name="Reconnect observation", exact=True).click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        assert await agrees_with_clients("scoped") == histories["scoped"]
        await select_session(page, "inherited")
        receipts["resource-inherited"] = await answer_web(inquiries["inherited"])
        histories["inherited"] = await completed("inherited")
        assert await agrees_with_clients("inherited") == histories["inherited"]
        await screenshot(page, "installed-combined-recovered.png")

        for identity in ("fresh", "failed-export"):
            created = await cli(
                "session", "create", "--session-id", identity, "--model", selectors["fresh"]
            )
            extensions = created["config"]["extension_config"]
            assert extensions["combined-provider"]["instances"] == [
                {"provider_id": providers["fresh"], "skill": names["fresh"]}
            ]
            assert extensions["builtin.skills"]["roots"] == [str(tmp_path / "fresh")]
            assert extensions["builtin"]["require_approval"] == []
            assert extensions["builtin.telemetry"]["service_name"] == "combined-new"
            if identity == "failed-export":
                behavior["status"] = 503
            began = monotonic()
            await cli(
                "session", "send", identity, f"PRIVATE_PROMPT_{identity}", "--event-id", identity
            )
            histories[identity] = await completed(identity, "fresh")
            await exported(identity, histories[identity])
            assert monotonic() - began < 15
            behavior["status"] = 200
            assert not any(
                event["name"] == "inquire"
                for event in records(histories[identity], "ToolCallRequestEvent")
            )
        assert "OpenTelemetry traces export rejected (HTTP 503)" in service.diagnostic()
        assert "OpenTelemetry logs export rejected (HTTP 503)" in service.diagnostic()
        assert "collector-private-error" not in service.diagnostic()
        assert [item["content"] for item in records(histories["fresh"], "ModelResultEvent")] == [
            item["content"] for item in records(histories["failed-export"], "ModelResultEvent")
        ]

        for identity, history in histories.items():
            await exported(identity, history)
            skill_identity = identity if identity in original else "fresh"
            name, provider = names[skill_identity], providers[skill_identity]
            attempts = journal(identity)
            assert [(entry["kind"], entry.get("tool")) for entry in attempts] == [
                ("model", None),
                ("tool", "load_skill"),
                ("model", None),
                ("tool", "read_skill_resource"),
                ("model", None),
            ]
            assert len({entry["call_id"] for entry in attempts}) == len(attempts) == 5
            model_attempts = [entry for entry in attempts if entry["kind"] == "model"]
            for entry in model_attempts:
                assert entry["provider_id"] == provider
                assert entry["prepared_input"]["model"]["name"] == selectors[skill_identity]
            results = [
                result["result"]["object"]
                for result in records(history, "ToolResultEvent")
                if "instructions" in result["result"].get("object", {})
                or "text" in result["result"].get("object", {})
            ]
            assert len(results) == 2
            assert results[0]["instructions"] == (
                f"COMBINED_INSTRUCTIONS_{name}: use scripts/\u53c2\u8003.py.\n"
            )
            assert results[0]["metadata"]["object"] == {"\U0001f989": name}
            assert results[0]["allowed-tools"] == "load_skill read_skill_resource python"
            assert results[1] == {
                "name": name,
                "path": "scripts/\u53c2\u8003.py",
                "text": resources[skill_identity],
            }
            model_results = records(history, "ModelResultEvent")
            assert {item["call_id"] for item in model_results} == {
                item["call_id"] for item in model_attempts
            }
            for item in model_results:
                assert item["metadata"]["fields"] == {
                    "response_id": f"response-{item['call_id']}",
                    "model": f"actual-{provider}",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            captured = identity == "scoped"
            expected_service = {"inherited": "combined-global", "scoped": "combined-session"}.get(
                identity, "combined-new"
            )
            own_spans, own_logs = [], []
            payloads = {"/v1/traces": b"", "/v1/logs": b""}
            for path, headers, data, message in requests:
                assert headers["Authorization"] == "Bearer test-only-otlp-secret"
                assert b"test-only-otlp-secret" not in data and TOKEN.encode() not in data
                bundles = message.resource_spans if path == "/v1/traces" else message.resource_logs
                for resource in bundles:
                    items = (
                        [item for scope in resource.scope_spans for item in scope.spans]
                        if path == "/v1/traces"
                        else [item for scope in resource.scope_logs for item in scope.log_records]
                    )
                    if not any(
                        attributes(item)["duraagent.session.id"].string_value == identity
                        for item in items
                    ):
                        continue
                    assert all(
                        attributes(item)["duraagent.session.id"].string_value == identity
                        for item in items
                    )
                    assert (
                        attributes(resource.resource)["service.name"].string_value
                        == expected_service
                    )
                    (own_spans if path == "/v1/traces" else own_logs).extend(items)
                    payloads[path] += resource.SerializeToString()
            roots = {span.span_id: span for span in own_spans if span.name == "invoke_agent"}
            terminals = [span for span in own_spans if span.name != "invoke_agent"]
            assert len(terminals) == 5
            assert {attributes(span)["duraagent.call.id"].string_value for span in terminals} == {
                entry["call_id"] for entry in attempts
            }
            for span in terminals:
                attrs = attributes(span)
                root = roots[span.parent_span_id]
                assert root.trace_id == span.trace_id and not root.parent_span_id
                assert attrs["gen_ai.conversation.id"].string_value == identity
                assert attrs["duraagent.call.outcome"].string_value == "succeeded"
                if span.name.startswith("chat "):
                    assert span.name == "chat skill/model"
                    assert attrs["duraagent.provider.id"].string_value == provider
                    assert attrs["gen_ai.provider.name"].string_value == "installed-combination"
                    assert attrs["duraagent.model.vendor"].string_value == "test vendor"
                    assert attrs["gen_ai.request.model"].string_value == "skill/model"
                    assert attrs["gen_ai.response.model"].string_value == f"actual-{provider}"
                    assert attrs["gen_ai.response.id"].string_value == (
                        "response-" + attrs["duraagent.call.id"].string_value
                    )
                    assert attrs["gen_ai.usage.input_tokens"].int_value == 0
                    assert attrs["gen_ai.usage.output_tokens"].int_value == 0
                    assert ("gen_ai.input.messages" in attrs) == captured
                else:
                    assert span.name in {
                        "execute_tool load_skill",
                        "execute_tool read_skill_resource",
                    }
                    assert ("gen_ai.tool.call.arguments" in attrs) == captured
                details = [
                    item
                    for item in own_logs
                    if item.event_name
                    in {
                        "gen_ai.client.inference.operation.details",
                        "duraagent.tool.invocation.details",
                    }
                    and attributes(item)["duraagent.call.id"].string_value
                    == attrs["duraagent.call.id"].string_value
                ]
                assert len(details) == 1
                assert details[0].span_id == span.span_id and details[0].trace_id == span.trace_id
                log_attrs = attributes(details[0])
                if span.name.startswith("chat "):
                    for key in (
                        "duraagent.provider.id",
                        "gen_ai.provider.name",
                        "duraagent.model.vendor",
                        "gen_ai.request.model",
                        "gen_ai.response.id",
                        "gen_ai.response.model",
                        "gen_ai.usage.input_tokens",
                        "gen_ai.usage.output_tokens",
                    ):
                        assert log_attrs[key] == attrs[key]
                    assert ("gen_ai.input.messages" in log_attrs) == captured
                else:
                    assert ("gen_ai.tool.call.arguments" in log_attrs) == captured
                    if captured:
                        for values in (attrs, log_attrs):
                            arguments = {
                                item.key: item.value.string_value
                                for item in values["gen_ai.tool.call.arguments"].kvlist_value.values
                            }
                            assert arguments == (
                                {"name": name}
                                if span.name == "execute_tool load_skill"
                                else {"name": name, "path": "scripts/\u53c2\u8003.py"}
                            )
            committed = [
                item for item in own_logs if item.event_name == "duraagent.event.committed"
            ]
            assert len(committed) == len(history)
            assert {
                (
                    attributes(item)["duraagent.event.index"].int_value,
                    attributes(item)["duraagent.event.id"].string_value,
                )
                for item in committed
            } == {
                (item["index"], item["event"]["record"]["fields"]["event_id"]) for item in history
            }
            if identity in original:
                assert {
                    attributes(item)["duraagent.call.waiting_source_id"].string_value
                    for item in committed
                    if "duraagent.call.waiting_source_id" in attributes(item)
                } == {entry["call_id"] for entry in attempts if entry["kind"] == "tool"}
            for payload in payloads.values():
                for marker in (
                    f"PRIVATE_PROMPT_{identity}",
                    f"COMBINED_INSTRUCTIONS_{name}",
                    f"COMBINED_RESOURCE_{name}",
                ):
                    assert (marker.encode() in payload) == captured
                for other in names.values():
                    if other != name:
                        assert f"COMBINED_INSTRUCTIONS_{other}".encode() not in payload
                        assert f"COMBINED_RESOURCE_{other}".encode() not in payload
            assert "test-only-otlp-secret" not in json.dumps(history)
            assert TOKEN not in json.dumps(history)
        traces_by_session = {
            identity: {
                span.trace_id
                for span in spans(requests)
                if attributes(span)["duraagent.session.id"].string_value == identity
            }
            for identity in histories
        }
        assert all(
            not traces_by_session[left] & traces_by_session[right]
            for left in histories
            for right in histories
            if left != right
        )
        stable = invocations.read_bytes(), len(requests)
        for identity, history in histories.items():
            assert await cli("session", "history", identity) == history
            assert not (await cli("session", "status", identity))["pending_inputs"]
        await refresh(page)
        assert await agrees_with_clients("inherited") == histories["inherited"]
        assert (invocations.read_bytes(), len(requests)) == stable

        session_list = await cli("session", "list", "--json")
        for index, invalid in enumerate(
            (
                {"combined-provider": {"instances": [{"provider_id": 3, "skill": names["fresh"]}]}},
                {"builtin": {"require_approval": ["inquire"]}},
                {"builtin.skills": {"selected": ["missing"]}},
                {"builtin.telemetry": {"capture_content": True}},
            )
        ):
            identity = f"invalid-{index}"
            rejected = await api(
                "POST",
                prefix,
                status=400,
                body={
                    "session_id": identity,
                    "model": selectors["fresh"],
                    "extension_config": invalid,
                },
            )
            assert rejected["error"]["code"] == "invalid_request"
            for suffix in ("", "/history"):
                missing = await api("GET", f"{prefix}/{identity}{suffix}", status=404)
                assert missing["error"]["code"] == "session_not_found"
        assert await cli("session", "list", "--json") == session_list
        assert (invocations.read_bytes(), len(requests)) == stable

        completed_logs = [item.SerializeToString() for item in logs(requests)]
        completed_spans = [
            item.SerializeToString() for item in spans(requests) if item.name != "invoke_agent"
        ]
        for identity in original:
            repeated = await cli(
                "session", "receipt", identity, inquiries[identity], '{"answer":true}'
            )
            assert repeated == {**receipts[f"resource-{identity}"], "created": False}
            assert await cli("session", "history", identity) == histories[identity]
        await service.stop()
        assert [item.SerializeToString() for item in logs(requests)] == completed_logs
        assert [
            item.SerializeToString() for item in spans(requests) if item.name != "invoke_agent"
        ] == completed_spans
        (tmp_path / "inherited" / names["inherited"] / "scripts" / "\u53c2\u8003.py").write_text(
            "changed"
        )
        (tmp_path / "scoped" / names["scoped"] / "SKILL.md").unlink()
        service = start(host_arguments, host_env, "installed-combined-service-3")
        await ready(service, url + "/v1/sessions", token=TOKEN)
        for identity in original:
            for action, body in (
                ("messages", {"content": "must not enter history", "input_id": f"bad-{identity}"}),
                ("continuations", {"input_id": f"bad-resume-{identity}"}),
            ):
                rejected = await api("POST", f"{prefix}/{identity}/{action}", body=body, status=409)
                assert rejected["error"]["code"] == "binding_mismatch"
            assert await cli("session", "history", identity) == histories[identity]
            assert not (await cli("session", "status", identity))["pending_inputs"]
        assert invocations.read_bytes() == stable[0]
        await cli("session", "create", "--session-id", "still-valid", "--model", selectors["fresh"])
        await cli(
            "session",
            "send",
            "still-valid",
            "Valid sources remain usable",
            "--event-id",
            "still-valid",
        )
        histories["still-valid"] = await completed("still-valid", "fresh")
        await exported("still-valid", histories["still-valid"])
        assert len(journal("still-valid")) == 5
        assert len(journal()) == 25
        assert len({(item["session_id"], item["call_id"]) for item in journal()}) == 25
        assert all(
            sha256((tmp_path / path).read_bytes()).hexdigest() == digest
            for path, digest in source_hashes.items()
            if path.startswith("fresh/")
        )
        assert all(not (tmp_path / f"{identity}-script-executed").exists() for identity in names)
        assert not (tmp_path / "unused-credentials").exists()
        service.check()
        evidence = {"histories": histories, "receipts": receipts, "pending": pending}
        (tmp_path / "combined-evidence.json").write_text(json.dumps(evidence, indent=2))
        otlp = tmp_path / "combined-otlp"
        otlp.mkdir()
        for index, (path, _, data, _) in enumerate(requests):
            (otlp / f"{index:03}-{path.rsplit('/', 1)[1]}.pb").write_bytes(data)
        if destination := os.environ.get("DURA_WEB_TEST_ARTIFACTS"):
            for path in (invocations, tmp_path / "combined-evidence.json"):
                shutil.copy2(path, destination)
            shutil.copytree(otlp, Path(destination) / otlp.name)


@spec(
    given=(
        "independently installed Service, CLI, and Web processes running a Session that has "
        "recorded one initial effect and is paused on a pending approval inquiry for "
        "guarded_effect"
    ),
    when=(
        "the Service restarts and the browser reconnects under <recovery> recovery, the pending "
        "approval is submitted in the browser, a duplicate approval receipt is sent via CLI, an "
        "offline continuation is sent after another restart while observation is stopped, and the "
        "Web server restarts and the browser reloads"
    ),
    then=[
        (
            "browser and CLI histories remain identical and contiguous across every restart, "
            "reconnect, and reload without persisting credentials or drafts in browser storage"
        ),
        (
            "each side-effecting tool executes exactly once, duplicate receipts return "
            "created=false, and offline continuations complete and appear upon reconnection"
        ),
    ],
)
@pytest.mark.parametrize("recovery", ["automatic", "explicit"])
async def test_installed_browser_and_cli_recover_durable_approval_across_process_restarts(
    installed_product, tmp_path, browser_page, recovery
):
    directory, interpreters = installed_product
    page = browser_page
    authorized = process_environment(tmp_path, token=TOKEN)
    service_port, web_port = free_port(), free_port()
    service_url, address = f"http://127.0.0.1:{service_port}", f"http://127.0.0.1:{web_port}"
    effects = tmp_path / "effects.jsonl"
    host_arguments = [
        str(interpreters["host"]),
        "-I",
        str(directory / "host.py"),
        "--store",
        str(tmp_path / "store"),
        "--effects",
        str(effects),
        "--port",
        str(service_port),
        "--allow-origin",
        address,
    ]

    async def cli(*arguments):
        result = await invoke(
            [command(interpreters["client"], "dura-agent"), "--url", service_url, *arguments],
            tmp_path,
            authorized,
        )
        return json.loads(result.stdout)

    async def agrees_with_cli(target_session_id: str):
        history = await cli("session", "history", target_session_id)
        await expect(page.locator("#history li")).to_have_count(len(history))
        shown = [
            json.loads(text) for text in await page.locator("#history pre").all_text_contents()
        ]
        assert shown == history
        assert [item["index"] for item in history] == list(range(len(history)))
        return history

    async with processes(tmp_path) as start, AsyncExitStack() as web_stack:
        service = start(host_arguments, authorized, f"installed-{recovery}-service-1")
        await ready(service, service_url + "/v1/sessions", token=TOKEN)
        await web_stack.enter_async_context(running_web(port=web_port))
        assert await cli("session", "list", "--json") == []
        models = await cli("model", "list", "--json")
        assert len(models) == 1
        model_label = (
            f"{models[0]['provider_id']} / {models[0]['vendor']} / {models[0]['model_id']}"
        )
        await choose_runtime(page, address, service_url)
        await select_model(page, model_label)
        await page.get_by_label("User message", exact=True).fill("Record, then request approval.")
        await page.get_by_role("button", name="Send message", exact=True).click()
        await expect(page.locator(".inquiry")).to_have_count(1, timeout=15000)
        await expect(page.locator(".inquiry").get_by_label("Answer", exact=True)).to_be_enabled()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        session_id = (
            await page.locator("#selected").get_attribute("data-session-id") or ""
        ).strip()
        before = await agrees_with_cli(session_id)
        initial_effects = effects.read_text().splitlines()
        assert len(initial_effects) == 1
        state = await cli("session", "status", session_id)
        guarded = next(
            call
            for call in state["calls"]
            if call["request"]["record"]["fields"].get("name") == "guarded_effect"
        )
        assert guarded["start"] is None and guarded["result"] is None
        inquiry_id = next(
            call["call_id"]
            for call in state["calls"]
            if call["request"]["record"]["fields"].get("name") == "inquire"
        )
        await screenshot(page, f"installed-{recovery}-pending.png")

        old_pid = service.process.pid
        await service.stop()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "reconnecting")
        if recovery == "explicit":
            await expect(page.locator("#stream-status")).to_have_attribute(
                "data-state", "error", timeout=45000
            )
        service = start(host_arguments, authorized, f"installed-{recovery}-service-2")
        assert service.process.pid != old_pid
        await ready(service, service_url + "/v1/sessions", token=TOKEN)
        if recovery == "explicit":
            receipt = await cli("session", "resume", session_id, "--event-id", "offline-resume")
            assert receipt["created"]
            await open_debug_tab(page, "Protocol")
            await page.get_by_role("button", name="Reconnect observation", exact=True).click()
        await expect(page.locator("#stream-status")).to_have_attribute(
            "data-state", "live", timeout=15000
        )
        history = await agrees_with_cli(session_id)
        assert history[: len(before)] == before
        assert effects.read_text().splitlines() == initial_effects
        row = page.locator(".inquiry")
        await expect(row).to_contain_text(inquiry_id)
        await row.get_by_role("button", name="Use boolean true", exact=True).click()
        await row.get_by_role("button", name="Submit answer", exact=True).click()
        await expect(row.locator(".answer-status")).to_contain_text("Answer accepted")
        await expect(page.locator("#history")).to_contain_text(
            "Installed work completed.", timeout=15000
        )
        completed = await agrees_with_cli(session_id)
        final_effects = effects.read_text().splitlines()
        assert final_effects[:1] == initial_effects and len(final_effects) == 2
        assert len({json.loads(line)["call_id"] for line in final_effects}) == 2
        sessions = await cli("session", "list", "--json")
        assert [item["session_id"] for item in sessions] == [session_id]
        assert sessions[0]["execution_state"] == "idle"
        assert sessions[0]["waiting_call_count"] == 0
        assert sessions[0]["pending_input_count"] == 0
        retry = await cli("session", "receipt", session_id, inquiry_id, '{"answer":true}')
        assert not retry["created"]
        assert await cli("session", "history", session_id) == completed

        await open_debug_tab(page, "Protocol")
        await page.get_by_role("button", name="Stop observation", exact=True).click()
        await service.stop()
        service = start(host_arguments, authorized, f"installed-{recovery}-service-3")
        await ready(service, service_url + "/v1/sessions", token=TOKEN)
        assert await cli("session", "history", session_id) == completed
        receipt = await cli(
            "session", "send", session_id, "Offline continuation", "--event-id", "offline"
        )
        assert receipt["created"]
        await page.get_by_role("button", name="Reconnect observation", exact=True).click()
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await expect(page.locator("#history")).to_contain_text("Offline continuation")
        async with asyncio.timeout(15):
            while True:
                state = await cli("session", "status", session_id)
                if not state["calls"] and not state["pending_inputs"]:
                    break
                await asyncio.sleep(0.05)
        final = await agrees_with_cli(session_id)
        assert final[: len(completed)] == completed and len(final) > len(completed)
        assert effects.read_text().splitlines() == final_effects
        await screenshot(page, f"installed-{recovery}-recovered.png")

        await page.get_by_label("User message", exact=True).fill("Unsent draft")
        await web_stack.aclose()
        await web_stack.enter_async_context(running_web(port=web_port))
        await page.reload()
        await expect(page.get_by_role("status")).to_contain_text("Disconnected")
        await expect(page.get_by_label("Service token", exact=True)).to_have_value("")
        await expect(page.locator("#history")).to_be_empty()
        assert await page.evaluate("localStorage.length + sessionStorage.length") == 0
        assert await page.context.cookies() == []
        await choose_runtime(page, address, service_url)
        await select_session(page, session_id)
        await expect(page.locator("#stream-status")).to_have_attribute("data-state", "live")
        await expect(page.get_by_label("User message", exact=True)).to_have_value("")
        assert await agrees_with_cli(session_id) == final
        assert effects.read_text().splitlines() == final_effects
        await screenshot(page, f"installed-{recovery}-reloaded.png")
        service.check()
