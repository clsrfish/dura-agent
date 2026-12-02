"""Installed component registration and configuration through delivered entrypoints."""

import asyncio
import json
import os

import pytest
from aiohttp import ClientSession

from tests._support.browser import TOKEN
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
from tests._support.otlp import attributes, spans
from tests._support.otlp import collector as collector
from tests._support.skills import INVALID_FRONTMATTER_CASES, invalid_frontmatter

pytestmark = pytest.mark.contract


@pytest.mark.requirement("ARC-002", "ARC-003", "ARC-004", "WEB-001", "WEB-009")
@pytest.mark.architecture("Service", "Client")
@pytest.mark.diagram("architecture/packages.component:dependencies")
async def test_installed_stock_entries_validate_configuration_without_model_credentials(
    installed_product, tmp_path
):
    """Given installed commands, when starting or misconfiguring them, then fail explicitly."""
    _, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    web = command(interpreters["client"], "dura-agent-web")
    provider = command(interpreters["host"], "dura-agent-github-copilot")
    env = process_environment(tmp_path)
    for entry in (host, cli, web, provider):
        assert "usage:" in (await invoke([entry, "--help"], tmp_path, env)).stdout
    cases = (
        ([host, "serve"], env, "at least 32 characters"),
        (
            [host, "--runtime", "invalid", "serve"],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "NAME=STORE_DIRECTORY",
        ),
        (
            [host, "--extension", "invalid", "serve"],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "MODULE:REGISTER",
        ),
        ([cli, "session", "list"], env, "token"),
        ([web, "--service-url", "http://127.0.0.1/path"], env, "origin"),
    )
    for arguments, environment, message in cases:
        result = await invoke(arguments, tmp_path, environment, expected=1)
        assert message.lower() in result.stderr.lower()
        assert result.stdout == ""
    port = free_port()
    async with processes(tmp_path) as start:
        service = start(
            [
                host,
                "--runtime",
                f"main={tmp_path / 'stock-store'}",
                "--port",
                str(port),
                "serve",
            ],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "installed-stock-service",
        )
        url = f"http://127.0.0.1:{port}"
        assert json.loads(await ready(service, url + "/v1/runtimes", token=TOKEN)) == {
            "runtimes": ["main"]
        }
        result = await invoke(
            [cli, "--url", url, "session", "list", "--json"],
            tmp_path,
            {**env, "DURA_AGENT_TOKEN": TOKEN},
        )
        assert json.loads(result.stdout) == []
        result = await invoke(
            [cli, "--url", url, "model", "list", "--json"],
            tmp_path,
            {**env, "DURA_AGENT_TOKEN": TOKEN},
        )
        assert json.loads(result.stdout) == []
        result = await invoke([web, "--port", str(port)], tmp_path, env, expected=1)
        assert "address already in use" in result.stderr.lower()
        service.check()


@pytest.mark.requirement(
    "ARC-002", "ARC-003", "ARC-004", "EXT-001", "EXT-003", "MOD-003", "PRO-002"
)
@pytest.mark.architecture("Service", "Concrete extension", "Client")
@pytest.mark.diagram("architecture/packages.component:dependencies")
async def test_installed_copilot_registration_and_saved_configuration_restore_without_credentials(
    installed_product,
    tmp_path,
):
    """Given installed providers, when hosts restart offline, then old bindings survive."""
    _, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    env = process_environment(tmp_path, token=TOKEN)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    configuration = tmp_path / "config.json"
    configuration.write_text(
        json.dumps(
            {
                "extensions": {
                    "github-copilot": {
                        "instances": [
                            {"provider_id": "work", "timeout": 15.0},
                            {"provider_id": "personal", "timeout": 25.0},
                        ]
                    }
                }
            }
        )
    )
    arguments = [
        host,
        "--runtime",
        f"main={tmp_path / 'provider-store'}",
        "--port",
        str(port),
        "--config",
        str(configuration),
        "--extension",
        "duraagent.harness.extensions.github_copilot:register",
        "serve",
    ]

    async def client(*args):
        result = await invoke([cli, "--url", url, *args], tmp_path, env)
        return json.loads(result.stdout)

    async with processes(tmp_path) as start:
        service = start(arguments, env, "installed-provider-1")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        original = await client(
            "session",
            "create",
            "--session-id",
            "saved",
            "--model",
            "work/vendor/offline",
            "--extension-config",
            json.dumps(
                {
                    "github-copilot": {
                        "instances": [
                            {"provider_id": "work", "timeout": 60.0},
                        ]
                    }
                }
            ),
        )
        assert original["config"]["extension_config"]["github-copilot"] == {
            "instances": [
                {"provider_id": "work", "timeout": 60.0},
            ]
        }
        before = await client("session", "history", "saved")
        binding = before[0]["event"]["record"]["fields"]["binding"]["fields"]
        assert binding["providers"]["tuple"][0]["fields"] == {
            "provider_id": "work",
            "provider_type": "github-copilot",
            "extension_id": "github-copilot",
        }
        await service.stop()
        configuration.write_text(
            json.dumps(
                {
                    "extensions": {
                        "github-copilot": {
                            "instances": [
                                {"provider_id": "today", "timeout": 5.0},
                            ]
                        }
                    }
                }
            )
        )
        service = start(arguments, env, "installed-provider-2")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        assert (await client("session", "resume", "saved", "--event-id", "offline-resume"))[
            "created"
        ]
        restored = await client("session", "status", "saved")
        assert restored["config"] == original["config"]
        fresh = await client(
            "session", "create", "--session-id", "new", "--model", "today/vendor/offline"
        )
        assert fresh["config"]["extension_config"]["github-copilot"] == {
            "instances": [
                {"provider_id": "today", "timeout": 5.0},
            ]
        }
        assert not (tmp_path / "unused-credentials").exists()
        service.check()


@pytest.mark.requirement("ARC-004", "TEL-001", "TEL-002", "MOD-004")
async def test_installed_stock_telemetry_registration_exports_and_restores_scoped_settings(
    installed_product,
    tmp_path,
    collector,
):
    """Given installed registrations, when execution restarts, then export with saved settings."""
    requests, _ = collector
    directory, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    env = process_environment(tmp_path, token=TOKEN)
    env["PYTHONPATH"] = str(directory)
    env["OTEL_EXPORTER_OTLP_ENDPOINT"] = os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"]
    env["OTEL_EXPORTER_OTLP_HEADERS"] = os.environ["OTEL_EXPORTER_OTLP_HEADERS"]
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    configuration = tmp_path / "telemetry.json"
    configuration.write_text(
        json.dumps(
            {
                "extensions": {
                    "builtin.telemetry": {
                        "enabled": True,
                        "exporter": "otlp_http",
                        "service_name": "global",
                    }
                }
            }
        )
    )
    arguments = [
        host,
        "--runtime",
        f"main={tmp_path / 'telemetry-store'}",
        "--port",
        str(port),
        "--config",
        str(configuration),
        "--extension",
        "host:register_telemetry_provider",
        "--extension",
        "duraagent.harness.extensions.builtin.telemetry:register",
        "serve",
    ]

    async def client(*args):
        result = await invoke([cli, "--url", url, *args], tmp_path, env)
        assert result.stderr == ""
        return json.loads(result.stdout)

    def model_spans(identity):
        return [
            span
            for span in spans(requests)
            if span.name.startswith("chat ")
            and attributes(span)["duraagent.session.id"].string_value == identity
        ]

    async def wait_spans(identity, count):
        async with asyncio.timeout(10):
            while len(model_spans(identity)) < count:
                await asyncio.sleep(0.01)

    async with processes(tmp_path) as start:
        service = start(arguments, env, "installed-telemetry-1")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        original = await client(
            "session",
            "create",
            "--session-id",
            "scoped",
            "--model",
            "installed-test/test/delivery",
            "--extension-config",
            '{"builtin.telemetry":{"service_name":"session","capture_content":"SPAN_ONLY"}}',
        )
        await client(
            "session",
            "create",
            "--session-id",
            "inherited",
            "--model",
            "installed-test/test/delivery",
        )
        await client(
            "session",
            "create",
            "--session-id",
            "disabled",
            "--model",
            "installed-test/test/delivery",
            "--extension-config",
            '{"builtin.telemetry":{"enabled":false}}',
        )
        for identity in ("scoped", "inherited", "disabled"):
            await client(
                "session", "send", identity, "installed-private-prompt", "--event-id", identity
            )
        await wait_spans("scoped", 1)
        await wait_spans("inherited", 1)
        async with asyncio.timeout(10):
            while not any(
                item["event"]["record"]["type"] == "ModelResultEvent"
                for item in await client("session", "history", "disabled")
            ):
                await asyncio.sleep(0.01)
        assert model_spans("disabled") == []
        scoped = attributes(model_spans("scoped")[0])
        inherited = attributes(model_spans("inherited")[0])
        assert "gen_ai.input.messages" in scoped and "gen_ai.input.messages" not in inherited
        assert scoped["gen_ai.usage.input_tokens"].int_value == 0
        assert scoped["gen_ai.response.model"].string_value == "actual-model"
        before = await client("session", "history", "scoped")
        assert "test-only-otlp-secret" not in json.dumps(before)
        await service.stop()
        configuration.write_text(
            json.dumps(
                {
                    "extensions": {
                        "builtin.telemetry": {
                            "enabled": False,
                            "service_name": "new",
                        }
                    }
                }
            )
        )
        service = start(arguments, env, "installed-telemetry-2")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        assert (await client("session", "status", "scoped"))["config"] == original["config"]
        await client("session", "send", "scoped", "again", "--event-id", "again")
        await wait_spans("scoped", 2)
        services = {
            attribute.value.string_value
            for path, _, _, message in requests
            if path == "/v1/traces"
            for resource in message.resource_spans
            if any(
                attributes(span)["duraagent.session.id"].string_value == "scoped"
                for scope in resource.scope_spans
                for span in scope.spans
            )
            for attribute in resource.resource.attributes
            if attribute.key == "service.name"
        }
        assert services == {"session"}
        assert not (tmp_path / "unused-credentials").exists()
        service.check()


@pytest.mark.requirement("ARC-004", "SKL-001", "SKL-002", "SKL-003", "PRO-002")
@pytest.mark.builtin("Agent Skills", "Skill source binding")
@pytest.mark.diagram("extensions/builtin/skills.sequence:discovery")
async def test_installed_stock_skills_registration_calls_tools_and_restores_accepted_sources(
    installed_product, tmp_path
):
    """Given installed Skills, when stock hosts restart, then retain bound tool results."""
    directory, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    env = process_environment(tmp_path, token=TOKEN)
    env["PYTHONPATH"] = str(directory)
    for name in ("alpha", "beta"):
        skill = tmp_path / name / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f'---\nname: {name}\ndescription: "Installed {name} sample. \\U0001F989"\n'
            'license: "\\u8bb8\\u53ef"\ncompatibility: "local \\U0001F989"\n'
            'allowed-tools: "read_skill_resource \\U0001F989"\n'
            'metadata: {"\\U0001F989": "\\u5206\\u6790"}\n---\n'
            f"installed-body-{name}\n"
        )
        (skill / "note.txt").write_text(f"installed-resource-{name}\n")
    configuration = tmp_path / "skills.json"
    configuration.write_text(
        json.dumps(
            {
                "extensions": {
                    "builtin.skills": {
                        "roots": ["alpha"],
                        "selected": ["alpha"],
                        "pin_snapshot": True,
                    }
                }
            }
        )
    )
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    arguments = [
        host,
        "--runtime",
        f"main={tmp_path / 'skills-store'}",
        "--port",
        str(port),
        "--config",
        str(configuration),
        "--extension",
        "host:register_skills_provider",
        "--extension",
        "duraagent.harness.extensions.builtin.skills:register",
        "serve",
    ]

    async def client(*args):
        result = await invoke([cli, "--url", url, *args], tmp_path, env)
        assert result.stderr == ""
        return json.loads(result.stdout)

    async def completed(identity):
        async with asyncio.timeout(15):
            while True:
                history = await client("session", "history", identity)
                if any(
                    item["event"]["record"]["type"] == "ModelResultEvent"
                    and item["event"]["record"]["fields"]["content"]
                    == "Installed skills completed."
                    for item in history
                ):
                    return history
                await asyncio.sleep(0.02)

    async with processes(tmp_path) as start:
        service = start(arguments, env, "installed-skills-1")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        await client(
            "session",
            "create",
            "--session-id",
            "inherited",
            "--model",
            "installed-test/test/delivery",
        )
        await client(
            "session",
            "create",
            "--session-id",
            "scoped",
            "--model",
            "installed-test/test/delivery",
            "--extension-config",
            json.dumps(
                {"builtin.skills": {"roots": [str(tmp_path / "beta")], "selected": ["beta"]}}
            ),
        )
        for identity in ("inherited", "scoped"):
            await client(
                "session", "send", identity, "Use the installed skill", "--event-id", identity
            )
        before = {identity: await completed(identity) for identity in ("inherited", "scoped")}
        for identity, name in (("inherited", "alpha"), ("scoped", "beta")):
            results = [
                item["event"]["record"]["fields"]["result"]["object"]
                for item in before[identity]
                if item["event"]["record"]["type"] == "ToolResultEvent"
            ]
            assert len(results) == 2
            assert results[0]["instructions"] == f"installed-body-{name}\n"
            assert results[0]["description"] == f"Installed {name} sample. \U0001f989"
            assert results[0]["metadata"]["object"] == {"\U0001f989": "\u5206\u6790"}
            assert results[0]["license"] == "\u8bb8\u53ef"
            assert results[0]["compatibility"] == "local \U0001f989"
            assert results[0]["allowed-tools"] == "read_skill_resource \U0001f989"
            assert results[1]["text"] == f"installed-resource-{name}\n"
        await service.stop()
        configuration.write_text(
            json.dumps(
                {"extensions": {"builtin.skills": {"roots": ["beta"], "selected": ["beta"]}}}
            )
        )
        service = start(arguments, env, "installed-skills-2")
        await ready(service, url + "/v1/runtimes", token=TOKEN)
        for identity in ("inherited", "scoped"):
            assert await client("session", "history", identity) == before[identity]
        (tmp_path / "alpha" / "alpha" / "note.txt").write_text("changed")
        async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
            async with http.post(
                url + "/v1/runtimes/main/sessions/inherited/messages",
                json={"content": "not admitted", "input_id": "not-admitted"},
            ) as result:
                assert result.status == 409
                assert (await result.json())["error"]["code"] == "binding_mismatch"
            async with http.post(
                url + "/v1/runtimes/main/sessions",
                json={
                    "session_id": "bad",
                    "model": "installed-test/test/delivery",
                    "extension_config": {"builtin.skills": {"selected": ["missing"]}},
                },
            ) as result:
                assert result.status == 400
                assert (await result.json())["error"]["code"] == "invalid_request"
            for case in INVALID_FRONTMATTER_CASES:
                root = tmp_path / case
                skill = root / "sample"
                skill.mkdir(parents=True)
                (skill / "SKILL.md").write_text(invalid_frontmatter(case), encoding="utf-8")
                async with http.post(
                    url + "/v1/runtimes/main/sessions",
                    json={
                        "session_id": case,
                        "model": "installed-test/test/delivery",
                        "extension_config": {
                            "builtin.skills": {"roots": [str(root)], "selected": ["sample"]}
                        },
                    },
                ) as result:
                    assert result.status == 400, case
                    error = json.loads((await result.read()).decode("utf-8"))["error"]
                    assert error["code"] == "invalid_request"
                    assert error["message"].encode("utf-8")
                async with http.get(url + f"/v1/runtimes/main/sessions/{case}/history") as result:
                    assert result.status == 404
                if case.startswith("length-"):
                    document = (skill / "SKILL.md").read_text()
                    (skill / "SKILL.md").write_text(document.replace("x" * 1024, "x" * 1023))
                    async with http.post(
                        url + "/v1/runtimes/main/sessions",
                        json={
                            "session_id": f"valid-{case}",
                            "model": "installed-test/test/delivery",
                            "extension_config": {
                                "builtin.skills": {"roots": [str(root)], "selected": ["sample"]}
                            },
                        },
                    ) as result:
                        assert result.status == 201, case
            document = tmp_path / "beta" / "beta" / "SKILL.md"
            document.write_text(document.read_text().replace("\\u5206\\u6790", "\\uD800"))
            async with http.post(
                url + "/v1/runtimes/main/sessions/scoped/messages",
                json={"content": "invalid decoded metadata", "input_id": "invalid-unicode"},
            ) as result:
                assert result.status == 409
                assert (await result.json())["error"]["code"] == "binding_mismatch"
        assert await client("session", "history", "inherited") == before["inherited"]
        assert await client("session", "history", "scoped") == before["scoped"]
        assert not (tmp_path / "unused-credentials").exists()
        service.check()
