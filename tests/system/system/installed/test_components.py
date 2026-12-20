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
from tests._support.spec import spec

pytestmark = pytest.mark.contract


@spec(
    given="installed Service, CLI, and provider entrypoints without model credentials",
    when="invoking help, passing invalid configuration, and starting a stock Service",
    then=("invalid inputs fail explicitly on stderr and the stock Service responds to CLI queries"),
)
async def test_installed_stock_entries_validate_configuration_without_model_credentials(
    installed_product, tmp_path
):
    _, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    provider = command(interpreters["host"], "dura-agent-github-copilot")
    env = process_environment(tmp_path)
    for entry in (host, cli, provider):
        assert "usage:" in (await invoke([entry, "--help"], tmp_path, env)).stdout
    cases = (
        ([host, "serve"], {**env, "DURA_AGENT_TOKEN": "short"}, "at least 32 characters"),
        (
            [host, "--extension", "invalid", "serve"],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "MODULE:REGISTER",
        ),
        ([cli, "--url", "ftp://invalid", "session", "list"], env, "http(s) url"),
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
                "--data-dir",
                str(tmp_path / "stock-store"),
                "--port",
                str(port),
                "serve",
            ],
            {**env, "DURA_AGENT_TOKEN": TOKEN},
            "installed-stock-service",
        )
        url = f"http://127.0.0.1:{port}"
        assert json.loads(await ready(service, url + "/v1/sessions", token=TOKEN)) == []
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
        service.check()


@spec(
    given="a Session created with a scoped GitHub Copilot provider configuration",
    when="the host restarts offline with changed default provider settings",
    then=(
        "the existing Session keeps its saved provider binding while new Sessions use updated "
        "defaults"
    ),
)
async def test_installed_copilot_registration_and_saved_configuration_restore_without_credentials(
    installed_product,
    tmp_path,
):
    _, interpreters = installed_product
    host = command(interpreters["host"], "dura-agent-service")
    cli = command(interpreters["client"], "dura-agent")
    env = process_environment(tmp_path, token=TOKEN)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    configuration = tmp_path / "duraagent.toml"
    configuration.write_text(
        """
[providers.copilot]
type = "github-copilot"
instances = [
  { provider_id = "work", timeout = 15.0 },
  { provider_id = "personal", timeout = 25.0 },
]
""",
        encoding="utf-8",
    )
    arguments = [
        host,
        "--data-dir",
        str(tmp_path / "provider-store"),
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
        await ready(service, url + "/v1/sessions", token=TOKEN)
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
        await ready(service, url + "/v1/sessions", token=TOKEN)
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


@spec(
    given="Sessions created with inherited, scoped, and disabled telemetry settings",
    when="sending messages and restarting the host with telemetry disabled globally",
    then=(
        "each Session exports OTLP spans using its own saved telemetry settings without leaking "
        "secrets"
    ),
)
async def test_installed_stock_telemetry_registration_exports_and_restores_scoped_settings(
    installed_product,
    tmp_path,
    collector,
):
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
        "--data-dir",
        str(tmp_path / "telemetry-store"),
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
        await ready(service, url + "/v1/sessions", token=TOKEN)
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
        await ready(service, url + "/v1/sessions", token=TOKEN)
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


@spec(
    given="Sessions bound to inherited and scoped Skills snapshots",
    when=(
        "restarting the host with new defaults, mutating skill files, or submitting invalid "
        "frontmatter"
    ),
    then=(
        "bound Sessions keep their recorded tool results, reject tampered snapshots, and reject "
        "invalid skill definitions"
    ),
)
async def test_installed_stock_skills_registration_calls_tools_and_restores_accepted_sources(
    installed_product, tmp_path
):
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
        "--data-dir",
        str(tmp_path / "skills-store"),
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
        await ready(service, url + "/v1/sessions", token=TOKEN)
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
        await ready(service, url + "/v1/sessions", token=TOKEN)
        for identity in ("inherited", "scoped"):
            assert await client("session", "history", identity) == before[identity]
        (tmp_path / "alpha" / "alpha" / "note.txt").write_text("changed")
        async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
            async with http.post(
                url + "/v1/sessions/inherited/messages",
                json={"content": "not admitted", "input_id": "not-admitted"},
            ) as result:
                assert result.status == 409
                assert (await result.json())["error"]["code"] == "binding_mismatch"
            async with http.post(
                url + "/v1/sessions",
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
                    url + "/v1/sessions",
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
                async with http.get(url + f"/v1/sessions/{case}/history") as result:
                    assert result.status == 404
                if case.startswith("length-"):
                    document = (skill / "SKILL.md").read_text()
                    (skill / "SKILL.md").write_text(document.replace("x" * 1024, "x" * 1023))
                    async with http.post(
                        url + "/v1/sessions",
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
                url + "/v1/sessions/scoped/messages",
                json={"content": "invalid decoded metadata", "input_id": "invalid-unicode"},
            ) as result:
                assert result.status == 409
                assert (await result.json())["error"]["code"] == "binding_mismatch"
        assert await client("session", "history", "inherited") == before["inherited"]
        assert await client("session", "history", "scoped") == before["scoped"]
        assert not (tmp_path / "unused-credentials").exists()
        service.check()
