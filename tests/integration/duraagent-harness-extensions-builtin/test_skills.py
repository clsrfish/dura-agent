"""Builtin Skills use ordinary model input, tools, admission and durable recovery."""

import asyncio
import json
from dataclasses import asdict, replace

import httpx
import pytest
from aiohttp import ClientSession

from duraagent.harness.domain import (
    ModelToolCall,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import (
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.builtin.skills import SkillsConfig, register, skills
from duraagent.harness.extensions.builtin.telemetry import TelemetryConfig, telemetry
from duraagent.harness.runtime import (
    ModelResponse,
    SessionBindingError,
    SessionConfigurationError,
    create_runtime,
)
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from tests._support.otlp import attributes, logs, spans
from tests._support.otlp import collector as collector
from tests._support.skills import BODY, INVALID_FRONTMATTER_CASES, invalid_frontmatter

pytestmark = pytest.mark.contract
TOKEN = "test-only-service-token-not-a-credential"
RESOURCE = "RESOURCE_PRIVATE_TEXT: explain the result in one sentence.\n"


def write_skill(root, name="sample", *, body=BODY, resource=RESOURCE):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Use for local sample analysis.\n"
        "allowed-tools: shell write_file\nmetadata: {revision: '1'}\n---\n" + body,
        encoding="utf-8",
    )
    (directory / "references").mkdir()
    (directory / "references" / "note.txt").write_text(resource, encoding="utf-8")
    return directory


def response(tool=None, *, name="sample", path="references/note.txt"):
    arguments = {"name": name}
    if tool == "read_skill_resource":
        arguments["path"] = path
    return ModelResponse(
        session_id="template",
        call_id="template",
        content="done" if tool is None else "",
        tool_calls=(ModelToolCall(tool_call_id=tool, name=tool, arguments=arguments),)
        if tool
        else (),
    )


async def configured(
    store, roots, provider, *, selected=None, pin_snapshot=False, registry=None, extensions=()
):
    if registry is None:
        registry = ExtensionRegistry()
        register(registry)
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(provider.extension(), *extensions),
        extension_registry=registry,
        extension_specs=(
            ExtensionSpec(
                id="builtin.skills",
                version="1",
                config={
                    "roots": [str(root) for root in roots],
                    "selected": selected,
                    "pin_snapshot": pin_snapshot,
                },
            ),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
    )
    await runtime.initialize()
    return runtime


class SkillProvider(MockModelProvider):
    async def complete(self, model_input, *, session_id, call_id):
        completed = [event for event in model_input.events if isinstance(event, ToolResultEvent)]
        serialized = json.dumps(asdict(model_input), ensure_ascii=False, default=str)
        catalog = next(tool for tool in model_input.tools if tool.name == "load_skill")
        assert "Use for local sample analysis." not in catalog.description
        assert "Use for local sample analysis." in model_input.system_prompt
        assert BODY not in str(model_input.tools) and RESOURCE not in str(model_input.tools)
        assert BODY not in model_input.system_prompt and RESOURCE not in model_input.system_prompt
        if not completed:
            assert "SKILL_PRIVATE_INSTRUCTIONS" not in serialized
            assert "RESOURCE_PRIVATE_TEXT" not in serialized
        elif len(completed) == 1:
            assert completed[0].result["instructions"] == BODY
            assert "RESOURCE_PRIVATE_TEXT" not in serialized
            assert completed[0].result["resources"] == [
                {"path": "references/note.txt", "bytes": len(RESOURCE.encode()), "format": "utf-8"}
            ]
        else:
            assert completed[1].result == {
                "name": "sample",
                "path": "references/note.txt",
                "text": RESOURCE,
            }
        return await super().complete(model_input, session_id=session_id, call_id=call_id)


class EncodingProvider(MockModelProvider):
    def __init__(self, responses):
        super().__init__(responses)
        self.encoded_inputs = []

    async def complete(self, model_input, *, session_id, call_id):
        payload = json.loads(json.dumps(asdict(model_input), default=str))
        # Construct the real UTF-8 HTTP body without sending a network request.
        request = httpx.Request("POST", "http://127.0.0.1:1/encoding-only", json=payload)
        self.encoded_inputs.append(json.loads(request.content.decode("utf-8")))
        return await super().complete(model_input, session_id=session_id, call_id=call_id)


@pytest.mark.parametrize("case", INVALID_FRONTMATTER_CASES)
@pytest.mark.parametrize("operation", ["create", "restore"])
@pytest.mark.requirement("SKL-001", "SKL-003", "SVC-001")
async def test_invalid_decoded_frontmatter_is_rejected_over_http_before_admission(
    tmp_path, make_store, serve, case, operation
):
    """Given invalid decoded metadata, when creating or restoring, then reject before admission."""
    root = tmp_path / "collection"
    skill = write_skill(root)
    store = make_store()
    provider = EncodingProvider([])
    runtime = await configured(store, [], provider)
    if operation == "restore":
        await runtime.create_session(
            session_id="s", extension_config={"builtin.skills": {"roots": [str(root)]}}
        )
    before = await store.read_history(session_id="s")
    (skill / "SKILL.md").write_text(invalid_frontmatter(case), encoding="utf-8")
    url = await serve(runtime)
    path = "/v1/sessions"
    payload = {
        "session_id": "s",
        "model": MOCK_MODEL.name,
        "extension_config": {"builtin.skills": {"roots": [str(root)]}},
    }
    if operation == "restore":
        with pytest.raises(SessionBindingError):
            await runtime.restore(session_id="s")
        path += "/s/messages"
        payload = {"content": "must not enqueue", "input_id": "not-admitted"}
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as client,
        client.post(url + path, json=payload) as result,
    ):
        assert result.status == (400 if operation == "create" else 409)
        error = json.loads((await result.read()).decode("utf-8"))["error"]
        assert error["code"] == ("invalid_request" if operation == "create" else "binding_mismatch")
        assert error["message"].encode("utf-8")
    assert await store.read_history(session_id="s") == before
    assert provider.requests == provider.encoded_inputs == []
    if operation == "restore":
        assert await store.pending_inputs(session_id="s") == ()
        view = await runtime.inspect(session_id="s")
        assert view.history == tuple(entry.event for entry in before)


@pytest.mark.requirement("SKL-001", "SKL-002", "SVC-001")
async def test_unicode_frontmatter_survives_http_creation_and_real_provider_utf8_encoding(
    tmp_path, make_store, serve
):
    """Given valid decoded Unicode, when loading through HTTP, then encode each real model input."""
    root = tmp_path / "collection"
    skill = write_skill(root)
    (skill / "SKILL.md").write_text(
        '---\nname: sample\ndescription: "Analyse \\U0001F989"\n'
        'license: "\\u8bb8\\u53ef"\ncompatibility: "local \\U0001F989"\n'
        'allowed-tools: "read_skill_resource \\U0001F989"\n'
        'metadata: {"\\U0001F989": "\\u5206\\u6790"}\n---\n' + BODY,
        encoding="utf-8",
    )
    provider = EncodingProvider(
        [response("load_skill"), response("read_skill_resource"), response()]
    )
    runtime = await configured(make_store(), [], provider)
    url = await serve(runtime)
    async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        async with client.post(
            url + "/v1/sessions",
            json={
                "session_id": "s",
                "model": MOCK_MODEL.name,
                "extension_config": {"builtin.skills": {"roots": [str(root)]}},
            },
        ) as created:
            assert created.status == 201
        async with client.post(
            url + "/v1/sessions/s/messages",
            json={
                "content": "Load the skill and resource",
                "input_id": "unicode",
            },
        ) as admitted:
            assert admitted.status == 200
        async with asyncio.timeout(10):
            while True:
                async with client.get(url + "/v1/sessions/s/history") as result:
                    assert result.status == 200
                    history = await result.json()
                if any(
                    item["event"]["record"]["type"] == "ModelResultEvent"
                    and item["event"]["record"]["fields"]["content"] == "done"
                    for item in history
                ):
                    break
                await asyncio.sleep(0.01)
    assert len(provider.requests) == len(provider.encoded_inputs) == 3
    first, loaded, resource = provider.encoded_inputs
    assert "Analyse \U0001f989" in first["system_prompt"]
    assert "Analyse \U0001f989" not in first["tools"][0]["description"]
    assert "SKILL_PRIVATE" not in str(first) and "RESOURCE_PRIVATE" not in str(loaded)
    result = next(event["result"] for event in loaded["events"] if "result" in event)
    assert result["instructions"] == BODY and result["metadata"] == {"\U0001f989": "\u5206\u6790"}
    assert result["license"] == "\u8bb8\u53ef" and result["compatibility"] == "local \U0001f989"
    assert result["allowed-tools"] == "read_skill_resource \U0001f989"
    assert "RESOURCE_PRIVATE" in str(resource)
    assert (await runtime.inspect(session_id="s")).quiescent


@pytest.mark.requirement("SKL-001", "SKL-002", "SKL-003", "PRO-001", "RUN-003")
@pytest.mark.builtin("Agent Skills", "Skill source binding")
@pytest.mark.diagram(
    "extensions/builtin/skills.sequence:discovery",
    "extensions/builtin/skills.sequence:disclosure",
    "extensions/builtin/skills.sequence:recovery",
)
async def test_actual_prepared_input_progresses_from_catalog_to_durable_instructions_and_resource(
    tmp_path, make_store
):
    """Given a local skill, when the model calls tools, then only their results disclose content."""
    root = tmp_path / "collection"
    write_skill(root)
    provider = SkillProvider([response("load_skill"), response("read_skill_resource"), response()])
    store = make_store()
    runtime = await configured(store, [root], provider)
    await runtime.submit_message(session_id="s", content="Perform local sample analysis")
    await runtime.run(session_id="s")
    saved = await runtime.restore(session_id="s")
    results = [event for event in saved.history if isinstance(event, ToolResultEvent)]
    assert [item.result for item in results] == [
        next(
            event.result
            for event in provider.requests[1].events
            if isinstance(event, ToolResultEvent)
        ),
        {"name": "sample", "path": "references/note.txt", "text": RESOURCE},
    ]
    assert all(item.outcome == "succeeded" for item in results)
    assert "SKILL_PRIVATE_INSTRUCTIONS" not in json.dumps(saved.binding.tools[0].binding)
    assert "SKILL_PRIVATE_INSTRUCTIONS" not in json.dumps(saved.binding.extensions[0].config)
    assert len(provider.requests) == 3 and saved.quiescent
    await runtime.close()
    restarted = await configured(make_store(), [], MockModelProvider([]))
    assert (await restarted.restore(session_id="s")).history == saved.history
    await restarted.run(session_id="s")
    assert (await restarted.inspect(session_id="s")).history == saved.history
    await restarted.close()


@pytest.mark.requirement("SKL-001", "SKL-002", "EXT-001", "SES-001", "PRO-002")
@pytest.mark.builtin("Agent Skills")
async def test_scoped_roots_selection_and_tool_choices_remain_isolated(tmp_path, make_store):
    """Given global and per-Session roots, when run together, then use only accepted selections."""
    first, second = tmp_path / "first", tmp_path / "second"
    write_skill(first, "alpha", body="alpha-body", resource="alpha-resource")
    write_skill(first, "unused")
    write_skill(second, "beta", body="beta-body", resource="beta-resource")

    class PerSession(MockModelProvider):
        async def complete(self, model_input, *, session_id, call_id):
            self.requests.append((session_id, model_input))
            result = [event for event in model_input.events if isinstance(event, ToolResultEvent)]
            name = "alpha" if session_id == "first" else "beta"
            catalog = next(tool for tool in model_input.tools if tool.name == "load_skill")
            assert f'"name": "{name}"' not in catalog.description
            assert f'"name": "{name}"' in model_input.system_prompt
            assert '"name": "unused"' not in model_input.system_prompt
            other = "beta" if name == "alpha" else "alpha"
            assert f'"name": "{other}"' not in model_input.system_prompt
            if result:
                assert result[0].result["instructions"] == f"{name}-body"
            return replace(
                response(None if result else "load_skill", name=name),
                session_id=session_id,
                call_id=call_id,
            )

    provider = PerSession([])
    runtime = await configured(make_store(), [first], provider, selected=["alpha"])
    await runtime.create_session(session_id="first")
    await runtime.create_session(
        session_id="second",
        extension_config={"builtin.skills": {"roots": [str(second)], "selected": ["beta"]}},
    )
    await asyncio.gather(
        *(
            runtime.submit_message(session_id=name, content="Analyze")
            for name in ("first", "second")
        )
    )
    await asyncio.gather(*(runtime.run(session_id=name) for name in ("first", "second")))
    assert len(provider.requests) == 4
    empty = await runtime.create_session(
        session_id="none",
        extension_config={"builtin.skills": {"selected": []}},
        config=SessionChoices(model=MOCK_MODEL, tools=()),
    )
    assert empty.config.tools == ()
    all_skills = await runtime.create_session(
        session_id="all", extension_config={"builtin.skills": {"selected": None}}
    )
    assert '"name": "unused"' not in all_skills.binding.tools[0].description
    await runtime.close()
    resumed = await configured(make_store(), [second], MockModelProvider([]))
    original = await resumed.restore(session_id="first")
    requirement = next(item for item in original.binding.extensions if item.id == "builtin.skills")
    assert requirement.config == {
        "roots": [str(first)],
        "selected": ["alpha"],
        "pin_snapshot": False,
    }
    await resumed.close()


@pytest.mark.parametrize("selected_tools", [(), ("load_skill",)])
@pytest.mark.requirement("SKL-002", "EXT-007")
async def test_allowed_tools_metadata_does_not_grant_unselected_tools(
    tmp_path, make_runtime, selected_tools
):
    """Given explicit tool choices, when a model requests an excluded tool, then deny execution."""
    root = tmp_path / "collection"
    write_skill(root)
    provider = MockModelProvider(
        [response("load_skill" if not selected_tools else "read_skill_resource")]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(skills(SkillsConfig(roots=[str(root)])),),
        config=SessionChoices(model=MOCK_MODEL, tools=selected_tools),
    )
    await runtime.submit_message(session_id="s", content="Analyze")
    with pytest.raises(LookupError, match="Unavailable tool"):
        await runtime.run(session_id="s")
    assert tuple(tool.name for tool in provider.requests[0].tools) == selected_tools
    saved = await runtime.inspect(session_id="s")
    assert all(
        event.outcome == "failed" for event in saved.history if isinstance(event, ToolResultEvent)
    )
    assert "SKILL_PRIVATE_INSTRUCTIONS" not in json.dumps(
        [asdict(e) for e in saved.history], default=str
    )
    await runtime.close()


@pytest.mark.parametrize("approved", [False, True])
@pytest.mark.parametrize("tool_name", ["load_skill", "read_skill_resource"])
@pytest.mark.requirement("SKL-002", "EXT-007", "RUN-003")
@pytest.mark.builtin("Agent Skills", "Tool approval", "Inquiry tool")
async def test_skill_tools_derive_real_approval_wait_and_resume_across_restart(
    tmp_path, make_runtime, tool_name, approved
):
    """Given required approval, when awaiting inquiry and restarting, then honor only its answer."""
    root = tmp_path / "collection"
    write_skill(root)
    extensions = (skills(SkillsConfig(roots=[str(root)])), builtin(require_approval=(tool_name,)))
    provider = MockModelProvider([response(tool_name)])
    runtime, store = await make_runtime(provider, extensions=extensions)
    await runtime.submit_message(session_id="s", content="Analyze")
    await runtime.run(session_id="s")
    waiting = await runtime.restore(session_id="s")
    source = next(
        call
        for call in waiting.calls.values()
        if isinstance(call.request, ToolCallRequestEvent) and call.request.name == tool_name
    )
    inquiry = next(
        call
        for call in waiting.calls.values()
        if isinstance(call.request, ToolCallRequestEvent) and call.request.name == "inquire"
    )
    assert source.waiting and source.start is None and inquiry.start is not None
    assert not any(isinstance(event, ToolResultEvent) for event in waiting.history)
    await runtime.close()
    resumed_provider = MockModelProvider([response()])
    resumed, _ = await make_runtime(resumed_provider, store=store, extensions=extensions)
    await resumed.submit_tool_result(
        session_id="s", call_id=inquiry.request.call_id, result={"answer": approved}
    )
    await resumed.run(session_id="s")
    finished = await resumed.restore(session_id="s")
    result = next(
        event
        for event in finished.history
        if isinstance(event, ToolResultEvent) and event.call_id == source.request.call_id
    )
    assert result.outcome == ("succeeded" if approved else "failed")
    assert len(provider.requests) == len(resumed_provider.requests) == 1
    model_results = [
        event for event in resumed_provider.requests[0].events if isinstance(event, ToolResultEvent)
    ]
    assert [item.call_id for item in model_results] == [source.request.call_id]
    if approved:
        assert result.result["instructions" if tool_name == "load_skill" else "text"] == (
            BODY if tool_name == "load_skill" else RESOURCE
        )
    else:
        assert "SKILL_PRIVATE_INSTRUCTIONS" not in str(result.result)
        assert "RESOURCE_PRIVATE_TEXT" not in str(result.result)
    await resumed.close()


@pytest.mark.parametrize("fault", ["body", "resource", "removed", "replaced", "entry", "escape"])
@pytest.mark.requirement("SKL-003", "PRO-002", "SVC-001")
@pytest.mark.builtin("Skill source binding")
async def test_bound_source_changes_refuse_admission_but_keep_history_readable(
    tmp_path, make_store, fault
):
    """Given pinned sources, when bytes or provenance change, then reject before admitting input."""
    root = tmp_path / "collection"
    skill = write_skill(root)
    provider = MockModelProvider([])
    store = make_store()
    runtime = await configured(store, [root], provider, pin_snapshot=True)
    saved = await runtime.create_session(session_id="s")
    resource = skill / "references" / "note.txt"
    if fault == "body":
        (skill / "SKILL.md").write_text((skill / "SKILL.md").read_text() + "Changed")
    elif fault == "resource":
        resource.write_text("new")
    elif fault == "removed":
        resource.unlink()
    elif fault == "replaced":
        other = skill / "replacement"
        other.write_bytes(resource.read_bytes())
        other.replace(resource)
    elif fault == "entry":
        (skill / "empty-directory").mkdir()
    else:
        resource.unlink()
        resource.symlink_to(tmp_path / "outside")
    with pytest.raises(SessionBindingError):
        await runtime.submit_message(
            session_id="s", content="not admitted", event_id="not-admitted"
        )
    with pytest.raises(SessionBindingError):
        await runtime.run(session_id="s")
    assert (await runtime.inspect(session_id="s")).history == saved.history
    assert await store.pending_inputs(session_id="s") == ()
    assert provider.requests == []
    if fault != "escape":
        newer = await runtime.create_session(session_id="new")
        assert newer.binding.tools != saved.binding.tools
    await runtime.close()


@pytest.mark.requirement("SKL-003", "EXT-003")
@pytest.mark.builtin("Skill source binding")
async def test_default_skills_resume_safely_across_valid_edits_and_reject_unsafe_changes(
    tmp_path, make_store
):
    """Given unpinned skills, valid updates resume safely while unsafe sources still fail."""
    root = tmp_path / "collection"
    skill = write_skill(root)
    store = make_store()
    initial = await configured(store, [root], MockModelProvider([]))
    saved = await initial.create_session(session_id="s")
    await initial.close()

    (skill / "SKILL.md").write_text((skill / "SKILL.md").read_text() + "Updated guidance.\n")
    (skill / "references" / "note.txt").write_text("Updated resource.\n", encoding="utf-8")
    write_skill(root, "added", body="Added skill body.\n", resource="Added resource.\n")

    provider = MockModelProvider(
        [response("load_skill"), response("read_skill_resource"), response()]
    )
    resumed = await configured(store, [root], provider)
    assert (await resumed.restore(session_id="s")).history == saved.history
    await resumed.submit_message(session_id="s", content="Read updated skill")
    await resumed.run(session_id="s")
    completed = await resumed.restore(session_id="s")
    results = [event for event in completed.history if isinstance(event, ToolResultEvent)]
    assert results[0].result["instructions"].endswith("Updated guidance.\n")
    assert results[1].result["text"] == "Updated resource.\n"
    assert '"name": "added"' in provider.requests[0].system_prompt

    resource = skill / "references" / "note.txt"
    resource.unlink()
    resource.symlink_to(tmp_path / "outside")
    with pytest.raises(SessionBindingError):
        await resumed.submit_message(session_id="s", content="Must reject symlink")
    assert (await resumed.inspect(session_id="s")).history == completed.history
    await resumed.close()


@pytest.mark.requirement("SKL-003", "MOD-001")
@pytest.mark.builtin("Skill source binding")
async def test_unpinned_skills_project_catalog_reflects_mid_run_edits_and_rejects_symlink(
    tmp_path, make_runtime
):
    """Given unpinned skills, mid-run edits appear in model_input and symlinks fail before call."""
    root = tmp_path / "collection"
    root.mkdir()
    provider = MockModelProvider([response(), response(), response()])
    runtime, _ = await make_runtime(
        provider,
        extensions=(skills(SkillsConfig(roots=[str(root)])),),
        config=SessionChoices(model=MOCK_MODEL, system_prompt="Base."),
    )
    await runtime.create_session(session_id="s")
    await runtime.submit_message(session_id="s", content="First turn")
    await runtime.run(session_id="s")
    assert provider.requests[0].system_prompt == "Base."

    added = write_skill(root, "alpha")
    await runtime.submit_message(session_id="s", content="Second turn")
    await runtime.run(session_id="s")
    assert '"name": "alpha"' in provider.requests[1].system_prompt

    (added / "SKILL.md").write_text("---\nname: alpha\ndescription: Edited alpha\n---\nBody.\n")
    await runtime.submit_message(session_id="s", content="Third turn")
    await runtime.run(session_id="s")
    assert '"description": "Edited alpha"' in provider.requests[2].system_prompt

    skill_doc = added / "SKILL.md"
    skill_doc.unlink()
    skill_doc.symlink_to(tmp_path / "outside")
    await runtime.submit_message(session_id="s", content="Fourth turn")
    with pytest.raises(SessionBindingError):
        await runtime.run(session_id="s")
    assert len(provider.requests) == 3
    await runtime.close()


@pytest.mark.requirement("SKL-002", "MOD-001", "EXT-002")
@pytest.mark.builtin("Agent Skills")
async def test_skills_projector_composes_system_prompt_and_respects_tool_selection(
    tmp_path, make_runtime
):
    """Given existing system prompt or excluded load_skill, then project catalog accordingly."""
    root = tmp_path / "collection"
    write_skill(root, "alpha")
    provider = MockModelProvider([response(), response()])
    runtime, _ = await make_runtime(
        provider,
        extensions=(skills(SkillsConfig(roots=[str(root)])),),
        config=SessionChoices(model=MOCK_MODEL, system_prompt="Be concise."),
    )
    await runtime.create_session(session_id="with-skill")
    await runtime.create_session(
        session_id="no-load",
        config=SessionChoices(
            model=MOCK_MODEL, system_prompt="Be concise.", tools=("read_skill_resource",)
        ),
    )
    await runtime.submit_message(session_id="with-skill", content="Hi")
    await runtime.submit_message(session_id="no-load", content="Hi")
    await runtime.run(session_id="with-skill")
    await runtime.run(session_id="no-load")
    with_skill_input, no_load_input = provider.requests
    assert with_skill_input.system_prompt.startswith("Be concise.\n\nAvailable skills")
    assert '"name": "alpha"' in with_skill_input.system_prompt
    assert "Available skills" not in next(
        tool.description for tool in with_skill_input.tools if tool.name == "load_skill"
    )
    assert no_load_input.system_prompt == "Be concise."
    await runtime.close()


@pytest.mark.parametrize("timing", ["model", "invocation"])
@pytest.mark.requirement("SKL-003", "RUN-004")
async def test_change_after_composition_is_rechecked_before_the_actual_skill_effect(
    tmp_path, make_store, timing
):
    """Given a model mutating a source after composition, when its tool runs, then reject it."""
    root = tmp_path / "collection"
    skill = write_skill(root)

    class ChangeDuringModel(MockModelProvider):
        async def complete(self, model_input, *, session_id, call_id):
            if timing == "model":
                (skill / "references" / "note.txt").write_text("changed after run composition")
            return await super().complete(model_input, session_id=session_id, call_id=call_id)

    class _Observe:
        id = "observe"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            if timing == "invocation":
                (skill / "references" / "note.txt").write_text("changed after the guard")
            return await call_next()

    provider = ChangeDuringModel([response("load_skill")])
    runtime = await configured(
        make_store(),
        [root],
        provider,
        pin_snapshot=True,
        extensions=(
            Extension(
                id="mutate",
                version="1",
                tool_call=(_Observe(),),
            ),
        ),
    )
    await runtime.submit_message(session_id="s", content="Analyze")
    with pytest.raises(SessionBindingError):
        await runtime.run(session_id="s")
    saved = await runtime.inspect(session_id="s")
    results = [event for event in saved.history if isinstance(event, ToolResultEvent)]
    assert len(results) == 1 and results[0].outcome == "failed"
    assert "SKILL_PRIVATE_INSTRUCTIONS" not in str(results[0])
    assert len(provider.requests) == 1
    await runtime.close()


@pytest.mark.parametrize("boundary", ["staged", "completed"])
@pytest.mark.requirement("SKL-002", "SKL-003", "RUN-003", "RUN-004")
@pytest.mark.diagram("extensions/builtin/skills.sequence:recovery")
async def test_staged_and_completed_skill_results_recover_without_reloading_effects(
    tmp_path, make_runtime, make_store, store_proxy, boundary
):
    """Given an interrupted accepted read, when recovering, then reuse its bytes and effect ID."""
    root = tmp_path / "collection"
    write_skill(root)
    invocations = []

    class _Observed:
        id = "observed"
        version = "1"
        phases = ("around",)

        @property
        def binding(self):
            return {}

        async def around(self, context, call_next):
            invocations.append(context.request.name)
            return await call_next()

    extension = skills(SkillsConfig(roots=[str(root)]))
    observer = Extension(
        id="read-observer",
        version="1",
        tool_call=(_Observed(),),
    )

    class Interrupted(store_proxy):
        async def append(self, **kwargs):
            if boundary == "staged" and any(
                isinstance(event, ToolResultEvent) for event in kwargs["events"]
            ):
                raise OSError("interrupted tool result commit")
            return await super().append(**kwargs)

        async def complete_tool_call(self, **kwargs):
            result = await super().complete_tool_call(**kwargs)
            if boundary == "completed":
                raise asyncio.CancelledError
            return result

    store = make_store()
    initial = MockModelProvider([response("load_skill")])
    runtime, _ = await make_runtime(
        initial, store=Interrupted(store), extensions=(extension, observer)
    )
    await runtime.submit_message(session_id="s", content="Analyze")
    with pytest.raises(OSError if boundary == "staged" else asyncio.CancelledError):
        await runtime.run(session_id="s")
    assert invocations == ["load_skill"]
    await runtime.close()
    provider = MockModelProvider([response("read_skill_resource"), response()])
    resumed, _ = await make_runtime(provider, store=store, extensions=(extension, observer))
    await resumed.run(session_id="s")
    completed = await resumed.restore(session_id="s")
    results = [event for event in completed.history if isinstance(event, ToolResultEvent)]
    assert len(results) == 2 and results[0].result["instructions"] == BODY
    assert results[1].result["text"] == RESOURCE
    assert invocations == ["load_skill", "read_skill_resource"]
    assert len(initial.requests) == 1 and len(provider.requests) == 2
    await resumed.run(session_id="s")
    assert invocations == ["load_skill", "read_skill_resource"]
    assert len(provider.requests) == 2
    await resumed.close()


@pytest.mark.parametrize("capture", ["NO_CONTENT", "SPAN_AND_EVENT"])
@pytest.mark.requirement("SKL-002", "TEL-001", "TEL-002")
@pytest.mark.builtin("Agent Skills", "GenAI telemetry", "Content capture")
async def test_skill_telemetry_records_only_actual_reads_with_explicit_content_capture(
    tmp_path, make_runtime, collector, capture
):
    """Given skill calls, when exporting locally, then never pre-disclose document payloads."""
    requests, _ = collector
    root = tmp_path / "collection"
    skill = write_skill(root)
    (skill / "scripts").mkdir()
    (skill / "scripts" / "script.py").write_text("raise AssertionError('read only')\n")
    provider = MockModelProvider(
        [response("load_skill"), response("read_skill_resource"), response()]
    )
    runtime, _ = await make_runtime(
        provider,
        extensions=(
            skills(SkillsConfig(roots=[str(root)])),
            telemetry(TelemetryConfig(enabled=True, exporter="otlp_http", capture_content=capture)),
        ),
    )
    await runtime.submit_message(session_id="s", content="Analyze")
    assert not any(b"SKILL_PRIVATE" in data for _, _, data, _ in requests)
    await runtime.run(session_id="s")
    tool_spans = [span for span in spans(requests) if span.name.startswith("execute_tool")]
    assert [span.name for span in tool_spans] == [
        "execute_tool load_skill",
        "execute_tool read_skill_resource",
    ]
    assert all("script.py" not in span.name for span in spans(requests))
    first_model = next(span for span in spans(requests) if span.name.startswith("chat "))
    assert "SKILL_PRIVATE" not in str(first_model)
    assert "RESOURCE_PRIVATE" not in str(first_model)
    for marker in (b"SKILL_PRIVATE_INSTRUCTIONS", b"RESOURCE_PRIVATE_TEXT"):
        assert any(marker in data for _, _, data, _ in requests) == (capture != "NO_CONTENT")
    for span in tool_spans:
        assert ("gen_ai.tool.call.result" in attributes(span)) == (capture != "NO_CONTENT")
    before = len(spans(requests)), len(logs(requests))
    await runtime.inspect(session_id="s")
    await runtime.restore(session_id="s")
    assert (len(spans(requests)), len(logs(requests))) == before
    await runtime.close()


@pytest.mark.parametrize("operation", ["create", "restore"])
@pytest.mark.requirement("SKL-003", "EXT-001", "EXT-003", "SVC-001")
async def test_source_loss_in_second_typed_construction_preserves_error_category(
    tmp_path, make_store, serve, operation
):
    """Given valid configure, when resolve revalidation fails, then preserve its category."""
    root = tmp_path / "collection"
    skill = write_skill(root)

    class RemoveOnResolve(ExtensionRegistry):
        armed = False

        def resolve(self, declaration):
            if self.armed:
                (skill / "SKILL.md").unlink()
                self.armed = False
            return super().resolve(declaration)

    registry = RemoveOnResolve()
    register(registry)
    provider = MockModelProvider([])
    store = make_store()
    runtime = await configured(store, [root], provider, registry=registry)
    if operation == "restore":
        await runtime.create_session(session_id="s")
    before = await store.read_history(session_id="s")
    registry.armed = True
    url = await serve(runtime)
    path = "/v1/sessions"
    payload = {"session_id": "s", "model": "mock/vendor/model"}
    if operation == "restore":
        path += "/s/messages"
        payload = {"content": "not admitted", "input_id": "not-admitted"}
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as client,
        client.post(url + path, json=payload) as result,
    ):
        assert result.status == (400 if operation == "create" else 409)
        assert (await result.json())["error"]["code"] == (
            "invalid_request" if operation == "create" else "binding_mismatch"
        )
    assert await store.read_history(session_id="s") == before
    assert provider.requests == []
    if operation == "restore":
        assert await store.pending_inputs(session_id="s") == ()


@pytest.mark.requirement("SKL-003", "EXT-001", "SVC-001")
async def test_bad_skill_override_rejected_before_creation(tmp_path, make_store):
    """Given invalid roots or selection, when creating, then persist no Session."""
    root = tmp_path / "collection"
    write_skill(root)
    store = make_store()
    runtime = await configured(store, [root], MockModelProvider([]))
    for values in ({"roots": [str(tmp_path / "missing")]}, {"selected": ["missing"]}):
        with pytest.raises(SessionConfigurationError):
            await runtime.create_session(
                session_id="bad", extension_config={"builtin.skills": values}
            )
        assert await store.read_history(session_id="bad") == ()
    await runtime.close()
