"""Scoped settings exercise execution, persistence and public creation inputs."""

import asyncio
import json
from dataclasses import asdict, dataclass, field

import pytest
from aiohttp import ClientSession

from duraagent.clients import cli
from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import ModelResultEvent, ModelSettings, ModelToolCall, SessionChoices
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolDefinition,
)
from duraagent.harness.extensions.builtin import register as register_builtin
from duraagent.harness.runtime import (
    ModelResponse,
    SessionBindingError,
    SessionConfigurationError,
    create_runtime,
)
from duraagent.harness.testing import MOCK_MODEL, MockModelProvider
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.protocol import RequestError

pytestmark = pytest.mark.contract
TOKEN = "test-only-service-token-not-a-credential"


@dataclass(frozen=True)
class Nested:
    first: int = 1
    second: int = 2


@dataclass(frozen=True)
class Settings:
    limit: int = 3
    label: str = "default"
    tags: list[str] = field(default_factory=lambda: ["default"])
    options: dict[str, int] = field(default_factory=lambda: {"first": 1, "second": 2})
    nested: Nested = field(default_factory=Nested)
    optional: str | None = "default"

    def __post_init__(self):
        if self.limit <= 0:
            raise ValueError("limit must be positive")


def registry(*, settings_type=Settings, version="1", observed=None, builds=None):
    result = ExtensionRegistry()

    def factory(settings):
        if builds is not None:
            builds.append(asdict(settings))

        class _Answer:
            id = "answer"
            version = "1"
            phases = ("around",)

            @property
            def binding(self):
                return {}

            async def around(self, context, call_next):
                await asyncio.sleep(0)
                return ModelResponse(
                    session_id=context.request.session_id,
                    call_id=context.request.call_id,
                    content=json.dumps(asdict(settings), sort_keys=True),
                )

        async def observe(entry, call_next):
            observed.append((entry.event.session_id, settings.label))
            return await call_next(entry)

        return Extension(
            id="configured",
            version=version,
            model_call=(_Answer(),) if observed is None else (),
            event_commit=(observe,) if observed is not None else (),
        )

    result.register("configured", version, settings_type, factory)
    return result


async def configured(store, *, values=None, selected=None, defaults=None, version="1"):
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extension_registry=registry() if selected is None else selected,
        extension_specs=(ExtensionSpec(id="configured", version=version, config=values or {}),),
        default_session_config=defaults,
    )
    await runtime.initialize()
    return runtime


async def answer(runtime, identity):
    await runtime.submit_message(session_id=identity, content="Show accepted configuration")
    await runtime.run(session_id=identity)
    session = await runtime.restore(session_id=identity)
    return json.loads(
        next(
            event.content
            for event in reversed(session.history)
            if isinstance(event, ModelResultEvent)
        )
    )


@pytest.mark.requirement("SES-001", "PRO-002", "EXT-001", "EXT-003")
async def test_global_session_overrides_isolate_concurrent_execution_and_replace_fields(make_store):
    """Given global values and overrides, when Sessions run together, then each uses its own."""
    values = {
        "limit": 7,
        "label": "global",
        "tags": ["global", "keep"],
        "options": {"first": 10, "second": 20},
        "nested": {"first": 10, "second": 20},
    }
    runtime = await configured(make_store(), values=values)
    overrides = {
        "configured": {
            "limit": 9,
            "label": "",
            "tags": [],
            "options": {"second": 99},
            "nested": {"second": 99},
            "optional": None,
        },
    }
    original = await runtime.create_session(session_id="global")
    overridden = await runtime.create_session(session_id="override", extension_config=overrides)
    values["tags"].append("mutated")
    overrides["configured"]["nested"]["second"] = 0
    overridden.binding.extensions[0].config["tags"].append("mutated")
    first, second = await asyncio.gather(answer(runtime, "global"), answer(runtime, "override"))
    assert first == {
        "limit": 7,
        "label": "global",
        "tags": ["global", "keep"],
        "options": {"first": 10, "second": 20},
        "nested": {"first": 10, "second": 20},
        "optional": "default",
    }
    assert second == {
        "limit": 9,
        "label": "",
        "tags": [],
        "options": {"second": 99},
        "nested": {"first": 1, "second": 99},
        "optional": None,
    }
    assert original.binding.extensions[0].config == first
    assert not runtime.composition.providers


@pytest.mark.requirement("SES-001", "PRO-002", "EXT-001", "EXT-003")
async def test_runtime_reconstruction_uses_accepted_settings_not_new_global_or_schema_defaults(
    make_store,
):
    """Given saved settings, when globals and schema defaults change, then old work keeps them."""
    store = make_store()
    runtime = await configured(store, values={"limit": 7})
    original = await runtime.create_session(
        session_id="old",
        extension_config={"configured": {"label": "accepted"}},
    )
    await runtime.close()

    @dataclass(frozen=True)
    class NewDefaults(Settings):
        limit: int = 99
        optional: str | None = "changed"

    resumed = await configured(
        make_store(),
        values={"label": "new"},
        selected=registry(settings_type=NewDefaults),
    )
    assert (await resumed.restore(session_id="old")).history == original.history
    assert await answer(resumed, "old") == original.binding.extensions[0].config
    new = await resumed.create_session(session_id="new")
    assert new.binding.extensions[0].config["limit"] == 99
    assert (await answer(resumed, "new"))["optional"] == "changed"


@pytest.mark.parametrize("fault", ["missing", "version", "required-field", "points"])
@pytest.mark.requirement("PRO-002", "EXT-003")
async def test_required_extension_incompatibility_fails_before_admission_or_effect(
    make_store, fault
):
    """Given incompatible required behavior, when restored, then no input or effect is accepted."""
    store = make_store()
    original = await configured(store)
    session = await original.create_session(session_id="saved")
    if fault == "missing":
        resumed = create_runtime(
            store=store,
            tool_executions=store,
        )
    else:

        @dataclass(frozen=True)
        class Required(Settings):
            added: str = field(kw_only=True)

        resumed = await configured(
            store,
            selected=registry(
                version="2" if fault == "version" else "1",
                settings_type=Required if fault == "required-field" else Settings,
                observed=[] if fault == "points" else None,
            ),
            version="2" if fault == "version" else "1",
            values={"added": "today"} if fault == "required-field" else {},
        )
    with pytest.raises(SessionBindingError):
        await resumed.submit_message(session_id="saved", content="Must not enter history")
    with pytest.raises(SessionBindingError):
        await resumed.run(session_id="saved")
    assert (await resumed.inspect(session_id="saved")).history == session.history
    assert not resumed.composition.providers


@pytest.mark.parametrize("fault", ["missing", "version", "required-field"])
@pytest.mark.parametrize("leading_observer", [False, True])
@pytest.mark.requirement("EXT-001", "EXT-003", "PRO-002")
async def test_restore_validates_all_required_declarations_before_any_factory(
    make_store, fault, leading_observer
):
    """Given a later invalid requirement, when restoring, then no earlier factory runs."""
    builds = []

    async def forward(context, call_next):
        return await call_next(context)

    def selected(second_type=Settings, second_version="1"):
        result = ExtensionRegistry()
        for identity, settings_type, version in (
            ("first", Settings, "1"),
            ("second", second_type, second_version),
        ):

            def build(settings, identity=identity, version=version):
                builds.append(identity)
                if identity == "first" and leading_observer:
                    return Extension(id=identity, version=version, event_commit=(forward,))
                return Extension(id=identity, version=version, run=(forward,))

            result.register(identity, version, settings_type, build)
        return result

    store = make_store()
    first = ExtensionSpec(id="first", version="1")
    original = create_runtime(
        store=store,
        tool_executions=store,
        extension_registry=selected(),
        extension_specs=(first, ExtensionSpec(id="second", version="1")),
    )
    await original.initialize()
    saved = await original.create_session(session_id="saved")
    await original.close()

    @dataclass(frozen=True)
    class Required(Settings):
        added: str = field(kw_only=True)

    version = "2" if fault == "version" else "1"
    resumed = create_runtime(
        store=store,
        tool_executions=store,
        extension_registry=selected(Required if fault == "required-field" else Settings, version),
        extension_specs=(first,)
        if fault == "missing"
        else (
            first,
            ExtensionSpec(
                id="second",
                version=version,
                config={"added": "today"} if fault == "required-field" else {},
            ),
        ),
    )
    builds.clear()
    try:
        with pytest.raises(SessionBindingError):
            await resumed.restore(session_id="saved")
        with pytest.raises(SessionBindingError):
            await resumed.submit_message(session_id="saved", content="Do not admit")
        assert builds == []
        assert (await resumed.inspect(session_id="saved")).history == saved.history
        assert not resumed.composition.providers
    finally:
        await resumed.close()


@pytest.mark.parametrize("operation", ["create", "restore"])
@pytest.mark.parametrize("error_type", [ValueError, LookupError, TypeError, RuntimeError])
@pytest.mark.requirement("EXT-001", "EXT-003", "SVC-001")
async def test_factory_fault_is_an_internal_failure_not_a_configuration_rejection(
    make_store, serve, caplog, operation, error_type
):
    """Given valid settings and a faulty factory, when requested, then preserve the host fault."""
    failing = False
    failure = error_type("host factory implementation failure")
    selected = ExtensionRegistry()

    async def forward(context, call_next):
        return await call_next(context)

    def build(settings):
        if failing and settings.label == "explode":
            raise failure
        return Extension(id="configured", version="1", run=(forward,))

    selected.register("configured", "1", Settings, build)
    store = make_store()
    runtime = await configured(store, selected=selected)
    overrides = {"configured": {"label": "explode", "optional": "configuration-value-not-for-logs"}}
    if operation == "restore":
        await runtime.create_session(session_id="saved", extension_config=overrides)
    before = await store.read_history(session_id="saved")
    failing = True
    url = await serve(runtime)
    path = "/v1/sessions"
    payload = {"session_id": "saved", "model": "chosen", "extension_config": overrides}
    if operation == "restore":
        path += "/saved/messages"
        payload = {"content": "Do not admit", "input_id": "not-admitted"}
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as client,
        client.post(url + path, json=payload) as response,
    ):
        assert response.status == 500
        assert await response.json() == {
            "error": {"code": "internal_error", "message": "Internal service failure"}
        }
    assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)
    assert "host factory implementation failure" in caplog.text
    assert "configuration-value-not-for-logs" not in caplog.text and TOKEN not in caplog.text
    assert await store.read_history(session_id="saved") == before
    assert not runtime.composition.providers


@pytest.mark.parametrize("error_type", [ValueError, LookupError, TypeError, RuntimeError])
@pytest.mark.requirement("EXT-003", "EXT-006")
async def test_optional_factory_fault_retains_its_diagnostic_without_blocking_recovery(
    make_store, caplog, error_type
):
    """Given an optional factory fault, when restoring, then diagnose the cause and continue."""
    failing = False
    failure = error_type("observer backend initialization defect")
    selected = ExtensionRegistry()

    async def forward(context, call_next):
        return await call_next(context)

    def build(settings):
        if failing and settings.label == "saved":
            raise failure
        return Extension(id="configured", version="1", event_commit=(forward,))

    selected.register("configured", "1", Settings, build)
    store = make_store()
    original = await configured(
        store,
        selected=selected,
        values={"label": "saved", "optional": "configuration-value-not-for-logs"},
    )
    saved = await original.create_session(session_id="saved")
    await original.close()
    failing = True
    resumed = await configured(store, selected=selected)
    caplog.clear()
    try:
        assert (await resumed.restore(session_id="saved")).history == saved.history
        assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)
        assert "observer backend initialization defect" in caplog.text
        assert "incompatible optional extension" not in caplog.text
        assert "configuration-value-not-for-logs" not in caplog.text
        assert not resumed.composition.providers
    finally:
        await resumed.close()


@pytest.mark.requirement("EXT-001", "EXT-003", "EXT-006")
async def test_optional_second_typed_validation_failure_is_diagnosed_as_configuration(
    make_store, caplog
):
    """Given optional revalidation failure, when restoring, then skip only that observer."""
    in_resolve = failing = False
    built = []

    @dataclass(frozen=True)
    class Dependency(Settings):
        def __post_init__(self):
            super().__post_init__()
            if in_resolve and failing:
                raise ValueError("observer dependency is unavailable")

    class Registry(ExtensionRegistry):
        def resolve(self, declaration):
            nonlocal in_resolve
            in_resolve = True
            try:
                return super().resolve(declaration)
            finally:
                in_resolve = False

    async def forward(entry, call_next):
        return await call_next(entry)

    def factory(settings):
        built.append(settings)
        return Extension(id="configured", version="1", event_commit=(forward,))

    selected = Registry()
    selected.register("configured", "1", Dependency, factory)
    runtime = await configured(make_store(), selected=selected)
    saved = await runtime.create_session(session_id="saved")
    built.clear()
    caplog.clear()
    failing = True
    try:
        assert (await runtime.restore(session_id="saved")).history == saved.history
        assert "Skipping incompatible optional extension configured" in caplog.text
        assert "Failed to construct" not in caplog.text
        assert built == []
    finally:
        await runtime.close()


@pytest.mark.parametrize("operation", ["create", "restore"])
@pytest.mark.requirement("EXT-002", "EXT-003", "SVC-001")
async def test_saved_capability_collision_is_an_explicit_binding_mismatch(
    make_store, serve, operation
):
    """Given colliding saved/current tools, when admitting input, then reject before admission."""

    @dataclass(frozen=True)
    class Arguments:
        pass

    def tools(identity, name):
        return Extension(
            id=identity,
            version="1",
            tools=(BoundTool(definition=ToolDefinition(name=name), arguments_type=Arguments),),
        )

    selected = ExtensionRegistry()
    selected.register(
        "configured", "1", Settings, lambda settings: tools("configured", settings.label)
    )
    store = make_store()
    original = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(tools("static", "old-static"),),
        extension_registry=selected,
        extension_specs=(
            ExtensionSpec(id="configured", version="1", config={"label": "old-dynamic"}),
        ),
    )
    await original.initialize()
    if operation == "restore":
        await original.create_session(session_id="saved")
    await original.close()
    resumed = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(tools("static", "old-dynamic"),),
        extension_registry=selected,
        extension_specs=(
            ExtensionSpec(id="configured", version="1", config={"label": "new-dynamic"}),
        ),
    )
    before = await store.read_history(session_id="saved")
    url = await serve(resumed)
    path = "/v1/sessions"
    payload = {
        "session_id": "saved",
        "model": "chosen",
        "extension_config": {"configured": {"label": "old-dynamic"}},
    }
    if operation == "restore":
        path += "/saved/messages"
        payload = {"content": "Do not admit", "input_id": "not-admitted"}
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as client,
        client.post(url + path, json=payload) as response,
    ):
        assert response.status == (409 if operation == "restore" else 400)
        assert (await response.json())["error"]["code"] == (
            "binding_mismatch" if operation == "restore" else "invalid_request"
        )
        if operation == "restore":
            with pytest.raises(SessionBindingError) as caught:
                await resumed.restore(session_id="saved")
            assert isinstance(caught.value.__cause__, ValueError)
            assert "Duplicate tool names" in str(caught.value.__cause__)
            async with client.get(url + "/v1/sessions/saved") as inspected:
                assert inspected.status == 200
            async with client.get(url + "/v1/sessions/saved/history") as history:
                assert history.status == 200
    assert await store.read_history(session_id="saved") == before
    assert not resumed.composition.providers


@pytest.mark.parametrize(
    "overrides",
    [
        {"unknown": {}},
        {"configured": None},
        {"configured": {"unknown": "test-secret-not-a-credential"}},
        {"configured": {"limit": True}},
        {"configured": {"limit": 0}},
        {"configured": {"nested": {"first": False}}},
        {"configured": {"tags": [1]}},
        {"configured": {"limit": float("inf")}},
    ],
)
@pytest.mark.requirement("EXT-001", "SES-001")
async def test_invalid_session_overrides_never_create_a_session_or_build_effects(
    make_store,
    overrides,
    caplog,
):
    """Given invalid Session overrides, when submitted, then reject without admission."""
    built = []
    store = make_store()
    runtime = await configured(store, selected=registry(builds=built))
    built.clear()
    with pytest.raises(SessionConfigurationError):
        await runtime.create_session(session_id="rejected", extension_config=overrides)
    assert await store.list_sessions() == () and built == []
    assert "test-secret-not-a-credential" not in caplog.text


@pytest.mark.requirement("EXT-003", "EXT-006")
async def test_observer_settings_restore_but_missing_or_incompatible_observation_is_optional(
    make_store,
    caplog,
):
    """Given optional observation, when availability changes, then execution can still restore."""
    store = make_store()
    observed = []
    runtime = await configured(store, selected=registry(observed=observed), values={"label": "old"})
    old = await runtime.create_session(session_id="old")
    assert not old.binding.extensions[0].required
    assert observed == [("old", "old")]
    resumed = await configured(
        store,
        selected=registry(observed=observed),
        values={"label": "new"},
    )
    await resumed.submit_message(session_id="old", content="Observation uses accepted config")
    assert observed == [("old", "old"), ("old", "old")]
    absent = create_runtime(
        store=store,
        tool_executions=store,
    )
    assert (await absent.restore(session_id="old")).binding == old.binding

    @dataclass(frozen=True)
    class Changed:
        replacement: bool = True

    incompatible = await configured(
        store,
        selected=registry(settings_type=Changed, observed=observed),
    )
    assert (await incompatible.restore(session_id="old")).binding == old.binding
    assert "Skipping incompatible optional extension configured" in caplog.text


@pytest.mark.requirement("EXT-001", "EXT-007", "PRO-002")
async def test_builtin_approval_configuration_changes_actual_session_effects(make_store):
    """Given different approval settings, when a tool runs, then only the guarded Session waits."""

    @dataclass(frozen=True)
    class Arguments:
        pass

    effects = []

    async def effect(arguments, context):
        effects.append(context.session_id)
        return "done"

    selected = ExtensionRegistry()
    register_builtin(selected)
    store = make_store()
    proposal = ModelResponse(
        session_id="template",
        call_id="template",
        content="",
        tool_calls=(ModelToolCall(tool_call_id="tool", name="effect", arguments={}),),
    )
    provider = MockModelProvider(
        [
            proposal,
            proposal,
            ModelResponse(session_id="template", call_id="template", content="done"),
        ]
    )
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            Extension(
                id="effect",
                version="1",
                tools=(
                    BoundTool(
                        definition=ToolDefinition(name="effect"),
                        arguments_type=Arguments,
                        handler=effect,
                    ),
                ),
            ),
            provider.extension(),
        ),
        default_session_config=SessionChoices(model=MOCK_MODEL),
        extension_registry=selected,
        extension_specs=(
            ExtensionSpec(
                id="builtin",
                version="1",
                config={"require_approval": ["effect"]},
            ),
        ),
    )
    await runtime.initialize()
    await runtime.create_session(session_id="guarded")
    await runtime.create_session(
        session_id="unguarded",
        extension_config={"builtin": {"require_approval": []}},
    )
    for identity in ("guarded", "unguarded"):
        await runtime.submit_message(session_id=identity, content="Run the tool")
        await runtime.run(session_id=identity)
    guarded = await runtime.restore(session_id="guarded")
    inquiry = next(
        call
        for call in guarded.calls.values()
        if call.request.kind == "tool" and call.request.name == "inquire"
    )
    assert inquiry.status == "executing" and effects == ["unguarded"]
    assert (await runtime.restore(session_id="unguarded")).quiescent
    await runtime.close()


@pytest.mark.parametrize("entrypoint", ["service", "http", "cli"])
@pytest.mark.requirement("SVC-001", "EXT-001", "SES-001", "PRO-002")
async def test_public_creation_inherits_omitted_globals_and_preserves_explicit_empty_values(
    make_store,
    serve,
    entrypoint,
    capsys,
):
    """Given global settings, when using public inputs, then absence means inheritance."""
    store = make_store()
    selected = ExtensionRegistry()
    register_builtin(selected)
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extension_registry=selected,
        extension_specs=(
            ExtensionSpec(id="builtin", version="1", config={"require_approval": ["add"]}),
        ),
        default_session_config=SessionChoices(
            system_prompt="global instructions",
            max_operations_per_run=7,
            model=ModelSettings(reasoning_effort="high", context_window_tokens=4096),
            tools=("inquire",),
        ),
    )
    await runtime.initialize()
    url = await serve(runtime)
    connection = HttpConnection(url, token=TOKEN)
    options = {
        "reasoning_effort": None,
        "context_window_tokens": None,
        "max_operations_per_run": 2,
        "tools": [],
        "extension_config": {"builtin": {"require_approval": []}},
    }
    for identity, overrides in (("inherit", {}), ("override", options)):
        if entrypoint == "service":
            await RuntimeEndpoint(runtime).create(session_id=identity, model="chosen", **overrides)
        elif entrypoint == "http":
            await connection.create(session_id=identity, model="chosen", **overrides)
        else:
            arguments = ["session", "create", "--session-id", identity, "--model", "chosen"]
            for key, value in overrides.items():
                argument = value if isinstance(value, str) else json.dumps(value)
                arguments.extend(["--" + key.replace("_", "-"), argument])
            assert await cli.execute(cli.parser().parse_args(arguments), connection) == 0
    inherited = (await connection.status(session_id="inherit"))["config"]
    assert inherited["system_prompt"] == "global instructions"
    assert inherited["max_operations_per_run"] == 7 and inherited["tools"] == ["inquire"]
    assert inherited["model"]["reasoning_effort"] == "high"
    assert inherited["model"]["context_window_tokens"] == 4096
    assert inherited["extension_config"] == {
        "builtin": {"require_approval": ["add"], "default_action": "allow", "rules": []}
    }
    explicit = (await connection.status(session_id="override"))["config"]
    assert explicit["system_prompt"] == "global instructions" and explicit["tools"] == []
    assert explicit["model"]["reasoning_effort"] is None
    assert explicit["model"]["context_window_tokens"] is None
    assert explicit["max_operations_per_run"] == 2
    assert explicit["extension_config"] == {
        "builtin": {"require_approval": [], "default_action": "allow", "rules": []}
    }
    assert not runtime.composition.providers
    capsys.readouterr()


@pytest.mark.parametrize(
    "overrides",
    [
        {"extension_config": None},
        {"extension_config": {"builtin": {"service_token": "test-secret-not-a-credential"}}},
        {"extension_config": {"arbitrary.module:factory": {}}},
        {"extension_config": {"builtin": {"require_approval": [False]}}},
        {"max_operations_per_run": True},
    ],
)
@pytest.mark.requirement("SVC-001", "EXT-001", "SES-001")
async def test_service_rejects_configuration_before_creating_history(
    make_store,
    serve,
    overrides,
    caplog,
):
    """Given invalid public configuration, when creating, then no Session or effect is accepted."""
    store = make_store()
    selected = ExtensionRegistry()
    declarations = register_builtin(selected)
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extension_registry=selected,
        extension_specs=declarations,
    )
    await runtime.initialize()
    with pytest.raises(RequestError) as caught:
        await RuntimeEndpoint(runtime).create(session_id="bad", model="chosen", **overrides)
    assert caught.value.code == "invalid_request"
    url = await serve(runtime)
    async with (
        ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as client,
        client.post(
            url + "/v1/sessions",
            json={"session_id": "bad", "model": "chosen", **overrides},
        ) as response,
    ):
        assert response.status == 400
    assert await store.list_sessions() == ()
    assert not runtime.composition.providers
    assert "test-secret-not-a-credential" not in caplog.text


@pytest.mark.requirement("EXT-003", "SES-001", "SES-004")
async def test_session_resumes_safely_across_compatible_host_capability_evolution(make_store):
    """Given additive capabilities, description edits and optional config fields, resume safely."""

    @dataclass(frozen=True)
    class Arguments:
        pass

    @dataclass(frozen=True)
    class UpgradedSettings(Settings):
        new_optional_flag: bool = False

    def tool_extension(description: str, *, extra_tool: bool = False, version: str = "1"):
        tools = [
            BoundTool(
                definition=ToolDefinition(
                    name="inspect_item",
                    description=description,
                    input_schema={"type": "object"},
                    version=version,
                ),
                arguments_type=Arguments,
            )
        ]
        if extra_tool:
            tools.append(
                BoundTool(
                    definition=ToolDefinition(name="added_tool", description="Newly added"),
                    arguments_type=Arguments,
                )
            )
        return Extension(id="tools", version="1", tools=tuple(tools))

    store = make_store()
    original = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(tool_extension("Original description"),),
        extension_registry=registry(),
        extension_specs=(ExtensionSpec(id="configured", version="1", config={"limit": 5}),),
    )
    await original.initialize()
    saved = await original.create_session(
        session_id="evolving",
        extension_config={"configured": {"label": "saved-override"}},
    )
    await original.close()

    resumed = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            tool_extension("Improved description", extra_tool=True),
            MockModelProvider([], provider_id="added").extension(),
        ),
        extension_registry=registry(settings_type=UpgradedSettings),
        extension_specs=(
            ExtensionSpec(id="configured", version="1", config={"label": "new-global"}),
        ),
    )
    await resumed.initialize()
    try:
        assert (await resumed.restore(session_id="evolving")).history == saved.history
        effective = await answer(resumed, "evolving")
        assert effective["label"] == "saved-override"
        assert effective["limit"] == 5
        assert effective["new_optional_flag"] is False
    finally:
        await resumed.close()

    breaking = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(tool_extension("Original description", version="2"),),
        extension_registry=registry(settings_type=UpgradedSettings),
        extension_specs=(ExtensionSpec(id="configured", version="1"),),
    )
    await breaking.initialize()
    try:
        with pytest.raises(SessionBindingError):
            await breaking.restore(session_id="evolving")
    finally:
        await breaking.close()
