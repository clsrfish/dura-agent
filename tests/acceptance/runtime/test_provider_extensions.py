"""Real execution uses the accepted Session's typed provider composition."""

import asyncio
import json
from dataclasses import dataclass, field, replace

import pytest
from aiohttp import ClientSession

from duraagent.clients import cli
from duraagent.clients.cli.transport import HttpConnection
from duraagent.harness.domain import (
    CallAttemptFailedEvent,
    ModelResultEvent,
    ModelSettings,
    ResumeRequestedEvent,
    SessionChoices,
)
from duraagent.harness.extensions.api import (
    BoundProvider,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)
from duraagent.harness.runtime import (
    ModelDescriptor,
    ModelInput,
    ModelResponse,
    SessionBindingError,
    SessionConfigurationError,
    create_runtime,
)
from duraagent.services.application.runtime import RuntimeEndpoint
from duraagent.services.protocol import RequestError

pytestmark = pytest.mark.acceptance
TOKEN = "test-only-service-token-not-a-credential"


@dataclass(frozen=True)
class Instance:
    provider_id: str
    provider_type: str = "deterministic"
    vendor: str = "vendor"
    model_id: str = "model"
    label: str = "schema"

    def __post_init__(self):
        for value in (self.provider_id, self.provider_type, self.vendor, self.model_id):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Provider coordinate must be nonblank text")


@dataclass(frozen=True)
class Settings:
    instances: list[Instance] = field(
        default_factory=lambda: [Instance("work"), Instance("personal")]
    )


class DeterministicProvider:
    def __init__(self, config, attempts, catalogs, fail_once):
        self.config = config
        self.attempts = attempts
        self.catalogs = catalogs
        self.fail_once = fail_once

    async def models(self):
        self.catalogs.append(self.config.provider_id)
        return (
            ModelDescriptor(
                provider_id=self.config.provider_id,
                provider_type=self.config.provider_type,
                vendor=self.config.vendor,
                model_id=self.config.model_id,
            ),
        )

    async def complete(self, model_input, *, session_id, call_id):
        assert isinstance(model_input, ModelInput)
        self.attempts.append((self.config, session_id, call_id, model_input))
        if model_input.model.name not in {model.name for model in await self.models()}:
            raise ValueError("Selected vendor/model is unavailable from this provider")
        await asyncio.sleep(0)
        if session_id in self.fail_once:
            self.fail_once.remove(session_id)
            raise ConnectionError("Transient provider failure")
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content=json.dumps(
                {
                    "provider_id": self.config.provider_id,
                    "label": self.config.label,
                    "model": model_input.model.name,
                }
            ),
        )


def registration(*, attempts=None, catalogs=None, builds=None, fail_once=None, version="1"):
    selected = ExtensionRegistry()
    attempts = [] if attempts is None else attempts
    catalogs = [] if catalogs is None else catalogs
    fail_once = set() if fail_once is None else fail_once

    def factory(config):
        if builds is not None:
            builds.append(config)
        return Extension(
            id="models",
            version=version,
            providers=tuple(
                BoundProvider(
                    provider_id=instance.provider_id,
                    provider_type=instance.provider_type,
                    provider=DeterministicProvider(instance, attempts, catalogs, fail_once),
                )
                for instance in config.instances
            ),
        )

    selected.register("models", version, Settings, factory)
    return selected


async def configured(store, *, config=None, registry=None, version="1", extensions=()):
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=extensions,
        extension_registry=registration() if registry is None else registry,
        extension_specs=(ExtensionSpec(id="models", version=version, config=config or {}),),
        default_session_config=SessionChoices(model=ModelSettings(name="work/vendor/model")),
    )
    await runtime.initialize()
    return runtime


def answer(session):
    return json.loads(
        next(
            event.content
            for event in reversed(session.history)
            if isinstance(event, ModelResultEvent)
        )
    )


@pytest.mark.requirement("MOD-002", "MOD-003", "EXT-001", "EXT-003", "SES-001", "PRO-002")
@pytest.mark.mechanism("BoundProvider", "Provider", "Composition", "SessionBinding")
@pytest.mark.diagram("harness/extensions/composition.activity:bind")
async def test_two_provider_instances_use_global_and_session_settings_without_cross_session_leaks(
    make_store,
):
    """Given scoped providers, when concurrent Sessions run, then isolate their settings."""
    attempts, catalogs = [], []
    global_config = {
        "instances": [
            {"provider_id": "work", "label": "global-work"},
            {"provider_id": "personal", "label": "global-personal"},
        ]
    }
    runtime = await configured(
        make_store(),
        config=global_config,
        registry=registration(attempts=attempts, catalogs=catalogs),
    )
    overrides = {
        "models": {
            "instances": [
                {"provider_id": "work", "label": "session-work"},
                {"provider_id": "personal", "label": "session-personal"},
            ],
        },
    }
    work = await runtime.create_session(session_id="global")
    personal = await runtime.create_session(
        session_id="override",
        config=SessionChoices(model=ModelSettings(name="personal/vendor/model")),
        extension_config=overrides,
    )
    assert attempts == catalogs == []
    global_config["instances"][0]["label"] = "mutated"
    overrides["models"]["instances"][1]["label"] = "mutated"
    personal.binding.extensions[0].config["instances"][1]["label"] = "mutated"
    assert [model.name for model in await runtime.models()] == [
        "work/vendor/model",
        "personal/vendor/model",
    ]
    assert attempts == []
    await asyncio.gather(
        *(runtime.submit_message(session_id=name, content=name) for name in ("global", "override"))
    )
    await asyncio.gather(*(runtime.run(session_id=name) for name in ("global", "override")))
    assert answer(await runtime.restore(session_id="global")) == {
        "provider_id": "work",
        "label": "global-work",
        "model": "work/vendor/model",
    }
    assert answer(await runtime.restore(session_id="override")) == {
        "provider_id": "personal",
        "label": "session-personal",
        "model": "personal/vendor/model",
    }
    assert {(config.provider_id, session_id) for config, session_id, _, _ in attempts} == {
        ("work", "global"),
        ("personal", "override"),
    }
    assert work.binding.extensions[0].config["instances"][0]["label"] == "global-work"
    assert runtime.defaults.model.name == "work/vendor/model"


@pytest.mark.requirement("MOD-003", "EXT-003", "PRO-002", "RUN-010")
@pytest.mark.diagram("harness/execution/contracts.class:provider")
async def test_restoration_and_retry_keep_the_accepted_instance_config_input_and_call_identity(
    make_store,
):
    """Given changed defaults, when retrying a failed request, then retain its provider and IDs."""
    attempts, catalogs = [], []
    store = make_store()
    first = await configured(
        store,
        registry=registration(attempts=attempts, catalogs=catalogs, fail_once={"saved"}),
        config={"instances": [{"provider_id": "work", "label": "accepted"}]},
    )
    await first.submit_message(session_id="saved", content="Work")
    with pytest.raises(ConnectionError, match="Transient"):
        await first.run(session_id="saved")
    snapshot = await first.inspect(session_id="saved")
    assert any(isinstance(event, CallAttemptFailedEvent) for event in snapshot.history)
    await first.close()
    resumed = await configured(
        make_store(),
        registry=registration(attempts=attempts, catalogs=catalogs),
        config={"instances": [{"provider_id": "today", "label": "new-default"}]},
    )
    assert (await resumed.restore(session_id="saved")).history == snapshot.history
    await resumed.submit_event(ResumeRequestedEvent(session_id="saved"))
    await resumed.run(session_id="saved")
    completed = await resumed.restore(session_id="saved")
    assert answer(completed)["provider_id"] == "work"
    assert answer(completed)["label"] == "accepted"
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert sum(isinstance(event, ModelResultEvent) for event in completed.history) == 1
    assert [model.name for model in await resumed.models()] == ["today/vendor/model"]
    fresh = await resumed.create_session(
        session_id="new",
        config=SessionChoices(model=ModelSettings(name="today/vendor/model")),
    )
    assert fresh.binding.extensions[0].config["instances"][0]["label"] == "new-default"


@pytest.mark.requirement("MOD-003", "EXT-002")
async def test_percent_encoded_selector_routes_the_exact_provider_not_its_adapter_type(make_store):
    """Given encoded coordinates, when executing, then route by instance, not adapter type."""
    attempts = []
    identity = ModelDescriptor(
        provider_id="work/team", provider_type="same", vendor="v/%", model_id="model/%"
    )
    runtime = await configured(
        make_store(),
        registry=registration(attempts=attempts),
        config={
            "instances": [
                {"provider_id": "same", "label": "wrong-instance"},
                {
                    "provider_id": identity.provider_id,
                    "provider_type": identity.provider_type,
                    "vendor": identity.vendor,
                    "model_id": identity.model_id,
                    "label": "selected",
                },
            ],
        },
    )
    assert (await runtime.models())[1] == identity
    await runtime.create_session(
        session_id="selected", config=SessionChoices(model=ModelSettings(name=identity.name))
    )
    await runtime.submit_message(session_id="selected", content="Exact selection")
    await runtime.run(session_id="selected")
    assert answer(await runtime.restore(session_id="selected")) == {
        "provider_id": identity.provider_id,
        "label": "selected",
        "model": identity.name,
    }
    assert len(attempts) == 1 and attempts[0][0].provider_id == identity.provider_id


@pytest.mark.parametrize(
    "selection,invocations",
    [
        ("missing/vendor/model", 0),
        ("deterministic/vendor/model", 0),
        ("work/vendor/a%2fb", 0),
        ("default", 0),
        ("work/other/model", 1),
        ("work/vendor/unknown", 1),
    ],
)
@pytest.mark.requirement("MOD-003", "SES-001", "RUN-010")
async def test_unavailable_or_malformed_selectors_fail_at_execution_without_fallback(
    make_store, selection, invocations
):
    """Given an invalid selection, when executed, then fail without choosing another provider."""
    attempts, catalogs = [], []
    runtime = await configured(
        make_store(), registry=registration(attempts=attempts, catalogs=catalogs)
    )
    saved = await runtime.create_session(
        session_id="invalid", config=SessionChoices(model=ModelSettings(name=selection))
    )
    assert (await runtime.restore(session_id="invalid")).config == saved.config
    assert attempts == catalogs == []
    await runtime.submit_message(session_id="invalid", content="Do not substitute")
    with pytest.raises(ValueError):
        await runtime.run(session_id="invalid")
    assert len(attempts) == invocations
    assert all(config.provider_id == "work" for config, *_ in attempts)
    session = await runtime.restore(session_id="invalid")
    result = next(event for event in session.history if isinstance(event, ModelResultEvent))
    assert result.outcome == "failed" and result.error
    assert session.config.model.name == selection


@pytest.mark.parametrize("fault", ["missing", "version", "provider-type", "identity", "capability"])
@pytest.mark.requirement("EXT-003", "PRO-002", "MOD-003")
async def test_required_provider_binding_is_checked_before_input_admission_or_execution(
    make_store, fault
):
    """Given incompatible providers, when resuming, then reject before input or effects."""
    store = make_store()
    initial = await configured(store)
    saved = await initial.create_session(session_id="saved")
    attempts, catalogs = [], []
    if fault == "missing":
        resumed = create_runtime(store=store, tool_executions=store)
    elif fault == "version":
        resumed = await configured(
            store,
            registry=registration(version="2", attempts=attempts, catalogs=catalogs),
            version="2",
        )
    else:
        selected = ExtensionRegistry()

        async def observe(entry, call_next):
            return await call_next(entry)

        def changed(settings):
            if fault == "capability":
                return Extension(id="models", version="1", event_commit=(observe,))
            return Extension(
                id="models",
                version="1",
                providers=tuple(
                    BoundProvider(
                        provider_id="another"
                        if fault == "identity" and index == 0
                        else config.provider_id,
                        provider_type="another"
                        if fault == "provider-type" and index == 0
                        else config.provider_type,
                        provider=DeterministicProvider(config, attempts, catalogs, set()),
                    )
                    for index, config in enumerate(settings.instances)
                ),
            )

        selected.register("models", "1", Settings, changed)
        resumed = await configured(store, registry=selected)
    with pytest.raises(SessionBindingError):
        await resumed.submit_message(session_id="saved", content="Do not admit")
    with pytest.raises(SessionBindingError):
        await resumed.run(session_id="saved")
    assert attempts == catalogs == []
    assert (await resumed.inspect(session_id="saved")).history == saved.history
    with pytest.raises(RequestError) as error:
        await RuntimeEndpoint(resumed).resume(session_id="saved")
    assert error.value.code == "binding_mismatch"


@pytest.mark.requirement("EXT-003", "MOD-003", "PRO-002", "SVC-004")
@pytest.mark.mechanism("ProviderBinding", "SessionBinding", "Composition")
@pytest.mark.diagram("harness/extensions/composition.activity:bind")
@pytest.mark.parametrize("move_owner", [False, True])
async def test_provider_ownership_is_preserved_before_restoration_admission_and_effects(
    make_store, serve, move_owner
):
    """Given unchanged provider order, when restoring, then enforce ownership or route unchanged."""
    store = make_store()
    attempts, catalogs = [], []

    def host(moved):
        groups = (
            ("first", "accepted", ("anchor",) if moved else ("anchor", "work")),
            ("second", "different", ("work", "tail") if moved else ("tail",)),
        )
        return create_runtime(
            store=store,
            tool_executions=store,
            default_session_config=SessionChoices(model=ModelSettings(name="work/vendor/model")),
            extensions=tuple(
                Extension(
                    id=identity,
                    version="1",
                    config={"label": label},
                    providers=tuple(
                        BoundProvider(
                            provider_id=provider_id,
                            provider_type="deterministic",
                            provider=DeterministicProvider(
                                Instance(provider_id, label=label), attempts, catalogs, set()
                            ),
                        )
                        for provider_id in providers
                    ),
                )
                for identity, label, providers in groups
            ),
        )

    original = host(False)
    await original.initialize()
    await original.submit_message(session_id="saved", content="Original work")
    await original.run(session_id="saved")
    assert answer(await original.restore(session_id="saved"))["label"] == "accepted"
    await original.submit_message(session_id="saved", content="Pending work")
    saved = await original.inspect(session_id="saved")
    await original.close()
    attempts.clear()
    catalogs.clear()
    resumed = host(move_owner)
    await resumed.initialize()
    try:
        assert resumed.composition.binding.extensions == saved.binding.extensions
        assert [
            (provider.provider_id, provider.provider_type)
            for provider in resumed.composition.binding.providers
        ] == [
            (provider.provider_id, provider.provider_type) for provider in saved.binding.providers
        ]
        if move_owner:
            with pytest.raises(SessionBindingError):
                await resumed.restore(session_id="saved")
            with pytest.raises(SessionBindingError):
                await resumed.submit_message(session_id="saved", content="Do not admit")
            with pytest.raises(SessionBindingError):
                await resumed.run(session_id="saved")
            url = await serve({"main": resumed})
            async with ClientSession(headers={"Authorization": f"Bearer {TOKEN}"}) as http:
                for resource, body in (
                    ("messages", {"content": "Do not admit", "input_id": "rejected-message"}),
                    ("continuations", {"input_id": "rejected-resume"}),
                ):
                    async with http.post(
                        f"{url}/v1/runtimes/main/sessions/saved/{resource}", json=body
                    ) as response:
                        assert response.status == 409
                        assert (await response.json())["error"]["code"] == "binding_mismatch"
            assert attempts == catalogs == []
            rejected = await resumed.inspect(session_id="saved")
            assert rejected.history == saved.history
            assert rejected.binding == saved.binding and rejected.config == saved.config
        else:
            assert (await resumed.restore(session_id="saved")).binding == saved.binding
            await resumed.run(session_id="saved")
            restored = await resumed.restore(session_id="saved")
            assert answer(restored) == {
                "provider_id": "work",
                "label": "accepted",
                "model": "work/vendor/model",
            }
            assert restored.config == saved.config
            assert len(attempts) == 1 and attempts[0][0] == Instance("work", label="accepted")
    finally:
        await resumed.close()


@pytest.mark.requirement("MOD-003", "EXT-001", "EXT-003", "SVC-004")
async def test_provider_collisions_keep_creation_and_restoration_error_categories(make_store):
    """Given collisions, when creating or restoring, then keep the appropriate error category."""
    extra = Extension(
        id="extra",
        version="1",
        providers=(
            BoundProvider(
                provider_id="extra",
                provider_type="deterministic",
                provider=DeterministicProvider(Instance("extra"), [], [], set()),
            ),
        ),
    )
    store = make_store()
    runtime = await configured(store, extensions=(extra,))
    accepted = await runtime.create_session(session_id="saved")
    with pytest.raises(SessionConfigurationError, match="Duplicate provider"):
        await runtime.create_session(
            session_id="invalid",
            extension_config={"models": {"instances": [{"provider_id": "extra"}]}},
        )
    assert await store.read_history(session_id="invalid") == ()
    with pytest.raises(RequestError) as creation:
        await RuntimeEndpoint(runtime).create(
            session_id="invalid",
            model="extra/vendor/model",
            extension_config={"models": {"instances": [{"provider_id": "extra"}]}},
        )
    assert creation.value.code == "invalid_request"
    incompatible = replace(extra, providers=(replace(extra.providers[0], provider_id="work"),))
    resumed = await configured(
        store,
        extensions=(incompatible,),
        config={"instances": [{"provider_id": "today"}]},
    )
    with pytest.raises(RequestError) as restoration:
        await RuntimeEndpoint(resumed).send(session_id="saved", content="Do not admit")
    assert restoration.value.code == "binding_mismatch"
    assert (await resumed.inspect(session_id="saved")).history == accepted.history


@pytest.mark.requirement("MOD-003", "EXT-001", "SVC-001", "SVC-002", "ARC-003")
@pytest.mark.diagram("services/protocol/session-interaction.sequence:catalog")
async def test_public_cli_catalog_and_creation_use_typed_multi_instance_contributions(
    make_store, serve, capsys
):
    """Given a Service, when CLI selects and configures a provider, then execute that instance."""
    attempts = []
    runtime = await configured(
        make_store(),
        registry=registration(attempts=attempts),
        config={
            "instances": [
                {"provider_id": "work", "label": "global"},
                {"provider_id": "personal", "label": "global"},
            ]
        },
    )
    connection = HttpConnection(await serve({"main": runtime}), runtime="main", token=TOKEN)
    assert await cli.execute(cli.parser().parse_args(["models"]), connection) == 0
    assert [item["name"] for item in json.loads(capsys.readouterr().out)] == [
        "work/vendor/model",
        "personal/vendor/model",
    ]
    assert attempts == [] and await runtime.store.list_sessions() == ()
    arguments = cli.parser().parse_args(
        [
            "create",
            "cli",
            "--model",
            "personal/vendor/model",
            "--extension-config",
            json.dumps(
                {
                    "models": {
                        "instances": [
                            {"provider_id": "personal", "label": "session"},
                        ]
                    }
                }
            ),
        ]
    )
    assert await cli.execute(arguments, connection) == 0
    capsys.readouterr()
    assert (await connection.send(session_id="cli", content="Work"))["created"]
    await runtime.wait_idle(session_id="cli")
    assert answer(await runtime.restore(session_id="cli")) == {
        "provider_id": "personal",
        "label": "session",
        "model": "personal/vendor/model",
    }
