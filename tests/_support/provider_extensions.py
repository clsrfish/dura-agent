"""Deterministic provider composition shared by Runtime and browser contracts."""

import asyncio
import json
from dataclasses import dataclass, field

from duraagent.harness.domain import ModelResultEvent, ModelSettings, SessionChoices
from duraagent.harness.extensions.api import (
    BoundProvider,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)
from duraagent.harness.runtime import ModelContext, ModelDescriptor, ModelResponse, create_runtime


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

    async def complete(self, model_context, *, session_id, call_id):
        assert isinstance(model_context, ModelContext)
        self.attempts.append((self.config, session_id, call_id, model_context))
        if model_context.model.name not in {model.name for model in await self.models()}:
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
                    "model": model_context.model.name,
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
    content = next(
        event.content for event in reversed(session.history) if isinstance(event, ModelResultEvent)
    )
    assert content is not None
    return json.loads(content)
