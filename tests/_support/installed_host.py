"""Test-only composition copied outside the checkout and run with installed wheels."""

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
from aiohttp import web

from duraagent.harness.domain import (
    ModelResponseMetadata,
    ModelToolCall,
    ToolCallRequestEvent,
    ToolResultEvent,
)
from duraagent.harness.extensions.api import (
    BoundProvider,
    BoundTool,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
    ToolDefinition,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.runtime import ModelDescriptor, ModelResponse, create_runtime
from duraagent.services.bootstrap import create_app
from duraagent.services.testing import create_store


class DeliveryProvider:
    async def models(self):
        return (
            ModelDescriptor(
                provider_id="installed-test",
                provider_type="deterministic",
                vendor="test",
                model_id="delivery",
            ),
        )

    async def complete(self, model_context, *, session_id, call_id):
        completed = sum(isinstance(event, ToolResultEvent) for event in model_context.events)
        tools = ("record_effect", "guarded_effect")
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="Installed work completed." if completed >= len(tools) else "",
            tool_calls=(
                (ModelToolCall(tool_call_id=tools[completed], name=tools[completed], arguments={}),)
                if completed < len(tools)
                else ()
            ),
        )


@dataclass(frozen=True)
class NoArguments:
    pass


class ObservationProvider(DeliveryProvider):
    async def complete(self, model_context, *, session_id, call_id):
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="installed-private-result",
            metadata=ModelResponseMetadata(
                response_id="installed-response",
                model="actual-model",
                input_tokens=0,
                output_tokens=3,
            ),
        )


def register_telemetry_provider(registry: ExtensionRegistry):
    def factory(config):
        return Extension(
            id="delivery-provider",
            version="1",
            providers=(
                BoundProvider(
                    provider_id="installed-test",
                    provider_type="deterministic",
                    provider=ObservationProvider(),
                ),
            ),
        )

    registry.register("delivery-provider", "1", NoArguments, factory)
    return ExtensionSpec(id="delivery-provider", version="1")


class SkillsProvider(DeliveryProvider):
    async def complete(self, model_context, *, session_id, call_id):
        payload = json.loads(json.dumps(asdict(model_context), default=str))
        request = httpx.Request("POST", "http://127.0.0.1:1/encoding-only", json=payload)
        assert json.loads(request.content.decode("utf-8")) == payload
        completed = [event for event in model_context.events if isinstance(event, ToolResultEvent)]
        catalog = next(tool for tool in model_context.tools if tool.name == "load_skill")
        assert "Available skills" not in catalog.description
        names = json.loads(
            model_context.system_prompt.split(
                "Available skills (call `load_skill` to load full instructions):\n", 1
            )[1]
        )
        assert len(names) == 1
        assert "installed-body" not in str(model_context.tools)
        assert "installed-resource" not in str(model_context.tools)
        assert "installed-body" not in model_context.system_prompt
        assert "installed-resource" not in model_context.system_prompt
        name = names[0]["name"]
        arguments = {"name": name}
        tool = "load_skill"
        if completed:
            first_result = completed[0].result
            assert isinstance(first_result, dict)
            assert first_result["instructions"] == f"installed-body-{name}\n"
            tool = "read_skill_resource"
            arguments["path"] = "note.txt"
        if len(completed) == 2:
            second_result = completed[1].result
            assert isinstance(second_result, dict)
            assert second_result["text"] == f"installed-resource-{name}\n"
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content="Installed skills completed." if len(completed) == 2 else "",
            tool_calls=()
            if len(completed) == 2
            else (ModelToolCall(tool_call_id=tool, name=tool, arguments=arguments),),
        )


def register_skills_provider(registry: ExtensionRegistry):
    def factory(config):
        return Extension(
            id="skills-provider",
            version="1",
            providers=(
                BoundProvider(
                    provider_id="installed-test",
                    provider_type="deterministic",
                    provider=SkillsProvider(),
                ),
            ),
        )

    registry.register("skills-provider", "1", NoArguments, factory)
    return ExtensionSpec(id="skills-provider", version="1")


@dataclass(frozen=True)
class CombinedInstance:
    provider_id: str
    skill: str


@dataclass(frozen=True)
class CombinedConfig:
    instances: list[CombinedInstance] = field(default_factory=list)
    invocations: str = ""

    def __post_init__(self):
        if not self.invocations or not Path(self.invocations).is_absolute():
            raise ValueError("An absolute test invocation journal is required")
        if not self.instances or len({item.provider_id for item in self.instances}) != len(
            self.instances
        ):
            raise ValueError("Distinct configured test provider instances are required")


def record_invocation(path, **entry):
    # Append every terminal invocation, including repeated Call IDs, outside bound skill roots.
    with Path(path).open("a", encoding="utf-8") as output:
        output.write(json.dumps(entry, ensure_ascii=False) + "\n")
        output.flush()
        os.fsync(output.fileno())


class CombinedProvider:
    def __init__(self, instance, invocations):
        self.instance = instance
        self.invocations = invocations
        self.model = ModelDescriptor(
            provider_id=instance.provider_id,
            provider_type="installed-combination",
            vendor="test vendor",
            model_id="skill/model",
        )

    async def models(self):
        return (self.model,)

    async def complete(self, model_context, *, session_id, call_id):
        payload = json.loads(json.dumps(asdict(model_context), default=str))
        record_invocation(
            self.invocations,
            kind="model",
            session_id=session_id,
            call_id=call_id,
            provider_id=self.instance.provider_id,
            prepared_input=payload,
        )
        request = httpx.Request("POST", "http://127.0.0.1:1/encoding-only", json=payload)
        assert json.loads(request.content.decode("utf-8")) == payload
        assert model_context.model.name == self.model.name
        name = self.instance.skill
        catalog = next(tool for tool in model_context.tools if tool.name == "load_skill")
        assert "Available skills" not in catalog.description
        assert json.loads(
            model_context.system_prompt.split(
                "Available skills (call `load_skill` to load full instructions):\n", 1
            )[1]
        ) == [{"name": name, "description": f"Combined {name} sample. \U0001f989"}]
        assert "COMBINED_INSTRUCTIONS_" not in str(model_context.tools)
        assert "COMBINED_RESOURCE_" not in str(model_context.tools)
        assert "COMBINED_INSTRUCTIONS_" not in model_context.system_prompt
        assert "COMBINED_RESOURCE_" not in model_context.system_prompt
        assert not any(
            isinstance(event, ToolCallRequestEvent) and event.name == "inquire"
            for event in model_context.events
        )
        completed = [event for event in model_context.events if isinstance(event, ToolResultEvent)]
        assert len(completed) <= 2
        encoded = request.content.decode("utf-8")
        if not completed:
            assert "COMBINED_INSTRUCTIONS_" not in encoded
            assert "COMBINED_RESOURCE_" not in encoded
        else:
            first_result = completed[0].result
            assert isinstance(first_result, dict)
            assert first_result["instructions"] == (
                f"COMBINED_INSTRUCTIONS_{name}: use scripts/\u53c2\u8003.py.\n"
            )
            assert first_result["metadata"] == {"\U0001f989": name}
            if len(completed) == 1:
                assert "COMBINED_RESOURCE_" not in encoded
            else:
                second_result = completed[1].result
                assert isinstance(second_result, dict)
                text = second_result["text"]
                assert isinstance(text, str) and text.endswith(f"# COMBINED_RESOURCE_{name}\n")
        tool = "load_skill" if not completed else "read_skill_resource"
        arguments = {"name": name}
        if completed:
            arguments["path"] = "scripts/\u53c2\u8003.py"
        return ModelResponse(
            session_id=session_id,
            call_id=call_id,
            content=f"Combined {name} completed." if len(completed) == 2 else "",
            tool_calls=()
            if len(completed) == 2
            else (ModelToolCall(tool_call_id=tool, name=tool, arguments=arguments),),
            stop_reason="stop" if len(completed) == 2 else "tool_calls",
            metadata=ModelResponseMetadata(
                response_id=f"response-{call_id}",
                model=f"actual-{self.instance.provider_id}",
                input_tokens=0,
                output_tokens=0,
            ),
        )


def register_combined_provider(registry: ExtensionRegistry):
    def factory(config):
        class _ObserveTool:
            id = "observe-tool"
            version = "1"
            phases = ("around",)

            @property
            def binding(self):
                return {}

            async def around(self, context, call_next):
                record_invocation(
                    config.invocations,
                    kind="tool",
                    session_id=context.request.session_id,
                    call_id=context.request.call_id,
                    request_id=context.request.event_id,
                    tool=context.definition.name,
                    arguments=context.request.arguments,
                )
                return await call_next()

        return Extension(
            id="combined-provider",
            version="1",
            providers=tuple(
                BoundProvider(
                    provider_id=instance.provider_id,
                    provider_type="installed-combination",
                    provider=CombinedProvider(instance, config.invocations),
                )
                for instance in config.instances
            ),
            tool_call=(_ObserveTool(),),
        )

    registry.register("combined-provider", "1", CombinedConfig, factory)
    return ExtensionSpec(id="combined-provider", version="1")


async def application(location, effects, *, allowed_origins=()):
    async def record(arguments, context):
        record_invocation(effects, session_id=context.session_id, call_id=context.call_id)
        return "effect recorded"

    extension = Extension(
        id="delivery-effects",
        version="1",
        tools=tuple(
            BoundTool(
                definition=ToolDefinition(name=name),
                arguments_type=NoArguments,
                handler=record,
            )
            for name in ("record_effect", "guarded_effect")
        ),
    )
    store = create_store(location=location, now=lambda: datetime.now(UTC))
    runtime = create_runtime(
        store=store,
        tool_executions=store,
        extensions=(
            extension,
            builtin(require_approval=("guarded_effect",)),
            Extension(
                id="delivery-provider",
                version="1",
                providers=(
                    BoundProvider(
                        provider_id="installed-test",
                        provider_type="deterministic",
                        provider=DeliveryProvider(),
                    ),
                ),
            ),
        ),
    )
    await runtime.initialize()
    return create_app(
        runtime,
        token=os.environ["DURA_AGENT_TOKEN"],
        allowed_origins=allowed_origins,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--effects", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--allow-origin", action="append", default=[])
    args = parser.parse_args()
    web.run_app(
        application(args.store, args.effects, allowed_origins=args.allow_origin),
        host="127.0.0.1",
        port=args.port,
        access_log=None,
        handler_cancellation=False,
        shutdown_timeout=30,
    )
