import ast
import importlib.util
import subprocess
import sys
from collections.abc import Iterable
from inspect import signature
from pathlib import Path
from typing import get_type_hints

import pytest

from dura_agent.runtime.storage import EventEnvelope

PACKAGE = Path(__file__).parents[1] / "src" / "dura_agent"


def test_package_root_only_exposes_assembly() -> None:
    assert {path.name for path in PACKAGE.glob("*.py")} == {"__init__.py", "composition.py"}
    assert {
        path.name for path in PACKAGE.iterdir() if path.is_dir() and path.name != "__pycache__"
    } == {"core", "runtime", "host", "extensions", "profiles", "adapters"}


def test_core_is_grouped_by_domain_without_forwarding_modules() -> None:
    core = PACKAGE / "core"
    assert {path.name for path in core.glob("*.py")} == {
        "__init__.py",
        "_validation.py",
        "profile.py",
        "execution.py",
    }
    assert {
        path.name for path in core.iterdir() if path.is_dir() and path.name != "__pycache__"
    } == {
        "session",
        "tools",
    }
    assert {path.name for path in (core / "session").glob("*.py")} == {
        "__init__.py",
        "events.py",
        "models.py",
        "agent_session.py",
        "call.py",
    }
    assert importlib.util.find_spec("dura_agent.core.events") is None
    assert importlib.util.find_spec("dura_agent.core.operations") is None
    assert importlib.util.find_spec("dura_agent.core.model") is None
    assert importlib.util.find_spec("dura_agent.core.storage") is None
    assert importlib.util.find_spec("dura_agent.core.session.state") is None
    for module in ("_async", "pipeline", "session.scheduler", "tools.function", "tools.registry"):
        assert importlib.util.find_spec(f"dura_agent.core.{module}") is None
    from dura_agent.core.execution import ModelRequest
    from dura_agent.core.profile import AgentProfile, ExtensionSpec, ResourceDocument
    from dura_agent.core.session.events import ExtensionEvent, ModelCallFinishedEvent
    from dura_agent.core.session.models import ModelSettings
    from dura_agent.runtime.contracts import ModelProvider
    from dura_agent.runtime.storage import RuntimeStore, ToolExecutionStore

    for module, definitions in (
        ("session.events", (ExtensionEvent, ModelCallFinishedEvent)),
        ("session.models", (ModelSettings,)),
        ("execution", (ModelRequest,)),
        ("profile", (AgentProfile, ExtensionSpec, ResourceDocument)),
    ):
        assert all(item.__module__ == f"dura_agent.core.{module}" for item in definitions)
    assert ModelProvider.__module__ == "dura_agent.runtime.contracts"
    assert all(
        item.__module__ == "dura_agent.runtime.storage"
        for item in (EventEnvelope, RuntimeStore, ToolExecutionStore)
    )


@pytest.mark.parametrize(
    "first",
    [
        "profile",
        "tools",
        "session",
        "session.models",
        "session.events",
        "execution",
        "session.agent_session",
    ],
)
def test_fact_based_model_input_has_no_import_cycle(first) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import importlib
importlib.import_module("dura_agent.core.{first}")
from dura_agent.core.session.events import EVENT_ADAPTER
from dura_agent.core.execution import ModelRequest
from dura_agent.runtime.contracts import ModelProvider
from dura_agent.core.session.models import ModelSettings
assert ModelRequest.model_json_schema()["properties"]["events"]
assert EVENT_ADAPTER.json_schema()["discriminator"]
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_provider_returns_the_core_event_without_an_intermediate_response() -> None:
    from dura_agent.core import execution
    from dura_agent.core.session.events import ModelCallFinishedEvent
    from dura_agent.runtime.contracts import CallContext, ModelProvider

    assert not hasattr(execution, "ModelResponse")
    assert get_type_hints(ModelProvider.complete) == {
        "context": CallContext,
        "return": ModelCallFinishedEvent,
    }
    assert not (PACKAGE / "runtime" / "execution" / "model.py").exists()


def test_session_boundary_has_no_persistence_record():
    from dura_agent.core import session
    from dura_agent.core.session import models
    from dura_agent.core.session.agent_session import AgentSession
    from dura_agent.core.session.events import Event, SessionStartedEvent
    from dura_agent.runtime.engine import AgentRuntime
    from dura_agent.runtime.storage import RuntimeStore

    assert not hasattr(session, "AgentSessionRecord")
    assert not hasattr(models, "AgentSessionRecord")
    assert set(signature(AgentSession).parameters) == {"history"}
    assert get_type_hints(AgentSession.__init__, include_extras=True)["history"] == Iterable[Event]
    assert get_type_hints(AgentSession.apply, include_extras=True) == {
        "events": Event,
        "return": AgentSession,
    }
    assert (
        get_type_hints(AgentSession.history.fget, include_extras=True)["return"]
        == tuple[Event, ...]
    )
    for name in ("validate_events", "child_failures", "created_at", "updated_at"):
        assert not hasattr(AgentSession, name)
    assert get_type_hints(AgentRuntime.create_session)["return"] is AgentSession
    assert get_type_hints(AgentRuntime.restore)["return"] is AgentSession
    assert get_type_hints(RuntimeStore.read_session_start)["return"] == SessionStartedEvent | None
    assert not hasattr(RuntimeStore, "read_session")


def test_session_import_does_not_load_storage_or_execution():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from dura_agent.core.session import agent_session
assert not hasattr(agent_session, "SessionProgress")
assert not hasattr(agent_session.AgentSession, "scheduler")
assert "dura_agent.runtime.storage" not in sys.modules
assert "dura_agent.core.execution" not in sys.modules
assert not any(
    name.startswith(("dura_agent.runtime", "dura_agent.adapters")) for name in sys.modules
)
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_core_models_have_no_application_or_infrastructure_dependencies():
    from dura_agent.core import execution, tools

    _assert_internal_imports((PACKAGE / "core").rglob("*.py"), allowed=("dura_agent.core",))
    for name in (
        "BoundTool",
        "FunctionTool",
        "ToolRegistry",
        "Tool",
        "ToolCatalog",
        "ToolExecutionError",
        "ToolNotFoundError",
    ):
        assert not hasattr(tools, name)
    for path in (PACKAGE / "core").rglob("*.py"):
        imports = [
            node.module if isinstance(node, ast.ImportFrom) else alias.name
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in (node.names if isinstance(node, ast.Import) else [None])
        ]
        assert not any(
            module
            and module.split(".")[0]
            in {
                "asyncio",
                "logging",
                "contextvars",
                "sqlite3",
                "aiosqlite",
                "threading",
                "subprocess",
                "opentelemetry",
                "httpx",
            }
            for module in imports
        ), f"execution and infrastructure mechanisms do not belong in domain: {path.name}"
    for name in (
        "CallContext",
        "OperationContext",
        "RunContext",
        "ModelProvider",
        "OperationHandler",
        "ToolCallConsumer",
        "OperationResult",
        "bind_interceptors",
    ):
        assert not hasattr(execution, name)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import dura_agent.runtime.contracts
import dura_agent.runtime.storage
assert "dura_agent.runtime.engine" not in sys.modules
assert "dura_agent.composition" not in sys.modules
assert not any(
    name.startswith(("dura_agent.adapters", "dura_agent.extensions")) for name in sys.modules
)
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_commands_have_no_parallel_result_models():
    from dura_agent.core.session import models
    from dura_agent.extensions.contracts import Extension
    from dura_agent.runtime.contracts import RunContext
    from dura_agent.runtime.engine import AgentRuntime
    from dura_agent.runtime.pipeline import PipelineWrapper

    for name in (
        "RunState",
        "RunOutcome",
        "SessionRunSuccess",
        "SessionRunFailure",
        "SessionRunResult",
    ):
        assert not hasattr(models, name)
    assert get_type_hints(AgentRuntime.run)["return"] is type(None)
    assert get_type_hints(AgentRuntime.run_ready)["return"] is type(None)
    assert get_type_hints(Extension)["run"] == tuple[PipelineWrapper[RunContext, None], ...]


def test_tool_execution_is_separate_from_domain_tool_definitions() -> None:
    assert not (PACKAGE / "tools").exists()
    assert not (PACKAGE / "core" / "tools.py").exists()
    assert {path.name for path in (PACKAGE / "core" / "tools").glob("*.py")} == {
        "__init__.py",
        "contracts.py",
    }
    assert {path.name for path in (PACKAGE / "runtime" / "tools").glob("*.py")} == {
        "__init__.py",
        "contracts.py",
        "function.py",
        "registry.py",
    }


def test_core_has_no_outward_dependencies() -> None:
    _assert_internal_imports(
        (PACKAGE / "core").rglob("*.py"),
        allowed=("dura_agent.core",),
    )
    _assert_internal_imports(
        [PACKAGE / "runtime" / "_async.py", PACKAGE / "runtime" / "pipeline.py"],
        allowed=(),
    )
    _assert_internal_imports(
        (
            PACKAGE / "core" / name
            for name in (
                "session/events.py",
                "session/models.py",
                "tools/contracts.py",
                "profile.py",
            )
        ),
        allowed=(
            "dura_agent.core.session.events",
            "dura_agent.core.tools.contracts",
            "dura_agent.core._validation",
            "dura_agent.core.session.models",
        ),
    )


def test_pipeline_is_a_standalone_primitive_without_observer_derivatives() -> None:
    from dura_agent.core import execution
    from dura_agent.extensions.contracts import CallContributions
    from dura_agent.runtime import pipeline

    assert pipeline.compose_pipeline.__module__ == "dura_agent.runtime.pipeline"
    assert not (PACKAGE / "runtime" / "observation.py").exists()
    assert not any(name.endswith("Observer") for name in vars(execution))
    assert not hasattr(execution, "CallObservationContext")
    assert not hasattr(execution, "compose_pipeline")
    assert set(CallContributions.__dataclass_fields__) == {"interceptors", "wrappers"}


def test_interceptors_do_not_have_a_separate_durable_lifecycle() -> None:
    from dura_agent.core.session import events
    from dura_agent.core.session.call import Call

    assert not any(name.startswith("Interception") for name in vars(events))
    assert not any(
        name.startswith("interception_")
        for name in events.EVENT_ADAPTER.json_schema()["discriminator"]["mapping"]
    )
    assert not {"passed", "rejected", "interception_failed"} & Call.__dataclass_fields__.keys()


def test_session_storage_and_execution_depend_on_domain_models() -> None:
    _assert_internal_imports(
        (PACKAGE / "core" / "session").rglob("*.py"),
        allowed=(
            "dura_agent.core.session.events",
            "dura_agent.core.session",
            "dura_agent.core.tools.contracts",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "runtime" / "storage.py"],
        allowed=(
            "dura_agent.core.session.events",
            "dura_agent.core.tools",
            "dura_agent.core.session",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "core" / "execution.py"],
        allowed=(
            "dura_agent.core.session.events",
            "dura_agent.core.session",
            "dura_agent.core.tools.contracts",
        ),
    )


def test_contribution_groups_belong_to_extensions_not_core() -> None:
    from dura_agent.extensions import CallContributions

    assert not (PACKAGE / "core" / "hooks").exists()
    assert not (PACKAGE / "core" / "model_preparation.py").exists()
    assert not (PACKAGE / "runtime" / "execution" / "preparation.py").exists()
    assert CallContributions.__module__ == "dura_agent.extensions.contracts"
    from dura_agent.extensions import contracts

    assert {
        name
        for name, value in vars(contracts).items()
        if isinstance(value, type) and value.__module__ == contracts.__name__
    } == {"CallContributions", "Extension"}
    for path in (PACKAGE / "core").rglob("*.py"):
        assert not any(
            isinstance(node, ast.ClassDef)
            and node.name.endswith(("Contributions", "ExtensionPoint"))
            for node in ast.walk(ast.parse(path.read_text()))
        ), f"assembly contribution groups do not belong in core: {path.name}"


def test_runtime_orchestration_does_not_import_execution_or_features() -> None:
    assert not (PACKAGE / "core" / "actions.py").exists()
    assert not (PACKAGE / "core" / "ports" / "action.py").exists()
    assert not (PACKAGE / "runtime" / "execution" / "hooks.py").exists()
    _assert_internal_imports(
        (PACKAGE / "runtime").glob("*.py"),
        allowed=(
            "dura_agent.core",
            "dura_agent.runtime.engine",
            "dura_agent.runtime.loop",
            "dura_agent.runtime.model_context",
            "dura_agent.runtime.contracts",
            "dura_agent.runtime.storage",
            "dura_agent.runtime.pipeline",
            "dura_agent.runtime._async",
            "dura_agent.runtime.tools",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "runtime" / "model_context.py"],
        allowed=(
            "dura_agent.core.session.events",
            "dura_agent.core.execution",
            "dura_agent.core.session",
            "dura_agent.core.tools.contracts",
        ),
    )


def test_execution_does_not_depend_on_orchestration_or_infrastructure() -> None:
    _assert_internal_imports(
        (PACKAGE / "runtime" / "execution").rglob("*.py"),
        allowed=(
            "dura_agent.core",
            "dura_agent.runtime.execution",
            "dura_agent.runtime.model_context",
            "dura_agent.runtime.contracts",
            "dura_agent.runtime.storage",
            "dura_agent.runtime.pipeline",
            "dura_agent.runtime._async",
            "dura_agent.runtime.tools",
        ),
    )
    for path in (PACKAGE / "runtime" / "execution").glob("*.py"):
        tree = ast.parse(path.read_text())
        assert not any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "ToolCall" for alias in node.names)
            for node in ast.walk(tree)
        ), f"internal tool execution must use concrete request events: {path.name}"


def test_call_inputs_are_concrete_session_events():
    from dura_agent import core
    from dura_agent.core.execution import AfterInterception, BeforeInterception, ChildCallRequest
    from dura_agent.core.session import events
    from dura_agent.core.session.agent_session import AgentSession
    from dura_agent.core.session.call import Call
    from dura_agent.runtime.contracts import CallContext
    from dura_agent.runtime.storage import ToolExecutionStore

    assert not hasattr(core, "Operation")
    assert not hasattr(events, "Operation")
    assert not hasattr(Call, "operation")
    assert set(Call.__dataclass_fields__) == {"requested", "history"}
    assert not hasattr(core.execution, "ChildOperationState")
    assert not hasattr(core.execution, "OperationRequest")
    assert not hasattr(Call, "waiting")
    assert not hasattr(Call, "waiting_on")
    assert not hasattr(AgentSession, "_project")
    assert not hasattr(AgentSession, "_apply_operation_fact")
    for name in ("operations", "active_operation", "next_operation", "waiting_operations"):
        assert not hasattr(AgentSession, name)
    assert get_type_hints(AgentSession.calls.fget)["return"] == dict[str, Call]
    assert get_type_hints(AgentSession.active_call.fget)["return"] == Call | None
    assert get_type_hints(AgentSession.next_call)["return"] == events.CallRequestedEvent | None
    assert (
        get_type_hints(ToolExecutionStore.claim_tool_call)["operation"]
        is events.ToolCallRequestedEvent
    )
    assert ChildCallRequest.model_fields["request"].annotation == events.CallRequestedEvent
    assert set(ChildCallRequest.model_fields) == {"key", "request"}
    assert ChildCallRequest.__module__ == "dura_agent.core.execution"
    for name in ("InterceptorReference", "OperationParent"):
        assert not hasattr(events, name)
    for request in (events.ModelCallRequestedEvent, events.ToolCallRequestedEvent):
        assert {"parent_event_id", "child_key", "source_id"} <= request.model_fields.keys()
        assert not {"parent", "interceptor", "source_version"} & request.model_fields.keys()
    for waiting in (events.ModelCallAwaitingEvent, events.ToolCallAwaitingEvent):
        assert "source_id" in waiting.model_fields
        assert not {"interceptor", "source_version"} & waiting.model_fields.keys()
    for context in (BeforeInterception, AfterInterception, CallContext):
        assert get_type_hints(context)["parent"] == events.CallRequestedEvent | None
    for context in (BeforeInterception, CallContext):
        assert get_type_hints(context)["children"] == tuple[Call, ...]


def test_execution_uses_one_context_without_duplicate_identity_fields():
    from dura_agent.runtime import contracts
    from dura_agent.runtime.contracts import CallContext, ModelProvider, OperationHandler
    from dura_agent.runtime.execution import handler

    assert not hasattr(contracts, "OperationContext")
    assert not hasattr(handler, "_call_context")
    assert "call" not in CallContext.__dataclass_fields__
    assert set(CallContext.__dataclass_fields__) == {
        "operation",
        "session_id",
        "model_request",
        "run_id",
        "agent_name",
        "event_id",
        "attempt_id",
        "parent",
        "children",
    }
    assert get_type_hints(ModelProvider.complete)["context"] is CallContext
    assert get_type_hints(OperationHandler.__call__)["context"] is CallContext


def test_host_only_assembles_environment_dependencies() -> None:
    _assert_internal_imports(
        (PACKAGE / "host").rglob("*.py"),
        allowed=(
            "dura_agent.runtime.storage",
            "dura_agent.core.execution",
            "dura_agent.runtime.contracts",
            "dura_agent.host",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "host" / "contracts.py"],
        allowed=("dura_agent.runtime.storage", "dura_agent.runtime.contracts"),
    )


def test_extension_infrastructure_and_middleware_depend_only_on_contracts() -> None:
    _assert_internal_imports(
        (PACKAGE / "extensions").glob("*.py"),
        allowed=(
            "dura_agent.core",
            "dura_agent.runtime.contracts",
            "dura_agent.runtime.storage",
            "dura_agent.runtime.pipeline",
            "dura_agent.runtime.tools",
            "dura_agent.extensions.contracts",
            "dura_agent.extensions.registry",
            "dura_agent.core.profile",
        ),
    )
    _assert_internal_imports(
        (PACKAGE / "extensions" / "builtin").glob("*.py"),
        allowed=(
            "dura_agent.core",
            "dura_agent.runtime.contracts",
            "dura_agent.runtime.storage",
            "dura_agent.runtime.tools",
            "dura_agent.extensions.builtin",
            "dura_agent.extensions.contracts",
            "dura_agent.extensions.registry",
        ),
    )
    for name in (
        "logging",
        "opentelemetry",
        "hitl",
        "tool_budget",
        "model_budget",
        "context_compression",
    ):
        _assert_internal_imports(
            (PACKAGE / "extensions" / "builtin" / name).rglob("*.py"),
            allowed=(
                "dura_agent.core",
                "dura_agent.runtime.contracts",
                "dura_agent.runtime.storage",
                "dura_agent.runtime._async",
                "dura_agent.runtime.pipeline",
                "dura_agent.runtime.tools",
                "dura_agent.extensions.contracts",
                "dura_agent.extensions.registry",
                f"dura_agent.extensions.builtin.{name}",
            ),
        )


def test_builtin_tools_depend_only_on_contracts_and_tool_helpers() -> None:
    _assert_internal_imports(
        (PACKAGE / "extensions" / "builtin" / "tools").glob("*.py"),
        allowed=(
            "dura_agent.core.tools",
            "dura_agent.runtime.tools",
            "dura_agent.extensions.builtin.tools.echo",
            "dura_agent.extensions.builtin.tools.skills",
            "dura_agent.extensions.contracts",
            "dura_agent.core.profile",
        ),
    )


def test_profiles_only_load_configuration_not_extension_implementations() -> None:
    _assert_internal_imports(
        (PACKAGE / "profiles").rglob("*.py"),
        allowed=(
            "dura_agent.profiles",
            "dura_agent.core.profile",
            "dura_agent.core.session.models",
        ),
    )


def test_tools_and_skills_do_not_depend_on_runtime_assembly() -> None:
    _assert_internal_imports(
        (PACKAGE / "core" / "tools").rglob("*.py"),
        allowed=(
            "dura_agent.core.tools",
            "dura_agent.core._validation",
        ),
    )
    _assert_internal_imports(
        (PACKAGE / "runtime" / "tools").rglob("*.py"),
        allowed=(
            "dura_agent.core.tools",
            "dura_agent.core._validation",
            "dura_agent.runtime._async",
            "dura_agent.runtime.tools",
        ),
    )
    _assert_internal_imports(
        (PACKAGE / "extensions" / "builtin" / "tools" / "skills").rglob("*.py"),
        allowed=(
            "dura_agent.core.tools",
            "dura_agent.runtime.tools",
            "dura_agent.extensions.builtin.tools.skills",
            "dura_agent.core.profile",
            "dura_agent.profiles",
        ),
    )


def test_optional_features_live_under_their_extension_points() -> None:
    assert (PACKAGE / "extensions" / "builtin" / "tools" / "skills" / "__init__.py").is_file()
    assert not (PACKAGE / "tools" / "skills").exists()
    assert not (PACKAGE / "tools" / "builtin").exists()
    assert (PACKAGE / "extensions" / "builtin" / "tools" / "echo.py").is_file()
    assert not (PACKAGE / "extensions" / "skills").exists()
    assert not (PACKAGE / "skills").exists()
    for name in (
        "tools",
        "logging",
        "opentelemetry",
        "hitl",
        "tool_budget",
        "model_budget",
        "context_compression",
    ):
        assert (PACKAGE / "extensions" / "builtin" / name / "__init__.py").is_file()
    for name in ("builtin_tools", "logging", "opentelemetry"):
        assert not (PACKAGE / "extensions" / name).exists()
        assert not (PACKAGE / "extensions" / f"{name}.py").exists()
        assert not (PACKAGE / name).exists()
    assert not (PACKAGE / "extensions" / "builtin" / "human_input.py").exists()
    assert not (PACKAGE / "extensions" / "builtin" / "permissions").exists()
    for name in ("tool_budget", "model_budget"):
        assert not (PACKAGE / "extensions" / "builtin" / f"{name}.py").exists()
        assert (PACKAGE / "extensions" / "builtin" / name / "interceptor.py").is_file()
        assert not (PACKAGE / "extensions" / f"{name}.py").exists()
    assert not (PACKAGE / "extensions" / "builtin.py").exists()
    assert {path.name for path in (PACKAGE / "extensions").glob("*.py")} == {
        "__init__.py",
        "contracts.py",
        "registry.py",
    }


def test_adapters_implement_ports_without_importing_runtime_orchestration() -> None:
    _assert_internal_imports(
        (PACKAGE / "adapters").rglob("*.py"),
        allowed=(
            "dura_agent.core",
            "dura_agent.adapters",
            "dura_agent.runtime.contracts",
            "dura_agent.runtime.storage",
        ),
    )


def test_core_and_default_assembly_import_without_optional_telemetry() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import pkgutil
import sys
import dura_agent.core

for module in pkgutil.walk_packages(dura_agent.core.__path__, 'dura_agent.core.'):
    importlib.import_module(module.name)
assert not any(name.startswith((
    'dura_agent.runtime', 'dura_agent.extensions', 'dura_agent.profiles',
    'dura_agent.adapters', 'dura_agent.host', 'dura_agent.tools',
)) for name in sys.modules)

from dura_agent.runtime.execution.handler import build_operation_handler
assert not any(name.startswith((
    'dura_agent.extensions', 'dura_agent.profiles', 'dura_agent.tools',
    'dura_agent.adapters', 'dura_agent.host',
)) for name in sys.modules)

from dura_agent.extensions.builtin import default_extension_registry
from dura_agent.profiles import load_agent_profile
from dura_agent.composition import create_runtime

profile = load_agent_profile('.', 'example')
extensions = default_extension_registry().resolve_all(profile.extensions)
assert [item.id for item in extensions] == ['logging', 'hitl']
assert not any(name == 'opentelemetry' or name.startswith('opentelemetry.')
               for name in sys.modules)
""",
        ],
        cwd=PACKAGE.parents[1],
        check=True,
        capture_output=True,
        text=True,
    )


def test_core_profile_can_be_used_without_loading_files_or_extensions() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from dura_agent.core.profile import AgentProfile, ExtensionSpec, ResourceDocument
from dura_agent.core.session.models import ModelSettings
profile = AgentProfile(
    name="memory", system_prompt="Work", model=ModelSettings(name="chosen"),
    skills=(ResourceDocument(name="writer", content="Write clearly"),),
    extensions=(ExtensionSpec(id="logging", version="1"),),
)
assert profile.relative_path is None
assert profile.skills[0].relative_path is None
assert AgentProfile.model_validate_json(profile.model_dump_json()) == profile
assert not any(name.startswith((
    "dura_agent.profiles", "dura_agent.extensions", "dura_agent.runtime",
    "dura_agent.adapters", "dura_agent.host", "dura_agent.core.execution",
    "dura_agent.runtime.storage", "yaml", "opentelemetry",
)) for name in sys.modules)
""",
        ],
        cwd=PACKAGE.parents[1],
        check=True,
        capture_output=True,
        text=True,
    )


def _assert_internal_imports(
    paths: Iterable[Path],
    *,
    allowed: tuple[str, ...],
) -> None:
    paths = sorted(paths)
    assert paths, "architecture assertion must cover existing source files"
    violations: list[str] = []
    for path in paths:
        for imported in sorted(_imports(path)):
            if not imported.startswith("dura_agent"):
                continue
            if not _matches_any(imported, allowed):
                relative = path.relative_to(PACKAGE)
                violations.append(f"{relative}: {imported}")
    assert not violations, "invalid dependency direction:\n" + "\n".join(violations)


def _imports(path: Path) -> set[str]:
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                relative = f"{'.' * node.level}{node.module or ''}"
                imports.add(importlib.util.resolve_name(relative, package))
            elif node.module is not None:
                imports.add(node.module)
    return imports


def _module_name(path: Path) -> str:
    relative = path.relative_to(PACKAGE.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _matches_any(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == prefix or module.startswith(f"{prefix}.") for prefix in prefixes)
