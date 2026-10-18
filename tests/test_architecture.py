import ast
import importlib.util
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from dura_agent.core.storage import EventEnvelope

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
        "_async.py",
        "_validation.py",
        "events.py",
        "profile.py",
        "model.py",
        "operations.py",
        "approval.py",
        "execution.py",
        "storage.py",
    }
    assert {
        path.name for path in core.iterdir() if path.is_dir() and path.name != "__pycache__"
    } == {
        "session",
        "tools",
    }
    from dura_agent.core.events import ExtensionArtifact
    from dura_agent.core.model import ModelProvider, ModelRequest, ModelResponse, ModelSettings
    from dura_agent.core.profile import AgentProfile, ExtensionSpec, ResourceDocument
    from dura_agent.core.storage import RuntimeStore, ToolExecutionStore

    for module, definitions in (
        ("events", (ExtensionArtifact,)),
        ("model", (ModelProvider, ModelRequest, ModelResponse, ModelSettings)),
        ("profile", (AgentProfile, ExtensionSpec, ResourceDocument)),
        ("storage", (EventEnvelope, RuntimeStore, ToolExecutionStore)),
    ):
        assert all(item.__module__ == f"dura_agent.core.{module}" for item in definitions)


def test_tool_mechanisms_share_one_core_package() -> None:
    assert not (PACKAGE / "tools").exists()
    assert not (PACKAGE / "core" / "tools.py").exists()
    assert {path.name for path in (PACKAGE / "core" / "tools").glob("*.py")} == {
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
        [PACKAGE / "core" / "_async.py"],
        allowed=(),
    )
    _assert_internal_imports(
        (
            PACKAGE / "core" / name
            for name in (
                "events.py",
                "approval.py",
                "operations.py",
                "model.py",
                "tools/contracts.py",
                "profile.py",
            )
        ),
        allowed=(
            "dura_agent.core.events",
            "dura_agent.core.approval",
            "dura_agent.core.operations",
            "dura_agent.core.model",
            "dura_agent.core.tools.contracts",
            "dura_agent.core._validation",
            "dura_agent.core.session.models",
        ),
    )


def test_session_storage_and_execution_depend_on_domain_models() -> None:
    _assert_internal_imports(
        (PACKAGE / "core" / "session").rglob("*.py"),
        allowed=(
            "dura_agent.core.approval",
            "dura_agent.core.events",
            "dura_agent.core.operations",
            "dura_agent.core.session",
            "dura_agent.core.model",
            "dura_agent.core.tools.contracts",
            "dura_agent.core.storage",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "core" / "storage.py"],
        allowed=(
            "dura_agent.core.operations",
            "dura_agent.core.events",
            "dura_agent.core.tools",
            "dura_agent.core.session",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "core" / "execution.py"],
        allowed=(
            "dura_agent.core.operations",
            "dura_agent.core.events",
            "dura_agent.core.approval",
            "dura_agent.core.session",
            "dura_agent.core.model",
            "dura_agent.core.storage",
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
            "dura_agent.runtime.observation",
            "dura_agent.runtime.model_context",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "runtime" / "model_context.py"],
        allowed=(
            "dura_agent.core.events",
            "dura_agent.core.model",
            "dura_agent.core.session",
            "dura_agent.core.operations",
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
            "dura_agent.runtime.observation",
        ),
    )
    for path in (PACKAGE / "runtime" / "execution").glob("*.py"):
        tree = ast.parse(path.read_text())
        assert not any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "ToolCall" for alias in node.names)
            for node in ast.walk(tree)
        ), f"internal tool execution must use Operation: {path.name}"


def test_host_only_assembles_environment_dependencies() -> None:
    _assert_internal_imports(
        (PACKAGE / "host").rglob("*.py"),
        allowed=(
            "dura_agent.core.storage",
            "dura_agent.core.model",
            "dura_agent.host",
        ),
    )
    _assert_internal_imports(
        [PACKAGE / "host" / "contracts.py"],
        allowed=("dura_agent.core.storage", "dura_agent.core.model"),
    )


def test_extension_infrastructure_and_observers_depend_only_on_contracts() -> None:
    _assert_internal_imports(
        (PACKAGE / "extensions").glob("*.py"),
        allowed=(
            "dura_agent.core",
            "dura_agent.extensions.contracts",
            "dura_agent.extensions.registry",
            "dura_agent.core.profile",
        ),
    )
    _assert_internal_imports(
        (PACKAGE / "extensions" / "builtin").glob("*.py"),
        allowed=(
            "dura_agent.core",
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
            "dura_agent.core.model",
        ),
    )


def test_tools_and_skills_do_not_depend_on_runtime_assembly() -> None:
    _assert_internal_imports(
        (PACKAGE / "core" / "tools").rglob("*.py"),
        allowed=(
            "dura_agent.core.tools",
            "dura_agent.core._async",
            "dura_agent.core._validation",
        ),
    )
    _assert_internal_imports(
        (PACKAGE / "extensions" / "builtin" / "tools" / "skills").rglob("*.py"),
        allowed=(
            "dura_agent.core.tools",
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


def test_adapters_implement_core_contracts_without_runtime_dependencies() -> None:
    _assert_internal_imports(
        (PACKAGE / "adapters").rglob("*.py"),
        allowed=("dura_agent.core", "dura_agent.adapters"),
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
from dura_agent.core.model import ModelSettings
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
    "dura_agent.core.storage", "yaml", "opentelemetry",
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
