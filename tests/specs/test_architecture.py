"""Repository-wide architecture contracts, separate from product behavior acceptance."""

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

from duraagent.harness.domain import (
    Event,
    SessionRepository,
    ToolProposal,
    ToolResponse,
)

PACKAGES = Path(__file__).resolve().parents[2] / "packages"
HARNESS = PACKAGES / "duraagent-harness" / "src" / "duraagent" / "harness"
SERVICE = PACKAGES / "duraagent-services" / "src" / "duraagent" / "services"
PROTOCOL = PACKAGES / "duraagent-services-protocol" / "src" / "duraagent" / "services" / "protocol"
CLIENT = PACKAGES / "duraagent-clients-cli" / "src" / "duraagent" / "clients" / "cli"
SPECS = Path(__file__).parent


def dependencies(root, package, files=None):
    assert root.is_dir(), f"Missing required package: {package}"
    imports = {}
    for path in sorted(root.rglob("*.py") if files is None else files):
        owner = ".".join((package, *path.parent.relative_to(root).parts))
        names = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), owner)
                names.update((module, *(f"{module}.{alias.name}" for alias in node.names)))
            elif isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
        imports[path.relative_to(root).as_posix()] = names
    assert imports, f"Missing implementation: {package}"
    return imports


def within(name, package):
    return name == package or name.startswith(f"{package}.")


@pytest.mark.spec("CAL-001")
def test_model_and_tool_calls_have_independent_domain_rules():
    """Given both entities, when inspected, then each owns its rules without a common base."""
    module = ast.parse((HARNESS / "domain/entities.py").read_text())
    entities = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
    assert set(entities) == {"ModelCall", "ToolCall"}
    public = ast.parse((HARNESS / "domain/__init__.py").read_text())
    exports = next(
        node.value
        for node in public.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    )
    assert "Call" not in ast.literal_eval(exports)
    for entity in entities.values():
        assert not entity.bases, f"{entity.name} must not inherit a shared Call abstraction"
        assert "_check_transition" in {
            node.name for node in entity.body if isinstance(node, ast.FunctionDef)
        }
    model_attributes = {
        node.attr for node in ast.walk(entities["ModelCall"]) if isinstance(node, ast.Attribute)
    }
    assert not model_attributes & {
        "model_call_id",
        "proposal_id",
        "result_schema",
        "expires_at",
        "received_at",
    }
    tool_attributes = {
        node.attr for node in ast.walk(entities["ToolCall"]) if isinstance(node, ast.Attribute)
    }
    assert not tool_attributes & {"content", "tool_calls"}


@pytest.mark.spec("ARC-001")
@pytest.mark.architecture("Harness", "Infrastructure port", "Infrastructure adapter")
@pytest.mark.diagram("architecture/layers.component:harness")
def test_harness_owns_agent_semantics_without_concrete_infrastructure_or_service_code():
    """Given the Harness artifact, when inspecting its ownership, then outer adapters are absent."""
    root = HARNESS
    imports = dependencies(root, "duraagent.harness")
    forbidden_surfaces = {
        "application",
        "infrastructure",
        "interfaces",
        "bootstrap.py",
        "__main__.py",
    }
    misplaced = sorted(name for name in imports if name.split("/")[0] in forbidden_surfaces)
    external = (
        "duraagent.services",
        "duraagent.clients",
        "duraagent.harness.infrastructure",
        "duraagent.harness.interfaces",
        "duraagent.harness.bootstrap",
        "sqlite3",
        "litellm",
        "httpx",
        "aiohttp",
        "fastapi",
        "starlette",
        "websockets",
        "uvicorn",
    )
    coupled = {
        path: sorted(
            name
            for name in names
            if any(within(name, item) for item in external)
            or (
                within(name, "duraagent.harness.extensions")
                and not within(name, "duraagent.harness.extensions.api")
            )
        )
        for path, names in imports.items()
    }
    coupled = {path: names for path, names in coupled.items() if names}
    assert not misplaced and not coupled, (
        f"Harness owns outer-layer code: {misplaced}; "
        f"concrete/service/client dependencies: {coupled}"
    )


@pytest.mark.spec("ARC-001")
@pytest.mark.architecture("Harness", "Runtime")
@pytest.mark.diagram("architecture/layers.component:harness")
@pytest.mark.parametrize(
    ("layer", "forbidden"),
    [
        (
            "domain",
            (
                "duraagent.harness.runtime",
                "duraagent.harness.extensions",
                "duraagent.harness.codec",
                "duraagent.harness.testing",
                "asyncio",
            ),
        ),
        ("runtime", ("duraagent.harness.testing",)),
    ],
)
def test_inner_layers_do_not_depend_on_execution_or_test_drivers(layer, forbidden):
    """Given an inner layer, when inspecting imports, then outer concerns stay outside."""
    imports = dependencies(HARNESS / layer, f"duraagent.harness.{layer}")
    violations = {
        path: sorted(
            name for name in names if any(within(name, boundary) for boundary in forbidden)
        )
        for path, names in imports.items()
    }
    assert not any(violations.values()), f"Inner layer depends outward: {violations}"


@pytest.mark.spec("EVT-001")
@pytest.mark.terms("Event")
@pytest.mark.diagram("harness/domain/records.class:events")
def test_domain_event_types_use_the_event_suffix():
    """Given domain Event types, when inspecting their names, then every type ends in Event."""
    event_types = set()
    pending = [Event]
    while pending:
        event_type = pending.pop()
        if event_type in event_types:
            continue
        event_types.add(event_type)
        pending.extend(event_type.__subclasses__())
    domain_events = {
        event_type
        for event_type in event_types
        if within(event_type.__module__, "duraagent.harness.domain")
    }
    assert len(domain_events) > 1
    assert all(event_type.__name__.endswith("Event") for event_type in domain_events)


@pytest.mark.spec("EVT-001")
@pytest.mark.parametrize("value_type", [ToolProposal, ToolResponse])
def test_reports_and_proposals_are_not_events(value_type):
    """Given a proposed value, when inspecting its type, then it is not an Event."""
    assert not issubclass(value_type, Event)
    assert not value_type.__name__.endswith("Event")


@pytest.mark.spec("ARC-005", "RUN-004")
def test_core_does_not_own_inquiry_or_interruption_domain_records():
    """Given core types, when inspected, then inquiry and interruption add no domain records."""
    forbidden = {
        "QuestionEvent",
        "AnswerEvent",
        "PrerequisitesRequiredEvent",
        "OutcomeUnresolvedEvent",
        "OutcomeConfirmation",
    }
    definitions = {
        node.name
        for path in (PACKAGES / "duraagent-harness/src/duraagent/harness/domain").rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.ClassDef)
    }
    assert not definitions & forbidden, (
        f"Superseded core contracts remain: {sorted(definitions & forbidden)}"
    )


@pytest.mark.spec("ARC-005")
@pytest.mark.architecture("Builtin extension")
@pytest.mark.diagram("architecture/packages.component:builtin")
def test_builtin_depends_only_on_public_harness_and_has_no_reverse_import():
    """Given builtin, when inspecting imports, then it is independent of the host and clients."""
    root = (
        PACKAGES / "duraagent-harness-extensions-builtin/src/duraagent/harness/extensions/builtin"
    )
    files = list(root.rglob("*.py"))
    assert files, "The agreed builtin distribution has not been implemented"
    allowed = {
        "duraagent.harness.domain",
        "duraagent.harness.runtime",
        "duraagent.harness.extensions.api",
    }
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("duraagent."):
                assert node.module in allowed or node.level, (
                    f"Builtin must use public Harness contracts: {node.module}"
                )
            elif isinstance(node, ast.Import):
                assert not any(name.name.startswith("duraagent.") for name in node.names), (
                    "Builtin imports must explicitly select a public Harness contract"
                )
    core = PACKAGES / "duraagent-harness/src/duraagent/harness"
    for path in core.rglob("*.py"):
        assert "duraagent.harness.extensions.builtin" not in path.read_text()


@pytest.mark.spec("ARC-001")
@pytest.mark.architecture("Session repository")
@pytest.mark.diagram("architecture/layers.component:repository")
def test_domain_repository_contract_does_not_own_execution_coordination():
    """Given the Session repository, when inspecting its contract, then execution stays outside."""
    assert callable(SessionRepository.create_session)
    assert callable(SessionRepository.read_history)
    assert not any(
        hasattr(SessionRepository, operation)
        for operation in ("append", "enqueue", "acquire_run", "read_tool_call", "read_snapshot")
    )


@pytest.mark.spec("ARC-002")
@pytest.mark.architecture("Service", "Infrastructure adapter", "Client protocol")
@pytest.mark.diagram("architecture/layers.component:service")
def test_service_hosts_harness_and_owns_an_independently_usable_client_contract():
    """Given a Service, when inspecting imports, then it uses Harness and owns a pure contract."""
    root = SERVICE
    imports = dependencies(root, "duraagent.services")
    assert any(within(name, "duraagent.harness") for names in imports.values() for name in names), (
        "Service must depend on the Harness rather than implement a separate agent engine"
    )
    assert not any(
        within(name, "duraagent.clients") for names in imports.values() for name in names
    ), "Service must not depend on a concrete Client"
    for path, names in dependencies(PROTOCOL, "duraagent.services.protocol").items():
        forbidden = {
            name
            for name in names
            if within(name, "duraagent.harness")
            or within(name, "duraagent.clients")
            or (
                within(name, "duraagent.services")
                and not within(name, "duraagent.services.protocol")
            )
            or within(name, "aiohttp")
            or within(name, "litellm")
        }
        assert not forbidden, f"Client protocol loads implementation objects: {path}: {forbidden}"


@pytest.mark.spec("ARC-002")
@pytest.mark.architecture("Service", "Client protocol", "Infrastructure adapter")
@pytest.mark.diagram("architecture/layers.component:service")
def test_service_application_is_independent_of_interfaces_and_concrete_adapters():
    """Given service use cases, when checking dependencies, then only inward contracts are used."""
    imports = dependencies(SERVICE / "application", "duraagent.services.application")
    outer = (
        "duraagent.services.interfaces",
        "duraagent.services.infrastructure",
        "duraagent.services.bootstrap",
        "duraagent.clients",
        "aiohttp",
        "httpx",
        "sqlite3",
        "litellm",
    )
    forbidden = {
        path: sorted(name for name in names if any(within(name, boundary) for boundary in outer))
        for path, names in imports.items()
    }
    assert not any(forbidden.values()), f"Service application depends outward: {forbidden}"
    assert any(
        within(name, "duraagent.harness.runtime") for names in imports.values() for name in names
    )
    interface_imports = dependencies(SERVICE / "interfaces", "duraagent.services.interfaces")
    assert any(
        within(name, "duraagent.services.application.runtime")
        for names in interface_imports.values()
        for name in names
    ), "Transport must delegate to service use cases"


@pytest.mark.spec("ARC-003")
@pytest.mark.architecture("Client", "Client protocol", "Client connection")
@pytest.mark.diagram("architecture/layers.component:clients")
@pytest.mark.parametrize(
    ("root", "package"),
    [
        (CLIENT, "duraagent.clients.cli"),
        (SPECS.parent / "clients", "tests.clients"),
    ],
)
def test_clients_do_not_depend_on_harness_or_service_implementation_objects(root, package):
    """Given Client code or regressions, when inspecting imports, then only contracts cross."""
    imports = dependencies(root, package)
    forbidden = {
        path: sorted(
            name
            for name in names
            if within(name, "duraagent.harness")
            or (
                within(name, "duraagent.services")
                and not within(name, "duraagent.services.protocol")
            )
            or within(name, "sqlite3")
            or within(name, "litellm")
        )
        for path, names in imports.items()
    }
    forbidden = {path: names for path, names in forbidden.items() if names}
    assert not forbidden, f"Clients bypass the Service protocol boundary: {forbidden}"


@pytest.mark.spec("ARC-001", "ARC-002", "ARC-003")
@pytest.mark.architecture("Harness", "Service", "Client")
def test_common_namespace_does_not_eagerly_load_product_boundaries():
    """Given the namespace root, when imported alone, then product boundaries remain unloaded."""
    for source in PACKAGES.glob("*/src"):
        for namespace in (
            "duraagent",
            "duraagent/harness",
            "duraagent/harness/extensions",
            "duraagent/services",
            "duraagent/clients",
        ):
            assert not (source / namespace / "__init__.py").exists()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.modules['duraagent.harness'] = None; "
            "sys.modules['duraagent.services'] = None; "
            "sys.modules['duraagent.clients'] = None; "
            "import duraagent; assert duraagent.__file__ is None",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert (HARNESS / "py.typed").is_file()


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "import duraagent.harness.runtime",
        "from duraagent.harness import runtime",
        "from duraagent.harness.runtime import create_runtime",
        "from ...runtime import create_runtime",
        "from ... import runtime as renamed",
    ],
)
def test_dependency_evidence_includes_relative_and_aliased_imports(tmp_path, source):
    """Given an outward import spelling, when collecting evidence, then its owner is retained."""
    root = tmp_path / "nested"
    root.mkdir()
    (root / "module.py").write_text(source)
    imports = dependencies(tmp_path, "duraagent.harness.domain")
    assert any(within(name, "duraagent.harness.runtime") for name in imports["nested/module.py"])


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "from .. import value_objects",
        "from ..value_objects import ModelSettings",
        "import duraagent.harness.runtime_helpers",
    ],
)
def test_dependency_evidence_distinguishes_inward_and_similarly_named_imports(tmp_path, source):
    """Given an inward or similarly named import, when checked, then no outward edge is invented."""
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "__init__.py").write_text(source)
    imports = dependencies(tmp_path, "duraagent.harness.domain")
    assert not any(
        within(name, "duraagent.harness.runtime") for names in imports.values() for name in names
    )


@pytest.mark.spec("ARC-001", "ARC-004")
@pytest.mark.architecture("Harness")
@pytest.mark.diagram("architecture/layers.component:harness")
def test_pure_harness_contracts_and_shared_fixtures_do_not_import_outer_packages():
    """Given Harness scenarios, when checking fixtures, then no outer package is required."""
    imports = dependencies(
        SPECS,
        "tests.specs",
        files=[SPECS / "conftest.py", *(SPECS / "harness").rglob("*.py")],
    )
    forbidden = {
        path: sorted(
            name
            for name in names
            if (within(name, "duraagent") and not within(name, "duraagent.harness"))
            or (
                within(name, "duraagent.harness.extensions")
                and not within(name, "duraagent.harness.extensions.api")
            )
            or any(within(name, item) for item in ("aiohttp", "litellm", "sqlite3"))
        )
        for path, names in imports.items()
    }
    assert not any(forbidden.values()), (
        f"Pure Harness acceptance depends on outer packages: {forbidden}"
    )


@pytest.mark.spec("GOV-001")
def test_missing_or_empty_packages_cannot_count_as_architecture_conformance(tmp_path):
    """Given absent implementation, when collecting structure, then reject vacuous acceptance."""
    with pytest.raises(AssertionError, match="Missing required package"):
        dependencies(tmp_path / "missing", "service")
    with pytest.raises(AssertionError, match="Missing implementation"):
        dependencies(tmp_path, "service")
