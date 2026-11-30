"""Package-level import dependency directions."""

import ast
from importlib.util import resolve_name

import pytest

from tests._support.paths import HARNESS_SUPPORT, ROOT, TESTS

PACKAGES = ROOT / "packages"
HARNESS = PACKAGES / "duraagent-harness" / "src" / "duraagent" / "harness"
SERVICE = PACKAGES / "duraagent-services" / "src" / "duraagent" / "services"
PROTOCOL = PACKAGES / "duraagent-services-protocol" / "src" / "duraagent" / "services" / "protocol"
CLIENT = PACKAGES / "duraagent-clients-cli" / "src" / "duraagent" / "clients" / "cli"
WEB = PACKAGES / "duraagent-clients-web" / "src" / "duraagent" / "clients" / "web"
PURE_HARNESS = TESTS / "unittests" / "duraagent-harness"
CLIENT_CHECKS = (
    TESTS / "unittests" / "duraagent-clients-cli",
    TESTS / "unittests" / "duraagent-clients-web",
    TESTS / "integration" / "duraagent-clients-cli",
    TESTS / "integration" / "duraagent-clients-web",
    TESTS / "system" / "duraagent-clients-cli",
)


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


@pytest.mark.requirement("ARC-001")
@pytest.mark.architecture("Harness", "Infrastructure port", "Infrastructure adapter")
@pytest.mark.diagram("architecture/layers.component:harness")
def test_harness_does_not_import_host_clients_or_concrete_adapters():
    """Keep Harness imports independent of outer packages."""
    imports = dependencies(HARNESS, "duraagent.harness")
    external = (
        "duraagent.services",
        "duraagent.clients",
        "sqlite3",
        "litellm",
        "opentelemetry",
        "yaml",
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
    assert not coupled, f"Harness depends on outer packages: {coupled}"


@pytest.mark.requirement("ARC-001")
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
    """Reject dependencies from inner layers to outer layers."""
    imports = dependencies(HARNESS / layer, f"duraagent.harness.{layer}")
    violations = {
        path: sorted(
            name for name in names if any(within(name, boundary) for boundary in forbidden)
        )
        for path, names in imports.items()
    }
    assert not any(violations.values()), f"Inner layer depends outward: {violations}"


@pytest.mark.requirement("ARC-005")
@pytest.mark.architecture("Builtin extension")
@pytest.mark.diagram("architecture/packages.component:builtin")
def test_builtin_does_not_depend_on_service_or_clients():
    """Keep builtin independent of the Service host and clients."""
    root = (
        PACKAGES / "duraagent-harness-extensions-builtin/src/duraagent/harness/extensions/builtin"
    )
    imports = dependencies(root, "duraagent.harness.extensions.builtin")
    forbidden = {
        path: sorted(
            name
            for name in names
            if within(name, "duraagent.services")
            or within(name, "duraagent.clients")
            or within(name, "duraagent.harness.extensions.github_copilot")
            or within(name, "duraagent.harness.extensions.providers")
            or within(name, "litellm")
        )
        for path, names in imports.items()
    }
    assert not any(forbidden.values()), f"Builtin depends on host or clients: {forbidden}"


@pytest.mark.requirement("ARC-001", "ARC-004", "MOD-003")
@pytest.mark.architecture("Concrete extension", "Harness", "Infrastructure adapter")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_providers_extension_does_not_depend_on_service_clients_or_other_extensions():
    """Keep the providers package dependent only on Harness and httpx."""
    root = PACKAGES / (
        "duraagent-harness-extensions-providers/src/duraagent/harness/extensions/providers"
    )
    imports = dependencies(root, "duraagent.harness.extensions.providers")
    forbidden = (
        "duraagent.services",
        "duraagent.clients",
        "duraagent.harness.extensions.builtin",
        "duraagent.harness.extensions.github_copilot",
        "duraagent.harness.extensions.workspace",
        "litellm",
    )
    violations = {
        path: sorted(name for name in names if any(within(name, item) for item in forbidden))
        for path, names in imports.items()
    }
    assert not any(violations.values()), f"Providers depend on outer packages: {violations}"


@pytest.mark.requirement("ARC-001", "ARC-004", "MOD-003")
@pytest.mark.architecture("Concrete extension", "Harness", "Infrastructure adapter")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_copilot_extension_does_not_depend_on_service_clients_or_builtin():
    """Allow the provider package to depend on Harness, not outer DuraAgent packages."""
    root = PACKAGES / (
        "duraagent-harness-extensions-github-copilot/src/duraagent/harness/extensions/github_copilot"
    )
    imports = dependencies(root, "duraagent.harness.extensions.github_copilot")
    forbidden = (
        "duraagent.services",
        "duraagent.clients",
        "duraagent.harness.extensions.builtin",
    )
    violations = {
        path: sorted(name for name in names if any(within(name, item) for item in forbidden))
        for path, names in imports.items()
    }
    assert not any(violations.values()), f"Provider depends on outer packages: {violations}"


@pytest.mark.requirement("ARC-001", "ARC-004")
@pytest.mark.architecture("Concrete extension", "Harness")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_workspace_extension_does_not_depend_on_service_clients_or_other_extensions():
    """Keep the workspace tools extension dependent only on Harness and stdlib."""
    root = PACKAGES / (
        "duraagent-harness-extensions-workspace/src/duraagent/harness/extensions/workspace"
    )
    imports = dependencies(root, "duraagent.harness.extensions.workspace")
    forbidden = (
        "duraagent.services",
        "duraagent.clients",
        "duraagent.harness.extensions.builtin",
        "duraagent.harness.extensions.github_copilot",
    )
    violations = {
        path: sorted(name for name in names if any(within(name, item) for item in forbidden))
        for path, names in imports.items()
    }
    assert not any(violations.values()), (
        f"Workspace extension depends on outer packages: {violations}"
    )


@pytest.mark.requirement("ARC-001", "ARC-004")
@pytest.mark.architecture("Concrete extension", "Harness")
@pytest.mark.diagram("architecture/packages.component:dependencies")
def test_mcp_extension_does_not_depend_on_service_clients_or_other_extensions():
    """Keep the MCP client extension dependent only on Harness, httpx, and stdlib."""
    root = PACKAGES / ("duraagent-harness-extensions-mcp/src/duraagent/harness/extensions/mcp")
    imports = dependencies(root, "duraagent.harness.extensions.mcp")
    forbidden = (
        "duraagent.services",
        "duraagent.clients",
        "duraagent.harness.extensions.builtin",
        "duraagent.harness.extensions.github_copilot",
        "duraagent.harness.extensions.providers",
        "duraagent.harness.extensions.workspace",
    )
    violations = {
        path: sorted(name for name in names if any(within(name, item) for item in forbidden))
        for path, names in imports.items()
    }
    assert not any(violations.values()), f"MCP extension depends on outer packages: {violations}"


@pytest.mark.requirement("ARC-002")
@pytest.mark.architecture(
    "Service", "Service interfaces", "Service application", "Service protocol"
)
@pytest.mark.diagram("architecture/layers.component:service")
def test_service_interfaces_delegate_inward_without_host_or_infrastructure_dependencies():
    """Keep host composition and direct Runtime dependencies out of endpoints."""
    imports = dependencies(SERVICE / "interfaces", "duraagent.services.interfaces")
    forbidden = (
        "duraagent.harness",
        "duraagent.services.bootstrap",
        "duraagent.services.infrastructure",
        "duraagent.clients",
    )
    violations = {
        path: sorted(
            name for name in names if any(within(name, boundary) for boundary in forbidden)
        )
        for path, names in imports.items()
    }
    assert not any(violations.values()), f"Interfaces bypass application use cases: {violations}"


@pytest.mark.requirement("ARC-002")
@pytest.mark.architecture("Service", "Infrastructure adapter", "Service protocol")
@pytest.mark.diagram("architecture/layers.component:service")
def test_service_and_protocol_do_not_import_outer_implementations():
    """Check Service and protocol imports follow inward dependency directions."""
    imports = dependencies(SERVICE, "duraagent.services")
    assert not any(
        within(name, "duraagent.clients")
        or within(name, "litellm")
        or within(name, "opentelemetry")
        or (
            within(name, "duraagent.harness.extensions")
            and not within(name, "duraagent.harness.extensions.api")
        )
        for names in imports.values()
        for name in names
    ), "Service must not depend on a concrete Client or extension"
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
            or any(
                within(name, boundary)
                for boundary in (
                    "aiohttp",
                    "httpx",
                    "http",
                    "urllib",
                    "websockets",
                    "json",
                    "jsonschema",
                    "litellm",
                    "opentelemetry",
                )
            )
        }
        assert not forbidden, (
            f"Service data contracts depend on implementation: {path}: {forbidden}"
        )


@pytest.mark.requirement("ARC-002")
@pytest.mark.architecture(
    "Service", "Service application", "Service protocol", "Infrastructure adapter"
)
@pytest.mark.diagram("architecture/layers.component:service")
def test_service_application_is_independent_of_interfaces_and_concrete_adapters():
    """Keep Service use cases dependent on inward contracts."""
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


@pytest.mark.requirement("ARC-003")
@pytest.mark.architecture("Client", "Service protocol", "Client connection")
@pytest.mark.diagram("architecture/layers.component:clients")
@pytest.mark.parametrize(
    ("root", "package"),
    [
        (CLIENT, "duraagent.clients.cli"),
        (WEB, "duraagent.clients.web"),
        (TESTS, "tests"),
    ],
)
def test_clients_do_not_depend_on_harness_or_service_implementation_objects(root, package):
    """Keep client code and tests independent of Harness and Service implementations."""
    files = (
        [
            *(path for directory in CLIENT_CHECKS for path in directory.rglob("*.py")),
            TESTS / "_support" / "cli_resources.py",
        ]
        if root == TESTS
        else None
    )
    imports = dependencies(root, package, files=files)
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
            or within(name, "opentelemetry")
        )
        for path, names in imports.items()
    }
    forbidden = {path: names for path, names in forbidden.items() if names}
    assert not forbidden, f"Clients bypass the Service protocol boundary: {forbidden}"


@pytest.mark.requirement("ARC-003")
def test_web_does_not_depend_on_the_cli_client():
    """Keep Web transport independent of CLI internals."""
    imports = dependencies(WEB, "duraagent.clients.web")
    assert not any(
        within(name, "duraagent.clients.cli") for names in imports.values() for name in names
    )


@pytest.mark.requirement("GOV-001")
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
    """Recognize outward dependencies across supported import spellings."""
    root = tmp_path / "nested"
    root.mkdir()
    (root / "module.py").write_text(source)
    imports = dependencies(tmp_path, "duraagent.harness.domain")
    assert any(within(name, "duraagent.harness.runtime") for name in imports["nested/module.py"])


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "from .. import value_objects",
        "from ..value_objects import ModelSettings",
        "import duraagent.harness.runtime_helpers",
        "reference = 'duraagent.harness.runtime'",
    ],
)
def test_dependency_evidence_distinguishes_inward_and_similarly_named_imports(tmp_path, source):
    """Accept inward imports and avoid confusing similarly named packages."""
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "__init__.py").write_text(source)
    imports = dependencies(tmp_path, "duraagent.harness.domain")
    assert not any(
        within(name, "duraagent.harness.runtime") for names in imports.values() for name in names
    )


@pytest.mark.requirement("ARC-001", "ARC-004")
@pytest.mark.architecture("Harness")
@pytest.mark.diagram("architecture/layers.component:harness")
def test_pure_harness_contracts_and_shared_fixtures_do_not_import_outer_packages():
    """Keep pure Harness scenarios and fixtures independent of outer packages."""
    imports = dependencies(
        TESTS,
        "tests",
        files=[
            *PURE_HARNESS.rglob("*.py"),
            *(TESTS / name for name in HARNESS_SUPPORT),
        ],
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
            or any(
                within(name, item)
                for item in ("aiohttp", "litellm", "sqlite3", "opentelemetry", "yaml", "httpx")
            )
        )
        for path, names in imports.items()
    }
    assert not any(forbidden.values()), (
        f"Pure Harness contracts depend on outer packages: {forbidden}"
    )


@pytest.mark.requirement("GOV-001")
def test_missing_or_empty_packages_cannot_count_as_architecture_conformance(tmp_path):
    """Fail dependency checks when the implementation being checked is missing."""
    with pytest.raises(AssertionError, match="Missing required package"):
        dependencies(tmp_path / "missing", "service")
    with pytest.raises(AssertionError, match="Missing implementation"):
        dependencies(tmp_path, "service")
