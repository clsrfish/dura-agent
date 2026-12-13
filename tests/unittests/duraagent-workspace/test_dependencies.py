"""Package-level import dependency directions."""

import ast
from importlib.util import resolve_name

import pytest

from tests._support.paths import HARNESS_SUPPORT, ROOT, TESTS
from tests._support.spec import spec

PACKAGES = ROOT / "packages"
HARNESS = PACKAGES / "duraagent-harness" / "src" / "duraagent" / "harness"
SERVICE = PACKAGES / "duraagent-services" / "src" / "duraagent" / "services"
PROTOCOL = PACKAGES / "duraagent-services-protocol" / "src" / "duraagent" / "services" / "protocol"
CLIENT = PACKAGES / "duraagent-clients-cli" / "src" / "duraagent" / "clients" / "cli"
PURE_HARNESS = TESTS / "unittests" / "duraagent-harness"
CLIENT_CHECKS = (
    TESTS / "unittests" / "duraagent-clients-cli",
    TESTS / "integration" / "duraagent-clients-cli",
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


@spec(
    given="duraagent-harness source modules",
    when="imports are inspected",
    then="find no dependencies on host, client, or concrete adapter packages",
)
def test_harness_does_not_import_host_clients_or_concrete_adapters():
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


@spec(
    given="inner package layers",
    when="imports are inspected",
    then="reject any dependency on outer execution or test driver packages",
)
@pytest.mark.parametrize(
    ("layer", "forbidden"),
    [
        pytest.param(
            "domain",
            (
                "duraagent.harness.runtime",
                "duraagent.harness.extensions",
                "duraagent.harness.codec",
                "duraagent.harness.testing",
                "asyncio",
            ),
            id="domain",
        ),
        pytest.param("runtime", ("duraagent.harness.testing",), id="runtime"),
    ],
)
def test_inner_layers_do_not_depend_on_execution_or_test_drivers(layer, forbidden):
    imports = dependencies(HARNESS / layer, f"duraagent.harness.{layer}")
    violations = {
        path: sorted(
            name for name in names if any(within(name, boundary) for boundary in forbidden)
        )
        for path, names in imports.items()
    }
    assert not any(violations.values()), f"Inner layer depends outward: {violations}"


@spec(
    given="duraagent-harness-extensions-builtin source modules",
    when="imports are inspected",
    then="find no dependencies on Service or client packages",
)
def test_builtin_does_not_depend_on_service_or_clients():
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


@spec(
    given="duraagent-harness-extensions-providers source modules",
    when="imports are inspected",
    then="depend only on Harness and httpx",
)
def test_providers_extension_does_not_depend_on_service_clients_or_other_extensions():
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


@spec(
    given="duraagent-harness-extensions-github-copilot source modules",
    when="imports are inspected",
    then="depend on Harness without outer DuraAgent packages",
)
def test_copilot_extension_does_not_depend_on_service_clients_or_builtin():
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


@spec(
    given="duraagent-harness-extensions-workspace source modules",
    when="imports are inspected",
    then="depend only on Harness and the Python standard library",
)
def test_workspace_extension_does_not_depend_on_service_clients_or_other_extensions():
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


@spec(
    given="duraagent-harness-extensions-mcp source modules",
    when="imports are inspected",
    then="depend only on Harness, httpx, and the Python standard library",
)
def test_mcp_extension_does_not_depend_on_service_clients_or_other_extensions():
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


@spec(
    given="duraagent-services interface modules",
    when="imports are inspected",
    then="delegate inward without host composition or infrastructure dependencies",
)
def test_service_interfaces_delegate_inward_without_host_or_infrastructure_dependencies():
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


@spec(
    given="Service and services-protocol modules",
    when="imports are inspected",
    then="follow inward dependency directions only",
)
def test_service_and_protocol_do_not_import_outer_implementations():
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


@spec(
    given="Service application modules",
    when="imports are inspected",
    then="depend only on inward contracts rather than interfaces or concrete adapters",
)
def test_service_application_is_independent_of_interfaces_and_concrete_adapters():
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


@spec(
    given="client packages and client tests",
    when="imports are inspected",
    then="find no dependencies on Harness or Service implementation modules",
)
@pytest.mark.parametrize(
    ("root", "package"),
    [
        (CLIENT, "duraagent.clients.cli"),
        (TESTS, "tests"),
    ],
)
def test_clients_do_not_depend_on_harness_or_service_implementation_objects(root, package):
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


@spec(
    given="relative and aliased outward imports in Python source",
    when="dependency evidence is collected",
    then="detect every outward dependency",
)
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
    root = tmp_path / "nested"
    root.mkdir()
    (root / "module.py").write_text(source)
    imports = dependencies(tmp_path, "duraagent.harness.domain")
    assert any(within(name, "duraagent.harness.runtime") for name in imports["nested/module.py"])


@spec(
    given="inward imports and similarly named third-party packages",
    when="dependency evidence is collected",
    then="accept valid imports without false positives",
)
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
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "__init__.py").write_text(source)
    imports = dependencies(tmp_path, "duraagent.harness.domain")
    assert not any(
        within(name, "duraagent.harness.runtime") for names in imports.values() for name in names
    )


@spec(
    given="pure Harness contract tests and shared fixtures",
    when="imports are inspected",
    then="find no imports of outer workspace packages",
)
def test_pure_harness_contracts_and_shared_fixtures_do_not_import_outer_packages():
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


@spec(
    given="missing or empty package directories",
    when="architecture dependency checks run",
    then="fail rather than reporting false conformance",
)
def test_missing_or_empty_packages_cannot_count_as_architecture_conformance(tmp_path):
    with pytest.raises(AssertionError, match="Missing required package"):
        dependencies(tmp_path / "missing", "service")
    with pytest.raises(AssertionError, match="Missing implementation"):
        dependencies(tmp_path, "service")
