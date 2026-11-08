"""Target product boundaries; failures expose migration gaps, not transport acceptance."""

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

PACKAGES = Path(__file__).resolve().parents[2] / "packages"
HARNESS = PACKAGES / "duraagent-harness" / "src" / "duraagent" / "harness"
SERVICE = PACKAGES / "duraagent-services" / "src" / "duraagent" / "services"
PROTOCOL = PACKAGES / "duraagent-services-protocol" / "src" / "duraagent" / "services" / "protocol"
CLIENT = PACKAGES / "duraagent-clients-cli" / "src" / "duraagent" / "clients" / "cli"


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


@pytest.mark.spec("ARC-001")
@pytest.mark.architecture("SDK", "Infrastructure port", "Infrastructure adapter")
@pytest.mark.diagram("architecture-overview:sdk")
def test_sdk_owns_agent_semantics_without_concrete_infrastructure_or_service_code():
    """Given the SDK artifact, when inspecting its ownership, then outer adapters are absent."""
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
        f"SDK owns outer-layer code: {misplaced}; concrete/service/client dependencies: {coupled}"
    )


@pytest.mark.spec("ARC-002")
@pytest.mark.architecture("Service", "Infrastructure adapter", "Client protocol")
@pytest.mark.diagram("architecture-overview:service")
def test_service_hosts_sdk_and_owns_an_independently_usable_client_contract():
    """Given a Service, when inspecting dependencies, then it uses SDK and owns a pure contract."""
    root = SERVICE
    imports = dependencies(root, "duraagent.services")
    assert any(within(name, "duraagent.harness") for names in imports.values() for name in names), (
        "Service must depend on the SDK rather than implement a separate agent engine"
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
@pytest.mark.diagram("architecture-overview:service")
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
@pytest.mark.diagram("architecture-overview:clients")
def test_clients_do_not_depend_on_sdk_or_service_implementation_objects():
    """Given a Client implementation, when inspecting imports, then only Service contracts cross."""
    imports = dependencies(CLIENT, "duraagent.clients.cli")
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
@pytest.mark.architecture("SDK", "Service", "Client")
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
def test_missing_or_empty_packages_cannot_count_as_architecture_conformance(tmp_path):
    """Given absent implementation, when collecting structure, then reject vacuous acceptance."""
    with pytest.raises(AssertionError, match="Missing required package"):
        dependencies(tmp_path / "missing", "service")
    with pytest.raises(AssertionError, match="Missing implementation"):
        dependencies(tmp_path, "service")
