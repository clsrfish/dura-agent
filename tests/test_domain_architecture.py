import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


def check_layer(root, package, forbidden):
    files = list(root.rglob("*.py"))
    assert files, f"Missing layer source: {root}"
    for path in files:
        owner = ".".join((package, *path.parent.relative_to(root).parts))
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), owner)
                names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            assert not any(
                name == boundary or name.startswith(f"{boundary}.")
                for name in names
                for boundary in forbidden
            ), f"{path} depends on an outer layer or concrete infrastructure"


def test_domain_has_no_outward_dependencies():
    root = Path(__file__).parents[1] / "src" / "duraagent" / "harness" / "domain"
    check_layer(
        root,
        "duraagent.harness.domain",
        (
            "duraagent.harness.application",
            "duraagent.harness.extensions",
            "duraagent.harness.infrastructure",
            "duraagent.harness.interfaces",
            "duraagent.harness.bootstrap",
            "duraagent.harness.__main__",
            "duraagent.harness.codec",
            "duraagent.harness.testing",
            "duraagent.clients",
            "duraagent.service",
            "sqlite3",
            "asyncio",
        ),
    )


def test_application_uses_ports_instead_of_concrete_infrastructure():
    root = Path(__file__).parents[1] / "src" / "duraagent" / "harness" / "application"
    check_layer(
        root,
        "duraagent.harness.application",
        (
            "duraagent.harness.infrastructure",
            "duraagent.harness.interfaces",
            "duraagent.harness.bootstrap",
            "duraagent.harness.__main__",
            "duraagent.harness.testing",
            "duraagent.clients",
            "duraagent.service",
            "sqlite3",
        ),
    )


@pytest.mark.parametrize("name", ["missing", "empty"])
def test_architecture_check_rejects_missing_layer_source(tmp_path, name):
    (tmp_path / "empty").mkdir()
    with pytest.raises(AssertionError, match="Missing layer source"):
        check_layer(tmp_path / name, "duraagent.harness.domain", ("duraagent.service",))


@pytest.mark.parametrize(
    "source",
    [
        "import duraagent.harness.application",
        "from duraagent.harness import application",
        "from duraagent.harness.application import create_runtime",
        "from ...application import create_runtime",
        "from ... import application as outer",
    ],
)
def test_architecture_check_rejects_nested_and_relative_outward_imports(tmp_path, source):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "module.py").write_text(source)
    with pytest.raises(AssertionError, match="outer layer"):
        check_layer(tmp_path, "duraagent.harness.domain", ("duraagent.harness.application",))


@pytest.mark.parametrize(
    "source",
    [
        "from .. import _values",
        "from .._values import ModelSettings",
        "import duraagent.harness.application_helpers",
    ],
)
def test_architecture_check_allows_inward_and_distinct_module_imports(tmp_path, source):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "__init__.py").write_text(source)
    check_layer(tmp_path, "duraagent.harness.domain", ("duraagent.harness.application",))
