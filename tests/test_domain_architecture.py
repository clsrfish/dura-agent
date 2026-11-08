import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


def check_layer(root, package, forbidden, files=None):
    for path in root.rglob("*.py") if files is None else files:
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
    root = Path(__file__).parents[1] / "src" / "dura_agent" / "domain"
    check_layer(
        root,
        "dura_agent.domain",
        (
            "dura_agent.application",
            "dura_agent.extensions",
            "dura_agent.infrastructure",
            "dura_agent.interfaces",
            "dura_agent.bootstrap",
            "dura_agent.__main__",
            "dura_agent.codec",
            "dura_agent.testing",
            "dura_agent_client",
            "sqlite3",
            "asyncio",
        ),
    )


def test_application_uses_ports_instead_of_concrete_infrastructure():
    root = Path(__file__).parents[1] / "src" / "dura_agent" / "application"
    check_layer(
        root,
        "dura_agent.application",
        (
            "dura_agent.infrastructure",
            "dura_agent.interfaces",
            "dura_agent.bootstrap",
            "dura_agent.__main__",
            "dura_agent.testing",
            "dura_agent_client",
            "sqlite3",
        ),
    )


def test_interfaces_do_not_depend_on_process_bootstrap_or_concrete_infrastructure():
    root = Path(__file__).parents[1] / "src" / "dura_agent" / "interfaces"
    check_layer(
        root,
        "dura_agent.interfaces",
        (
            "dura_agent.infrastructure",
            "dura_agent.bootstrap",
            "dura_agent.__main__",
            "dura_agent_client",
            "sqlite3",
        ),
    )


def test_clients_only_import_the_public_interaction_protocol_from_the_core():
    root = Path(__file__).parents[1] / "src" / "dura_agent_client"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "dura_agent" or module.startswith("dura_agent."):
                    assert module in {"dura_agent.interfaces", "dura_agent.interfaces.protocol"}
                    assert {alias.name for alias in node.names} <= {
                        "RuntimeProtocol",
                        "SessionView",
                        "SessionState",
                        "HistoryItem",
                        "Json",
                        "Outcome",
                        "RequestError",
                        "RequestErrorCode",
                        "RequestErrorView",
                    }
            elif isinstance(node, ast.Import):
                assert not any(
                    alias.name == "dura_agent" or alias.name.startswith("dura_agent.")
                    for alias in node.names
                )


def test_interaction_contracts_do_not_import_core_implementations():
    root = Path(__file__).parents[1] / "src" / "dura_agent" / "interfaces"
    check_layer(
        root,
        "dura_agent.interfaces",
        (
            "dura_agent.application",
            "dura_agent.domain",
            "dura_agent.extensions",
            "dura_agent.infrastructure",
            "dura_agent.codec",
            "dura_agent.testing",
            "dura_agent.bootstrap",
            "dura_agent.__main__",
            "dura_agent.interfaces.runtime",
            "dura_agent_client",
        ),
        files=[root / "__init__.py", root / "protocol.py"],
    )


@pytest.mark.parametrize(
    "source",
    [
        "import dura_agent.application",
        "from dura_agent import application",
        "from dura_agent.application import create_runtime",
        "from ...application import create_runtime",
        "from ... import application as outer",
    ],
)
def test_architecture_check_rejects_nested_and_relative_outward_imports(tmp_path, source):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "module.py").write_text(source)
    with pytest.raises(AssertionError, match="outer layer"):
        check_layer(tmp_path, "dura_agent.domain", ("dura_agent.application",))


@pytest.mark.parametrize(
    "source",
    [
        "from .. import _values",
        "from .._values import ModelSettings",
        "import dura_agent.application_helpers",
    ],
)
def test_architecture_check_allows_inward_and_distinct_module_imports(tmp_path, source):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "__init__.py").write_text(source)
    check_layer(tmp_path, "dura_agent.domain", ("dura_agent.application",))
