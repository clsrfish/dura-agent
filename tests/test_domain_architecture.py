import ast
from pathlib import Path


def test_domain_has_no_outward_dependencies():
    root = Path(__file__).parents[1] / "src" / "dura_agent" / "domain"
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            assert not any(
                name.startswith(
                    (
                        "dura_agent.application",
                        "dura_agent.extensions",
                        "dura_agent.adapters",
                        "dura_agent.codec",
                        "dura_agent.testing",
                        "sqlite3",
                        "asyncio",
                    )
                )
                for name in names
            ), f"{path.name} depends on an outer layer"


def test_application_uses_ports_instead_of_concrete_adapters():
    root = Path(__file__).parents[1] / "src" / "dura_agent" / "application"
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            assert not any(
                name.startswith(("dura_agent.adapters", "dura_agent.testing", "sqlite3"))
                for name in names
            ), f"{path.name} depends on a concrete adapter"
