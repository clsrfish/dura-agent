import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOMAIN = ROOT / "packages/duraagent-harness/src/duraagent/harness/domain"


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
    check_layer(
        DOMAIN,
        "duraagent.harness.domain",
        (
            "duraagent.harness.runtime",
            "duraagent.harness.extensions",
            "duraagent.harness.infrastructure",
            "duraagent.harness.interfaces",
            "duraagent.harness.bootstrap",
            "duraagent.harness.__main__",
            "duraagent.harness.codec",
            "duraagent.harness.testing",
            "duraagent.clients",
            "duraagent.services",
            "sqlite3",
            "asyncio",
        ),
    )


def test_domain_roles_have_explicit_ownership():
    expected = {
        "aggregate_roots": {"Session"},
        "entities": {"Call"},
        "value_objects": {
            "ModelSettings",
            "Profile",
            "SessionChoices",
            "ToolDefinition",
            "InterceptorBinding",
            "ExtensionRequirement",
            "SessionBinding",
            "AssignmentTerms",
            "ToolProposal",
            "ToolReceipt",
            "OutcomeConfirmation",
        },
        "events": {
            "Event",
            "SessionCreatedEvent",
            "UserInputEvent",
            "CallEvent",
            "CallRequestEvent",
            "ModelCallRequestEvent",
            "ToolCallRequestEvent",
            "ToolAssignmentEvent",
            "FinalResultEvent",
            "ModelResultEvent",
            "ToolResultEvent",
            "ContributedEvent",
            "QuestionEvent",
            "AnswerEvent",
            "PrerequisitesRequiredEvent",
            "OutcomeUnresolvedEvent",
        },
        "repositories": {"SessionRepository", "HistoryEntry"},
        "model_input": {"ModelInput"},
    }
    for module, classes in expected.items():
        tree = ast.parse((DOMAIN / f"{module}.py").read_text())
        assert {node.name for node in tree.body if isinstance(node, ast.ClassDef)} == classes
    from duraagent.harness.domain import Call, Session, SessionRepository, ToolProposal, ToolReceipt
    from duraagent.harness.domain.events import Event
    from duraagent.harness.runtime._ports import RuntimeStore

    assert Session.__module__ == "duraagent.harness.domain.aggregate_roots"
    assert Call.__module__ == "duraagent.harness.domain.entities"
    assert not issubclass(ToolProposal, Event) and not issubclass(ToolReceipt, Event)
    assert SessionRepository in RuntimeStore.__bases__
    assert not any(
        name in SessionRepository.__dict__
        for name in ("append", "enqueue", "acquire_run", "read_tool_call", "read_snapshot")
    )


def test_every_domain_event_type_uses_the_event_suffix():
    from duraagent.harness.domain import Event, events

    event_types = [
        value
        for value in vars(events).values()
        if isinstance(value, type) and value.__module__ == events.__name__
    ]
    assert event_types
    assert all(
        issubclass(value, Event) and value.__name__.endswith("Event") for value in event_types
    )


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("value_objects", ("events", "entities", "aggregate_roots", "repositories", "model_input")),
        ("events", ("entities", "aggregate_roots", "repositories", "model_input")),
        ("repositories", ("entities", "aggregate_roots", "model_input")),
    ],
)
def test_domain_values_events_and_repository_contracts_have_no_reverse_dependencies(
    tmp_path, module, forbidden
):
    (tmp_path / f"{module}.py").write_text((DOMAIN / f"{module}.py").read_text())
    check_layer(
        tmp_path,
        "duraagent.harness.domain",
        tuple(f"duraagent.harness.domain.{name}" for name in forbidden),
    )


def test_domain_diagram_distinguishes_aggregate_entity_value_and_event():
    model = (ROOT / "docs/specs/harness-domain-model.puml").read_text()
    for declaration in (
        "class Session <<aggregate root>>",
        "abstract class Call <<entity>>",
        "class Profile <<value object>>",
        'class "Tool proposal" as ToolProposal <<value object>>',
        'class "Tool receipt" as ToolReceipt <<value object>>',
        'class "Outcome confirmation" as OutcomeConfirmation <<value object>>',
        "class Event <<domain event>>",
        'Session "1" *-- "0..*" Call',
    ):
        assert declaration in model


def test_runtime_uses_ports_instead_of_concrete_infrastructure():
    root = Path(__file__).parents[1] / "packages/duraagent-harness/src/duraagent/harness/runtime"
    check_layer(
        root,
        "duraagent.harness.runtime",
        (
            "duraagent.harness.infrastructure",
            "duraagent.harness.interfaces",
            "duraagent.harness.bootstrap",
            "duraagent.harness.__main__",
            "duraagent.harness.testing",
            "duraagent.clients",
            "duraagent.services",
            "sqlite3",
        ),
    )


@pytest.mark.parametrize("name", ["missing", "empty"])
def test_architecture_check_rejects_missing_layer_source(tmp_path, name):
    (tmp_path / "empty").mkdir()
    with pytest.raises(AssertionError, match="Missing layer source"):
        check_layer(tmp_path / name, "duraagent.harness.domain", ("duraagent.services",))


@pytest.mark.parametrize(
    "source",
    [
        "import duraagent.harness.runtime",
        "from duraagent.harness import runtime",
        "from duraagent.harness.runtime import create_runtime",
        "from ...runtime import create_runtime",
        "from ... import runtime as outer",
    ],
)
def test_architecture_check_rejects_nested_and_relative_outward_imports(tmp_path, source):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "module.py").write_text(source)
    with pytest.raises(AssertionError, match="outer layer"):
        check_layer(tmp_path, "duraagent.harness.domain", ("duraagent.harness.runtime",))


@pytest.mark.parametrize(
    "source",
    [
        "from .. import value_objects",
        "from ..value_objects import ModelSettings",
        "import duraagent.harness.runtime_helpers",
    ],
)
def test_architecture_check_allows_inward_and_distinct_module_imports(tmp_path, source):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "__init__.py").write_text(source)
    check_layer(tmp_path, "duraagent.harness.domain", ("duraagent.harness.runtime",))
