"""Traceability checks complement, rather than replace, behavioral assertions."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs" / "specs" / "ubiquitous-language.md"
SCENARIOS = Path(__file__).parent


def vocabulary(text, requirements, *, heading="Ubiquitous language"):
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    terms = {}
    spellings = set()
    for line in section.splitlines():
        if not line.startswith("| ") or line.startswith(("| Term |", "| ---")):
            continue
        name, definition, rules = (cell.strip() for cell in line.strip("|").split("|"))
        spelling = re.sub(r"[^a-z0-9]", "", name.lower())
        assert spelling and spelling not in spellings, f"Duplicate term: {name}"
        spellings.add(spelling)
        ids = set(rules.split(", "))
        assert definition and ids and ids <= requirements, f"Unjustified term: {name}"
        terms[name] = ids
    assert terms, "Missing vocabulary"
    return terms


def diagram_concepts(text):
    concepts = set()
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("' @role "):
            concepts.add(line.removeprefix("' @role "))
        declaration = re.match(
            r'(?:abstract )?(?:class|state|package|component|interface) (?:"([^"]+)"|(\w+))',
            line,
        )
        if declaration and "<<choice>>" not in line:
            concepts.add((declaration[1] or declaration[2]).split(r"\n")[0])
    return concepts


def diagram_boundary(text):
    declarations = re.findall(r"^' @boundary (.+)$", text, re.MULTILINE)
    assert len(declarations) <= 1, "Duplicate diagram boundary"
    boundary = declarations[0] if declarations else "domain"
    assert boundary in {"domain", "extension", "architecture"}, (
        f"Unknown diagram boundary: {boundary}"
    )
    return boundary


def assert_preview_boundaries(text):
    lines = text.splitlines()
    # VS Code's PlantUML extension scans raw lines, including comment text.
    markers = [
        (index, match.group().lower())
        for index, line in enumerate(lines)
        for match in re.finditer(r"@(?:start|end)\w+", line, re.IGNORECASE)
    ]
    assert markers == [(0, "@startuml"), (len(lines) - 1, "@enduml")], (
        f"Preview boundary collision: {markers}"
    )


def diagram_regions(name, text, requirements, terms):
    regions = {}
    active = None
    claims = 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("' @contract "):
            assert active is None, f"{name}: nested contract region"
            anchor, *ids = line.removeprefix("' @contract ").split()
            active = f"{name}:{anchor}"
            assert active not in regions, f"Duplicate diagram region: {active}"
            assert ids and set(ids) <= requirements, f"Undefined diagram requirement: {active}"
            regions[active] = set(ids)
            claims = 0
        elif line == "' @contract-end":
            assert active is not None and claims, f"{name}: empty or unmatched contract region"
            active = None
        elif (
            re.search(r"--|->|\.[a-z.]*>", line)
            or re.match(r"(alt|else|elseif|opt|if|while|start|stop)\b", line)
            or line.startswith(":")
        ):
            assert active is not None, f"{name}: unlinked diagram behavior: {line}"
            claims += 1
        for term in diagram_concepts(line):
            assert term in terms, f"{name}: undefined vocabulary term: {term}"
    assert active is None, f"{name}: unclosed contract region"
    assert regions, f"{name}: missing diagram contracts"
    references = set(re.findall(r"\b[A-Z]+-\d{3}\b", text))
    assert references <= requirements, f"{name}: undefined requirement reference"
    return regions


def markers(node, name):
    values = set()
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == f"pytest.mark.{name}":
            assert decorator.args and not decorator.keywords
            for argument in decorator.args:
                assert isinstance(argument, ast.Constant) and isinstance(argument.value, str)
                assert argument.value not in values, f"Duplicate {name} reference: {argument.value}"
                values.add(argument.value)
    return values


def scenarios(root=SCENARIOS):
    cases = {}
    for path in sorted(root.rglob("test_*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
                "test_"
            ):
                cases[f"{path.relative_to(root).as_posix()}::{node.name}"] = {
                    name: markers(node, name)
                    for name in ("spec", "terms", "mechanism", "architecture", "diagram")
                }
    return cases


def assert_evidence(definitions, cases, marker):
    evidence = {name: set() for name in definitions}
    for case, references in cases.items():
        for name in references[marker]:
            assert name in definitions, f"{case}: undefined {marker} reference: {name}"
            relevant = definitions[name] & references["spec"]
            assert relevant, f"{case}: unrelated {marker} evidence: {name}"
            evidence[name].update(relevant)
    for name, requirements in definitions.items():
        missing = requirements - evidence[name]
        assert not missing, f"{marker} missing scenario evidence: {name}: {sorted(missing)}"


def assert_no_bypass(tree):
    aliases = {"pytest": "pytest"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.name == "pytest":
                    aliases[name.asname or name.name] = "pytest"
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for name in node.names:
                assert name.name != "*", "Wildcard pytest import"
                aliases[name.asname or name.name] = f"pytest.{name.name}"
    forbidden = {
        "pytest.skip",
        "pytest.xfail",
        "pytest.importorskip",
        "pytest.mark.skip",
        "pytest.mark.skipif",
        "pytest.mark.xfail",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name | ast.Attribute):
            head, *tail = ast.unparse(node).split(".")
            qualified = ".".join((aliases.get(head, head), *tail))
            assert qualified not in forbidden, f"Acceptance bypass: {qualified}"


def public_contracts(text, regions):
    section = text.split("## Public behavior contracts\n", 1)[1].split("\n## ", 1)[0]
    declarations = {}
    for line in section.splitlines():
        if not line.startswith("| duraagent."):
            continue
        name, role, anchor = (cell.strip() for cell in line.strip("|").split("|"))
        assert name not in declarations, f"Duplicate public contract: {name}"
        assert role and anchor in regions, f"Unmodeled public contract: {name}"
        declarations[name] = anchor
    assert declarations, "Missing public behavior contracts"
    return declarations


def assert_public_imports(tree, declarations):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (
            node.module == "duraagent" or (node.module or "").startswith("duraagent.")
        ):
            for name in node.names:
                qualified = f"{node.module}.{name.name}"
                assert name.asname is None, (
                    f"Renamed contract hides its model identity: {qualified}"
                )
                assert qualified in declarations, f"Undeclared production contract: {qualified}"
        elif isinstance(node, ast.Import):
            assert not any(
                name.name == "duraagent" or name.name.startswith("duraagent.")
                for name in node.names
            ), "Production imports must identify declared contracts"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in {
                "model_copy",
                "model_dump",
                "model_dump_json",
                "model_validate_json",
                "model_json_schema",
                "fingerprint",
            }, f"Implementation-specific contract: {node.attr}"


@pytest.mark.spec("GOV-001")
def test_every_requirement_has_independent_executable_acceptance():
    """Given the normative baseline, when contracts are inspected, then every ID has acceptance."""
    declared = re.findall(r"^### ([A-Z]+-\d{3})\b", SPEC.read_text(), re.MULTILINE)
    assert declared and len(declared) == len(set(declared)), "Requirement IDs must be unique"
    references = set()
    for path in sorted(SCENARIOS.rglob("test_*.py")):
        tree = ast.parse(path.read_text())
        assert_no_bypass(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not (
                    module.startswith(("test_", "tests."))
                    or module in {"execution_helpers", "tool_arguments"}
                ), f"{path.name} imports old test support"
            if isinstance(node, ast.Call):
                assert ast.unparse(node.func) not in {"pytest.skip", "pytest.xfail"}, (
                    f"{path.name} cannot bypass a required behavior"
                )
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if not node.name.startswith("test_"):
                continue
            markers = [
                decorator
                for decorator in node.decorator_list
                if isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) == "pytest.mark.spec"
            ]
            assert markers, f"{path.name}::{node.name} needs a requirement ID"
            for marker in markers:
                assert marker.args and not marker.keywords
                for argument in marker.args:
                    assert isinstance(argument, ast.Constant) and isinstance(argument.value, str)
                    references.add(argument.value)
            assert ast.get_docstring(node), f"{path.name}::{node.name} needs a scenario description"
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                assert ast.unparse(target) not in {
                    "pytest.mark.skip",
                    "pytest.mark.skipif",
                    "pytest.mark.xfail",
                }, f"{path.name}::{node.name} is not runnable acceptance"
    assert not references - set(declared), f"Undefined requirements: {references - set(declared)}"
    assert not set(declared) - references, f"Untested requirements: {set(declared) - references}"


@pytest.mark.spec("GOV-001")
def test_vocabulary_and_diagrams_have_requirement_aligned_behavioral_evidence():
    """Given three independent representations, when linked, then names and evidence agree."""
    text = SPEC.read_text()
    requirements = set(re.findall(r"^### ([A-Z]+-\d{3})\b", text, re.MULTILINE))
    terms = vocabulary(text, requirements)
    mechanisms = vocabulary(text, requirements, heading="Extension mechanism")
    architecture = vocabulary(text, requirements, heading="Architecture vocabulary")
    files = sorted(SPEC.parent.glob("*.puml"))
    links = set(re.findall(r"\]\(([^()/]+\.puml)\)", text))
    assert {path.name for path in files} == links, "Document and diagram inventory disagree"
    regions = {}
    vocabularies = {"domain": terms, "extension": mechanisms, "architecture": architecture}
    names = [name for definitions in vocabularies.values() for name in definitions]
    assert len(names) == len(set(names)), "Vocabulary boundaries must stay distinct"
    modeled = {boundary: set() for boundary in vocabularies}
    for path in files:
        source = path.read_text()
        boundary = diagram_boundary(source)
        regions.update(diagram_regions(path.stem, source, requirements, vocabularies[boundary]))
        modeled[boundary].update(diagram_concepts(source))
    declarations = public_contracts(text, regions)
    for path in sorted(SCENARIOS.rglob("*.py")):
        tree = ast.parse(path.read_text())
        assert_public_imports(tree, declarations)
        assert_no_bypass(tree)
    for boundary, definitions in vocabularies.items():
        missing = set(definitions) - modeled[boundary]
        assert not missing, f"Unmodeled {boundary} terms: {missing}"
    cases = scenarios()
    assert_evidence(terms, cases, "terms")
    assert_evidence(mechanisms, cases, "mechanism")
    assert_evidence(architecture, cases, "architecture")
    assert_evidence(regions, cases, "diagram")


@pytest.mark.spec("GOV-001")
def test_diagram_annotations_preserve_the_complete_editor_preview():
    """Given diagram annotations, when an editor locates the diagram, then no content is cut off."""
    files = sorted(SPEC.parent.glob("*.puml"))
    assert files
    for path in files:
        assert_preview_boundaries(path.read_text())


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    "annotation",
    ["' @endcontract", "' @ENDCONTRACT", "' @startcontract", "' prefix @StartContract"],
)
def test_preview_boundary_collisions_in_comments_are_rejected(annotation):
    """Given a boundary-like comment, when checked, then reject it before preview truncation."""
    source = f"@startuml example\nSession --> Call\n{annotation}\nCall --> Event\n@enduml\n"
    with pytest.raises(AssertionError, match="Preview boundary collision"):
        assert_preview_boundaries(source)


@pytest.mark.spec("GOV-001")
def test_nested_scenarios_with_matching_filenames_keep_distinct_evidence(tmp_path):
    """Given nested suites with matching names, when discovering contracts, then neither is lost."""
    for directory, requirement in (("harness", "ARC-001"), ("integration", "ARC-002")):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "test_contract.py").write_text(
            "import pytest\n"
            f'@pytest.mark.spec("{requirement}")\n'
            "def test_behavior():\n"
            '    """Given a nested contract, when collected, then retain its identity."""\n'
            "    assert True\n"
        )
    cases = scenarios(tmp_path)
    assert set(cases) == {
        "harness/test_contract.py::test_behavior",
        "integration/test_contract.py::test_behavior",
    }
    assert cases["harness/test_contract.py::test_behavior"]["spec"] == {"ARC-001"}
    assert cases["integration/test_contract.py::test_behavior"]["spec"] == {"ARC-002"}


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("class Agent", "undefined vocabulary term"),
        ("Session --> Call", "unlinked diagram behavior"),
        ("' @contract ownership MISSING-001", "Undefined diagram requirement"),
        ("' @contract ownership CAL-001\n' @contract-end", "empty or unmatched"),
        ("' @contract ownership CAL-001\nSession --> Call", "unclosed"),
        (
            "' @contract ownership CAL-001\nSession --> Call\n' @contract-end\n"
            "' @contract ownership CAL-001\nSession --> Call\n' @contract-end",
            "Duplicate diagram region",
        ),
    ],
)
def test_diagram_drift_is_rejected(text, message):
    """Given an unlinked behavior or undeclared concept, when checked, then acceptance fails."""
    with pytest.raises(AssertionError, match=message):
        diagram_regions("domain", text, {"CAL-001"}, {"Session", "Call"})


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize("marker", ["terms", "mechanism", "architecture", "diagram"])
@pytest.mark.parametrize("fault", ["missing-case", "unknown-name", "unrelated-rule"])
def test_traceability_drift_is_rejected(marker, fault):
    """Given broken scenario evidence, when vocabulary or diagram links are checked, then reject."""
    definitions = {"name": {"CAL-001"}}
    cases = {"scenario": {"spec": {"CAL-001"}, marker: {"name"}}}
    message = "missing scenario evidence"
    if fault == "missing-case":
        cases = {}
    elif fault == "unknown-name":
        cases["scenario"][marker] = {"renamed"}
        message = "undefined"
    else:
        cases["scenario"]["spec"] = {"SES-001"}
        message = "unrelated"
    with pytest.raises(AssertionError, match=message):
        assert_evidence(definitions, cases, marker)


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize("fault", ["duplicate", "unjustified"])
def test_vocabulary_requires_unique_justified_concepts(fault):
    """Given a cosmetic synonym or unsupported concept, when vocabulary is checked, then reject."""
    text = "## Ubiquitous language\n| Call | Requested work. | CAL-001 |\n"
    text += (
        "| call | Another spelling. | CAL-001 |\n"
        if fault == "duplicate"
        else "| Technology | A mechanism. | MISSING-001 |\n"
    )
    with pytest.raises(AssertionError, match=r"Duplicate term|Unjustified term"):
        vocabulary(text, {"CAL-001"})


@pytest.mark.spec("GOV-001")
def test_extension_interfaces_cannot_silently_become_domain_terms():
    """Given an application class, when put into a domain diagram, then the boundary rejects it."""
    with pytest.raises(AssertionError, match="undefined vocabulary term"):
        diagram_regions("domain", "class ExtensionRegistry", {"EXT-001"}, {"Session", "Call"})
    with pytest.raises(AssertionError, match="Unknown diagram boundary"):
        diagram_boundary("' @boundary unchecked")


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    "declaration", ["component Client", "interface Service", "package Harness"]
)
def test_architecture_concepts_cannot_silently_become_domain_terms(declaration):
    """Given a product component, when placed in a domain diagram, then reject the boundary."""
    with pytest.raises(AssertionError, match="undefined vocabulary term"):
        diagram_regions("domain", declaration, {"ARC-001"}, {"Session", "Call"})
    assert diagram_boundary("' @boundary architecture") == "architecture"


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "import pytest\npytestmark = pytest.mark.skip(reason='disabled')",
        "import pytest\npytestmark = [pytest.mark.xfail()]",
        "import pytest\nvalues = [pytest.param(1, marks=pytest.mark.skipif(True))]",
        "import pytest as p\np.skip('disabled')",
        "from pytest import mark as marks\npytestmark = marks.skip",
        "from pytest import xfail as fail\nfail('disabled')",
        "import pytest\npytest.importorskip('missing_implementation')",
    ],
)
def test_module_parameter_and_aliased_bypasses_are_rejected(source):
    """Given a non-decorator bypass, when checked, then it cannot count as evidence."""
    with pytest.raises(AssertionError, match="Acceptance bypass"):
        assert_no_bypass(ast.parse(source))


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "from duraagent.harness.domain import InventedEntity",
        "from duraagent.services.infrastructure.storage.sqlite import SqliteRuntimeStore",
        "from duraagent.clients.cli.transport import UndeclaredClient",
        "from duraagent.harness.domain import Session as AgentSession",
        "import duraagent.harness.domain as domain",
        "value.model_copy(update={})",
        "value.fingerprint",
    ],
)
def test_test_code_cannot_silently_define_the_production_model(source):
    """Given an undeclared API or implementation dependency, when linked, then reject it."""
    with pytest.raises(AssertionError):
        assert_public_imports(
            ast.parse(source), {"duraagent.harness.domain.Session": "harness-domain-model:events"}
        )


@pytest.mark.spec("GOV-001")
@pytest.mark.parametrize(
    "row",
    [
        "| duraagent.harness.domain.Session | | harness-domain-model:events |",
        "| duraagent.harness.domain.Session | Own accepted Events | missing:anchor |",
    ],
)
def test_public_contracts_need_a_role_and_real_model_anchor(row):
    """Given an unjustified declaration, when inspected, then reject the public contract."""
    with pytest.raises(AssertionError, match="Unmodeled public contract"):
        public_contracts(
            "## Public behavior contracts\n" + row, {"harness-domain-model:events": {"SES-001"}}
        )
