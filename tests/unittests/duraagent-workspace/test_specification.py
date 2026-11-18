"""Traceability checks complement, rather than replace, behavioral assertions."""

import ast
import re
from importlib.util import resolve_name

import pytest

from tests._support.paths import ROOT, TESTS

SPEC = ROOT / "docs" / "ubiquitous-language.md"
DIAGRAM_ROOT = ROOT / "docs" / "specs"
CHECKS = TESTS / "unittests" / "duraagent-workspace"
STRUCTURAL = tuple(
    CHECKS / name
    for name in (
        "test_dependencies.py",
        "test_specification.py",
        "test_workspace.py",
        "tools/test_test_projects.py",
    )
)
CONTRACT_WORKERS = (TESTS / "_support" / "installed_host.py",)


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
    bindings = dict(re.findall(r"^' @models (\w+) (.+)$", text, re.MULTILINE))
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("' @role "):
            concepts.add(line.removeprefix("' @role "))
        declaration = re.match(
            r'(?:abstract )?(?:class|state|package|component|interface) (?:"([^"]+)"|(\w+))',
            line,
        )
        if declaration and "<<choice>>" not in line:
            name = (declaration[1] or declaration[2]).split(r"\n")[0]
            concepts.add(bindings.get(name, name))
    return concepts


def diagram_boundary(text):
    declarations = re.findall(r"^' @boundary (.+)$", text, re.MULTILINE)
    assert len(declarations) <= 1, "Duplicate diagram boundary"
    boundary = declarations[0] if declarations else "domain"
    assert boundary in {"domain", "execution", "extension", "architecture", "builtin"}, (
        f"Unknown diagram boundary: {boundary}"
    )
    return boundary


def diagrams(root):
    return {
        path.relative_to(root).with_suffix("").as_posix(): path
        for path in sorted(root.rglob("*.puml"))
    }


def assert_diagram_scope(name, text):
    owner, separator, filename = name.rpartition("/")
    assert separator and owner, f"Diagram needs an owning directory: {name}"
    assert filename.rsplit(".", 1)[-1] in {
        "class",
        "state",
        "activity",
        "sequence",
        "component",
    }, f"Diagram needs an explicit type suffix: {name}"
    if name.startswith("harness/"):
        assert owner in {
            "harness/domain",
            "harness/execution",
            "harness/runtime",
            "harness/extensions",
        }, f"Unknown Harness responsibility: {owner}"
    if owner == "harness/runtime":
        assert filename.rsplit(".", 1)[0] not in {
            "session-execution",
            "call-execution",
            "execution-recovery",
        }, "Session execution belongs in harness/execution, not runtime coordination"
    if name.startswith(("harness/", "architecture/layers.")):
        concrete = re.search(
            r"\b(inquire|inquiry|approval|builtin|sqlite|copilot|arithmetic)\b",
            text,
            re.IGNORECASE,
        )
        assert concrete is None, f"Concrete capability in core diagram: {name}: {concrete}"
    if name.startswith("harness/extensions/"):
        assert diagram_boundary(text) == "extension", "Core extension boundary is required"
    if name.startswith("extensions/builtin/"):
        assert diagram_boundary(text) == "builtin", "Concrete builtin boundary is required"


def assert_requirement_ownership(name, regions):
    families = {requirement.split("-", 1)[0] for ids in regions.values() for requirement in ids}
    if name.startswith("harness/domain/"):
        assert families <= {"SES", "CAL", "DEP", "EVT", "MOD", "PRO"}, (
            "Domain diagrams must describe pure domain behavior"
        )
    if name.startswith("harness/runtime/"):
        assert not families & {"CAL", "DEP", "MOD"} and not any(
            requirement in {"EXT-008", "EXT-009"} for ids in regions.values() for requirement in ids
        ), "Runtime coordination must delegate Session and Call semantics"


def assert_diagram_type(name, text):
    kind = name.rsplit(".", 1)[-1]
    patterns = {
        "class": r"^\s*(?:abstract )?class\s",
        "activity": r"^\s*start\s*$",
        "sequence": r"^\s*(?:actor|participant)\s",
    }
    if kind in patterns:
        present = {
            shape for shape, pattern in patterns.items() if re.search(pattern, text, re.MULTILINE)
        }
        assert present == {kind}, f"Diagram notation must match its type suffix: {name}: {present}"


def model_members(sources):
    model = {}
    inheritance = {}
    for name, text in sources.items():
        if not name.endswith(".class"):
            continue
        for child, parent in re.findall(r"^\s*(\w+)\s+--\|>\s+(\w+)", text, re.MULTILINE):
            inheritance.setdefault(child, []).append(parent)
        current = None
        for line in text.splitlines():
            declaration = re.match(
                r'\s*(?:abstract )?class\s+(?:"([^"]+)"|(\w+))[^{}]*\{\s*$',
                line,
            )
            if declaration:
                current = declaration[1] or declaration[2]
                assert current not in model, f"Duplicate model class: {current}"
                model[current] = (name, {})
            elif line.strip() == "}":
                current = None
            elif current is not None:
                member = re.match(r"\s*(?:\{field\}\s*)?[+#~-]?(\w+)(\([^)]*\))?\s*:", line)
                if member:
                    declarations = model[current][1]
                    assert member[1] not in declarations, (
                        f"Duplicate model member: {current}.{member[1]}"
                    )
                    declarations[member[1]] = member[2] is not None

    def inherited_members(owner, ancestors=()):
        assert owner not in ancestors, f"Cyclic diagram inheritance: {owner}"
        assert owner in model, f"Undefined model class: {owner}"
        members = {}
        for parent in inheritance.get(owner, ()):
            members.update(inherited_members(parent, (*ancestors, owner)))
        members.update(model[owner][1])
        return members

    return {
        owner: (declaration, inherited_members(owner)) for owner, (declaration, _) in model.items()
    }


def assert_model_references(name, text, model):
    instances = {}
    for legend in re.findall(r"legend bottom\n(.*?)\nendlegend", text, re.DOTALL):
        for instance, types in re.findall(
            r"^\s*(\w+): (\w+(?: \| \w+)*)\s*$", legend, re.MULTILINE
        ):
            instances[instance] = types.split(" | ")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("'"):
            continue
        for reference in re.finditer(r'""([^".\n]+)\.(\w+)(\([^"\n]*\))?""', line):
            owner, member, invocation = reference.groups()
            for concrete in instances.get(owner, [owner]):
                assert concrete in model, f"Undefined model class: {concrete}"
                declaration, members = model[concrete]
                assert member in members, f"Undefined model member: {concrete}.{member}"
                assert members[member] == (invocation is not None), (
                    f"Attribute/operation mismatch: {concrete}.{member}"
                )
                if name.startswith("harness/domain/"):
                    assert declaration.startswith("harness/domain/"), (
                        f"Domain behavior references a non-domain member: {concrete}.{member}"
                    )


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
    for term in diagram_concepts(text):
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


def contract_functions(tree):
    def marked(expression):
        if isinstance(expression, ast.List | ast.Tuple):
            return any(marked(item) for item in expression.elts)
        if isinstance(expression, ast.Call):
            expression = expression.func
        return (
            isinstance(expression, ast.Attribute)
            and ast.unparse(expression) == "pytest.mark.contract"
        )

    module_contract = any(
        isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets
        )
        and marked(node.value)
        for node in tree.body
    )
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith("test_")
        and (module_contract or any(marked(item) for item in node.decorator_list))
    }


def contract_sources(root, *, workers=()):
    pending = [
        path for path in root.rglob("test_*.py") if contract_functions(ast.parse(path.read_text()))
    ]
    for path in tuple(pending):
        for directory in path.parents:
            if not directory.is_relative_to(root):
                break
            if (directory / "conftest.py").is_file():
                pending.append(directory / "conftest.py")
            if (directory / "pytest.ini").is_file():
                break
    pending.extend(workers)
    sources = set()
    while pending:
        path = pending.pop()
        if path in sources:
            continue
        sources.add(path)
        owner = ".".join(("tests", *path.parent.relative_to(root).parts))
        modules = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), owner)
                modules.update((module, *(f"{module}.{alias.name}" for alias in node.names)))
            elif isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
        for module in modules:
            if module == "tests" or module.startswith("tests."):
                target = root.joinpath(*module.split(".")[1:])
                for candidate in (target.with_suffix(".py"), target / "__init__.py"):
                    if candidate.is_file():
                        pending.append(candidate)
                for directory in (target, *target.parents):
                    if not directory.is_relative_to(root):
                        break
                    if (directory / "__init__.py").is_file():
                        pending.append(directory / "__init__.py")
    return sorted(sources)


def scenarios(root, *, files=None, contract_only=False):
    cases = {}
    for path in sorted(root.rglob("test_*.py") if files is None else files):
        tree = ast.parse(path.read_text())
        contracted = contract_functions(tree)
        if contract_only and not contracted:
            continue
        assert_no_bypass(tree)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
                "test_"
            ):
                if contract_only and node.name not in contracted:
                    continue
                identity = f"{path.relative_to(root).as_posix()}::{node.name}"
                assert ast.get_docstring(node), f"{identity} needs a scenario description"
                references = {
                    name: markers(node, name)
                    for name in (
                        "requirement",
                        "terms",
                        "mechanism",
                        "architecture",
                        "builtin",
                        "diagram",
                    )
                }
                assert references["requirement"], f"{identity} needs a requirement ID"
                references["contract"] = node.name in contracted
                cases[identity] = references
    return cases


def evidence():
    cases = scenarios(TESTS, contract_only=True)
    structural = scenarios(TESTS, files=STRUCTURAL)
    assert not any(case["contract"] for case in structural.values()), (
        "Structural checks cannot claim behavioral contract evidence"
    )
    cases.update(structural)
    return cases


def assert_requirement_coverage(requirements, cases):
    references = {rule for case in cases.values() for rule in case["requirement"]}
    assert not references - requirements, f"Undefined requirements: {references - requirements}"
    assert not requirements - references, f"Untested requirements: {requirements - references}"
    behavior = {rule for rule in requirements if not rule.startswith(("ARC-", "GOV-"))}
    accepted = {
        rule
        for case in cases.values()
        if case.get("contract", False)
        for rule in case["requirement"]
    }
    assert not behavior - accepted, f"Missing behavioral acceptance: {behavior - accepted}"


def assert_evidence(definitions, cases, marker):
    evidence = {name: set() for name in definitions}
    for case, references in cases.items():
        for name in references[marker]:
            assert name in definitions, f"{case}: undefined {marker} reference: {name}"
            relevant = definitions[name] & references["requirement"]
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
    def declared(name):
        return name in declarations or any(
            contract.startswith(name + ".") for contract in declarations
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (
            node.module == "duraagent" or (node.module or "").startswith("duraagent.")
        ):
            for name in node.names:
                qualified = f"{node.module}.{name.name}"
                assert declared(qualified), f"Undeclared production contract: {qualified}"
        elif isinstance(node, ast.Import):
            for name in node.names:
                if name.name == "duraagent" or name.name.startswith("duraagent."):
                    assert declared(name.name), f"Undeclared production module: {name.name}"


@pytest.mark.requirement("GOV-001")
def test_requirements_have_evidence_and_behavior_requires_acceptance():
    """Given requirements, when tracing evidence, then structural checks cannot replace behavior."""
    declared = re.findall(r"^### ([A-Z]+-\d{3})\b", SPEC.read_text(), re.MULTILINE)
    assert declared and len(declared) == len(set(declared)), "Requirement IDs must be unique"
    assert_requirement_coverage(set(declared), evidence())


@pytest.mark.requirement("GOV-001")
def test_standalone_checks_do_not_collect_unrelated_root_tests(tmp_path):
    """Given a standalone check, when collecting evidence, then ignore unrelated root tests."""
    check = tmp_path / "test_specification.py"
    check.write_text(
        "import pytest\n"
        '@pytest.mark.requirement("GOV-001")\n'
        "def test_check():\n"
        '    """Check specification consistency."""\n'
        "    assert True\n"
    )
    (tmp_path / "test_regression.py").write_text("def test_regression():\n    assert True\n")
    cases = scenarios(tmp_path, files=[check])
    assert set(cases) == {"test_specification.py::test_check"}
    assert cases["test_specification.py::test_check"]["requirement"] == {"GOV-001"}


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "path",
    [
        "unittests/duraagent-workspace/test_dependencies.py",
        "unittests/duraagent-workspace/test_specification.py",
    ],
)
def test_structural_requirement_links_cannot_substitute_for_behavioral_acceptance(path):
    """Given only a structural reference, when a behavior needs acceptance, then report the gap."""
    cases = {f"{path}::test_check": {"requirement": {"SES-001"}}}
    with pytest.raises(AssertionError, match="Missing behavioral acceptance"):
        assert_requirement_coverage({"SES-001"}, cases)
    cases["unittests/duraagent-harness/domain/test_aggregate_roots.py::test_behavior"] = {
        "requirement": {"SES-001"},
        "contract": True,
    }
    assert_requirement_coverage({"SES-001"}, cases)


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize("kind", ["unittests", "integration", "system", "acceptance"])
@pytest.mark.parametrize("contract", [False, True])
def test_contract_evidence_depends_on_explicit_purpose_not_directory(tmp_path, kind, contract):
    """Given any test level, when evidence is classified, then only a contract marker counts."""
    directory = tmp_path / kind / "owner"
    directory.mkdir(parents=True)
    marker = "pytestmark = pytest.mark.contract\n" if contract else ""
    (directory / "test_behavior.py").write_text(
        f"import pytest\n{marker}"
        '@pytest.mark.requirement("SES-001")\n'
        "def test_behavior():\n"
        '    """Given a Session, when admitting input, then preserve its facts."""\n'
        "    assert True\n"
    )
    cases = scenarios(tmp_path)
    assert bool(scenarios(tmp_path, contract_only=True)) == contract
    if contract:
        assert_requirement_coverage({"SES-001"}, cases)
    else:
        with pytest.raises(AssertionError, match="Missing behavioral acceptance"):
            assert_requirement_coverage({"SES-001"}, cases)


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "import pytest\npytest.skip('hidden bypass')\n",
        "from duraagent.services.infrastructure.storage.sqlite import SqliteStore\n",
    ],
)
def test_contract_guards_follow_fixture_helpers_and_copied_workers(tmp_path, source):
    """Given extracted or copied support, when contracts are checked, then retain all guards."""
    project = tmp_path / "unittests" / "owner"
    project.mkdir(parents=True)
    (project / "pytest.ini").write_text("[pytest]\n")
    (project / "test_behavior.py").write_text(
        "import pytest\npytestmark = pytest.mark.contract\ndef test_behavior():\n    assert True\n"
    )
    (project / "conftest.py").write_text("from tests._support import fixture\n")
    (tmp_path / "conftest.py").write_text("import pytest\npytest.skip('outside project')\n")
    support = tmp_path / "_support"
    support.mkdir()
    (support / "__init__.py").write_text("")
    (support / "fixture.py").write_text("from . import hidden\n")
    hidden = support / "hidden.py"
    hidden.write_text(source)
    worker = support / "worker.py"
    worker.write_text(source)
    files = contract_sources(tmp_path, workers=(worker,))
    assert {hidden, worker, project / "conftest.py", support / "fixture.py"} <= set(files)
    assert tmp_path / "conftest.py" not in files
    for path in (hidden, worker):
        with pytest.raises(AssertionError):
            tree = ast.parse(path.read_text())
            assert_no_bypass(tree)
            assert_public_imports(tree, {})


@pytest.mark.requirement("GOV-001")
def test_contract_marker_must_describe_the_scenario_not_a_parameter_or_string():
    """Given marker-like input data, when discovering contracts, then do not invent evidence."""
    tree = ast.parse(
        "import pytest\n"
        "text = 'pytest.mark.contract'\n"
        "@pytest.mark.parametrize('value', [pytest.param(1, marks=pytest.mark.contract)])\n"
        "def test_input(value):\n    assert value\n"
    )
    assert contract_functions(tree) == set()


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    ("requirements", "references", "error"),
    [
        ({"ARC-001", "GOV-001"}, {"ARC-001", "GOV-001"}, None),
        ({"ARC-001", "GOV-001"}, {"ARC-001"}, "Untested requirements"),
        ({"ARC-001"}, {"ARC-001", "MISSING-001"}, "Undefined requirements"),
    ],
)
def test_structural_evidence_still_requires_complete_valid_requirement_links(
    requirements, references, error
):
    """Given structural criteria, when tracing them, then retain missing and unknown ID checks."""
    cases = {"unittests/duraagent-workspace/test_check.py::test_check": {"requirement": references}}
    if error is None:
        assert_requirement_coverage(requirements, cases)
    else:
        with pytest.raises(AssertionError, match=error):
            assert_requirement_coverage(requirements, cases)


@pytest.mark.requirement("GOV-001")
def test_vocabulary_and_diagrams_have_requirement_aligned_behavioral_evidence():
    """Given three independent representations, when linked, then names and evidence agree."""
    text = SPEC.read_text()
    requirements = set(re.findall(r"^### ([A-Z]+-\d{3})\b", text, re.MULTILINE))
    terms = vocabulary(text, requirements)
    extensions = vocabulary(text, requirements, heading="Extension mechanism")
    execution = vocabulary(text, requirements, heading="Execution mechanism")
    architecture = vocabulary(text, requirements, heading="Architecture vocabulary")
    builtin = vocabulary(text, requirements, heading="Builtin extension vocabulary")
    files = diagrams(DIAGRAM_ROOT)
    links = set(re.findall(r"\]\(([^()]+\.puml)\)", text))
    assert {path.relative_to(SPEC.parent).as_posix() for path in files.values()} == links, (
        "Document and diagram inventory disagree"
    )
    regions = {}
    vocabularies = {
        "domain": terms,
        "extension": extensions,
        "execution": execution,
        "architecture": architecture,
        "builtin": builtin,
    }
    names = [name for definitions in vocabularies.values() for name in definitions]
    assert len(names) == len(set(names)), "Vocabulary boundaries must stay distinct"
    modeled = {boundary: set() for boundary in vocabularies}
    sources = {name: path.read_text() for name, path in files.items()}
    model = model_members(sources)
    for name, source in sources.items():
        assert_diagram_scope(name, source)
        assert_diagram_type(name, source)
        assert_model_references(name, source, model)
        boundary = diagram_boundary(source)
        contracts = diagram_regions(name, source, requirements, vocabularies[boundary])
        assert_requirement_ownership(name, contracts)
        regions.update(contracts)
        modeled[boundary].update(diagram_concepts(source))
    declarations = public_contracts(text, regions)
    for path in contract_sources(TESTS, workers=CONTRACT_WORKERS):
        tree = ast.parse(path.read_text())
        assert_public_imports(tree, declarations)
        assert_no_bypass(tree)
    for boundary, definitions in vocabularies.items():
        missing = set(definitions) - modeled[boundary]
        assert not missing, f"Unmodeled {boundary} terms: {missing}"
    cases = evidence()
    assert_evidence(terms, cases, "terms")
    assert_evidence(extensions | execution, cases, "mechanism")
    assert_evidence(architecture, cases, "architecture")
    assert_evidence(builtin, cases, "builtin")
    assert_evidence(regions, cases, "diagram")


def assert_code_model(sources, code_sources):
    definitions = {}
    aliases = set()
    for source in code_sources:
        for node in ast.parse(source).body:
            if isinstance(node, ast.ClassDef):
                definitions.setdefault(node.name, []).append(node)
            elif isinstance(node, ast.TypeAlias):
                aliases.add(node.name.id)

    def code_type(name):
        candidates = definitions.get(name, [])
        assert len(candidates) == 1, f"Missing or ambiguous diagram type: {name}"
        return candidates[0]

    def code_members(name):
        definition = code_type(name)
        members = {}
        for base in definition.bases:
            if isinstance(base, ast.Name) and base.id in definitions:
                members.update(code_members(base.id))
        for node in definition.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                members[node.name] = not any(
                    isinstance(item, ast.Name) and item.id == "property"
                    for item in node.decorator_list
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                members[node.target.id] = False
        for node in ast.walk(definition):
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
                if isinstance(node, ast.AnnAssign)
                else []
            )
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    members[target.attr] = False
        return members

    for diagram_name, source in sources.items():
        if not diagram_name.endswith(".class"):
            continue
        for child, parent in re.findall(r"^\s*(\w+)\s+--\|>\s+(\w+)", source, re.MULTILINE):
            assert child in definitions and parent in definitions, (
                f"Unimplemented model inheritance: {child} -> {parent}"
            )
            assert parent in {
                base.id for base in code_type(child).bases if isinstance(base, ast.Name)
            }, f"Diagram invents inheritance: {child} -> {parent}"
    for name, (_, members) in model_members(sources).items():
        assert name in definitions or name in aliases, f"Unimplemented model type: {name}"
        if name in aliases:
            assert not members, f"Type alias must not invent members: {name}"
        else:
            actual = code_members(name)
            for member, operation in members.items():
                assert member in actual, f"Unimplemented model member: {name}.{member}"
                assert actual[member] == operation, (
                    f"Diagram changes attribute/operation kind: {name}.{member}"
                )


@pytest.mark.requirement("GOV-001")
def test_implementation_realizes_the_specified_model_surface():
    """Given the target model, when checking source, then expose missing types and members."""
    harness = ROOT / "packages/duraagent-harness/src/duraagent/harness"
    assert_code_model(
        {name: path.read_text() for name, path in diagrams(DIAGRAM_ROOT).items()},
        (path.read_text() for path in harness.rglob("*.py")),
    )


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize("duplicate", ["Helper", "Session"])
def test_only_diagram_types_require_unambiguous_source_definitions(duplicate):
    """Given repeated class names, when linking a diagram, then unrelated helpers do not matter."""
    sources = {"harness/domain/model.class": "class Session {\naccept(): Session\n}\n"}
    code = [
        "class Session:\n    def accept(self): pass\n",
        "class Helper: pass\n",
        f"class {duplicate}: pass\n",
    ]
    if duplicate == "Helper":
        assert_code_model(sources, code)
    else:
        with pytest.raises(AssertionError, match="ambiguous diagram type"):
            assert_code_model(sources, code)


@pytest.mark.requirement("GOV-001")
def test_diagram_annotations_preserve_the_complete_editor_preview():
    """Given diagram annotations, when an editor locates the diagram, then no content is cut off."""
    files = diagrams(DIAGRAM_ROOT)
    assert files
    identities = []
    for path in files.values():
        assert_preview_boundaries(path.read_text())
        identities.append(path.read_text().splitlines()[0])
    assert len(identities) == len(set(identities)), "Diagram output identities must be unique"


@pytest.mark.requirement("GOV-001")
def test_nested_diagrams_with_matching_basenames_keep_distinct_anchors(tmp_path):
    """Given matching diagram basenames, when discovered recursively, then retain both owners."""
    source = (
        "@startuml example\n"
        "' @contract relationship SES-001\n"
        "Session --> Call\n"
        "' @contract-end\n"
        "@enduml\n"
    )
    for owner in ("harness/domain", "harness/extensions"):
        path = tmp_path / owner / "model.class.puml"
        path.parent.mkdir(parents=True)
        path.write_text(source)
    files = diagrams(tmp_path)
    assert set(files) == {
        "harness/domain/model.class",
        "harness/extensions/model.class",
    }
    regions = {}
    for name, path in files.items():
        regions.update(diagram_regions(name, path.read_text(), {"SES-001"}, {"Session", "Call"}))
    assert set(regions) == {
        "harness/domain/model.class:relationship",
        "harness/extensions/model.class:relationship",
    }


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "concrete", ["Inquiry tool", "Tool approval", "SQLite", "Copilot", "builtin"]
)
def test_core_diagrams_cannot_embed_concrete_capabilities(concrete):
    """Given an implementation detail in a core view, when validating scope, then reject it."""
    with pytest.raises(AssertionError, match="Concrete capability"):
        assert_diagram_scope("harness/execution/call-execution.activity", f":Use {concrete};")


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize("name", ["harness-call-progress", "harness/runtime/call-progress"])
def test_diagram_names_require_ownership_and_type(name):
    """Given an ambiguous diagram name, when validating its path, then require owner and type."""
    with pytest.raises(AssertionError, match="Diagram needs"):
        assert_diagram_scope(name, "")


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "name",
    [
        "harness/runtime/session-execution.activity",
        "harness/runtime/call-execution.activity",
        "harness/runtime/execution-recovery.sequence",
        "harness/runtime/execution-recovery.activity",
        "harness/misc/session.activity",
    ],
)
def test_harness_views_have_explicit_responsibility_owners(name):
    """Given execution under runtime or an unknown owner, when checking scope, then reject it."""
    with pytest.raises(AssertionError, match=r"execution belongs|Unknown Harness responsibility"):
        assert_diagram_scope(name, "")


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    ("name", "requirement"),
    [
        ("harness/domain/session-progress.activity", "RUN-006"),
        ("harness/domain/session-progress.activity", "EXT-004"),
        ("harness/runtime/session-activation.sequence", "CAL-001"),
        ("harness/runtime/session-activation.sequence", "DEP-003"),
        ("harness/runtime/session-activation.sequence", "MOD-002"),
        ("harness/runtime/session-activation.sequence", "EXT-008"),
        ("harness/runtime/session-activation.sequence", "EXT-009"),
    ],
)
def test_diagram_requirements_preserve_domain_and_coordination_boundaries(name, requirement):
    """Given a misplaced responsibility, when tracing its requirements, then reject the diagram."""
    with pytest.raises(AssertionError, match=r"pure domain behavior|must delegate"):
        assert_requirement_ownership(name, {"region": {requirement}})


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize("kind", ["class", "activity", "sequence"])
@pytest.mark.parametrize(
    ("notation", "source"),
    [
        ("class", "class Session"),
        ("activity", "start\n:Choose next work;\nstop"),
        ("sequence", "participant Session\nparticipant Caller\nCaller -> Session : accept"),
    ],
)
def test_diagram_type_suffix_matches_its_notation(kind, notation, source):
    """Given a typed diagram name, when its notation differs, then reject the mislabeled view."""
    if kind == notation:
        assert_diagram_type(f"harness/domain/example.{kind}", source)
    else:
        with pytest.raises(AssertionError, match="notation must match"):
            assert_diagram_type(f"harness/domain/example.{kind}", source)


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    ("reference", "error"),
    [
        ("ModelCall.request", None),
        ("ModelCall.recipient", None),
        ("Session.next_request()", None),
        ("ModelCall.received(point)", None),
        ("CallStartedEvent.result_spec", None),
        ("call.request", None),
        ("ModelResultEvent.outcome", None),
        ("call.received(point)", "Undefined model member"),
        ("FinalResultEvent.tool_calls", "Undefined model member"),
        ("Executor.run()", "Undefined model class"),
        ("ModelCall.blocked", "Undefined model member"),
        ("call.request()", "Attribute/operation mismatch"),
        ("Session.next_request", "Attribute/operation mismatch"),
    ],
)
def test_behavioral_views_reuse_declared_model_members(reference, error):
    """Given structural members, when behavior references drift, then reject the mismatched view."""
    model = model_members(
        {
            "harness/domain/model.class": (
                "class Session {\nnext_request(): CallRequestEvent?\n}\n"
                "class ModelCall {\nrequest: ModelCallRequestEvent\n"
                "recipient: tuple?\nreceived(point): tuple\n}\n"
                "class ToolCall {\nrequest: ToolCallRequestEvent\n}\n"
                "class CallStartedEvent {\nresult_spec: ToolResultSpec?\n}\n"
                "class FinalResultEvent {\noutcome: str\n}\n"
                "class ModelResultEvent {\ntool_calls: tuple\n}\n"
                "ModelResultEvent --|> FinalResultEvent\n"
            )
        }
    )
    for kind in ("activity", "sequence"):
        source = (
            f'\' @contract select CAL-001\n:Use ""{reference}"";\n\' @contract-end\n'
            "legend bottom\n  call: ModelCall | ToolCall\nendlegend\n"
        )
        if error is None:
            assert_model_references(f"harness/domain/example.{kind}", source, model)
        else:
            with pytest.raises(AssertionError, match=error):
                assert_model_references(f"harness/domain/example.{kind}", source, model)


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "body",
    [":Select eligible work;", '\' ""ModelCall.request""\n:Select eligible work;'],
)
def test_activity_regions_can_describe_behavior_without_code_references(body):
    """Given a prose activity, when checking references, then no code member is required."""
    model = model_members(
        {"harness/domain/model.class": "class ModelCall {\nrequest: ModelCallRequestEvent\n}"}
    )
    source = f"' @contract select CAL-001\n{body}\n' @contract-end\n"
    assert_model_references("harness/domain/example.activity", source, model)


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("class ModelCall {\n}\nclass ModelCall {\n}", "Duplicate model class"),
        ("class ModelCall {\nrequest: Event\nrequest(): Event\n}", "Duplicate model member"),
    ],
)
def test_model_members_have_one_structural_definition(source, error):
    """Given duplicate structural definitions, when views are linked, then reject ambiguity."""
    with pytest.raises(AssertionError, match=error):
        model_members({"harness/domain/model.class": source})


@pytest.mark.requirement("GOV-001")
def test_execution_members_cannot_leak_into_domain_behavior():
    """Given an execution port, when used as a domain action, then reject the ownership leak."""
    model = model_members(
        {"harness/execution/contracts.class": "class RuntimeStore {\nappend(events): void\n}"}
    )
    source = '\' @contract select CAL-001\n:""RuntimeStore.append(events)"";\n\' @contract-end\n'
    with pytest.raises(AssertionError, match="non-domain member"):
        assert_model_references("harness/domain/example.activity", source, model)
    with pytest.raises(AssertionError, match="undefined vocabulary term"):
        diagram_regions("domain", "class TurnState", {"RUN-006"}, {"Session", "Call"})


@pytest.mark.requirement("GOV-001")
def test_builtin_capabilities_are_not_core_extension_interfaces():
    """Given a builtin capability in a core contract view, when cross-checked, then reject it."""
    with pytest.raises(AssertionError, match="undefined vocabulary term"):
        diagram_regions(
            "harness/extensions/contracts.class",
            'class "Inquiry tool"',
            {"EXT-004"},
            {"Interceptor", "Wrapper"},
        )
    with pytest.raises(AssertionError, match="builtin boundary"):
        assert_diagram_scope(
            "extensions/builtin/tool-approval.sequence",
            "' @boundary extension",
        )


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "annotation",
    ["' @endcontract", "' @ENDCONTRACT", "' @startcontract", "' prefix @StartContract"],
)
def test_preview_boundary_collisions_in_comments_are_rejected(annotation):
    """Given a boundary-like comment, when checked, then reject it before preview truncation."""
    source = f"@startuml example\nSession --> Call\n{annotation}\nCall --> Event\n@enduml\n"
    with pytest.raises(AssertionError, match="Preview boundary collision"):
        assert_preview_boundaries(source)


@pytest.mark.requirement("GOV-001")
def test_nested_scenarios_with_matching_filenames_keep_distinct_evidence(tmp_path):
    """Given nested suites with matching names, when discovering contracts, then neither is lost."""
    for directory, requirement in (("harness", "ARC-001"), ("integration", "ARC-002")):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "test_contract.py").write_text(
            "import pytest\n"
            f'@pytest.mark.requirement("{requirement}")\n'
            "def test_behavior():\n"
            '    """Given a nested contract, when collected, then retain its identity."""\n'
            "    assert True\n"
        )
    cases = scenarios(tmp_path)
    assert set(cases) == {
        "harness/test_contract.py::test_behavior",
        "integration/test_contract.py::test_behavior",
    }
    assert cases["harness/test_contract.py::test_behavior"]["requirement"] == {"ARC-001"}
    assert cases["integration/test_contract.py::test_behavior"]["requirement"] == {"ARC-002"}


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    ("decorator", "description"),
    [
        ("", '"""Scenario description"""'),
        ('@pytest.mark.requirement("SES-001")', ""),
        ("@pytest.mark.requirement()", '"""Scenario description"""'),
        ('@pytest.mark.requirement("SES-001", "SES-001")', '"""Scenario description"""'),
    ],
)
def test_scenario_discovery_requires_described_nonduplicate_requirement_evidence(
    tmp_path, decorator, description
):
    """Given incomplete scenario metadata, when discovering evidence, then reject the scenario."""
    (tmp_path / "test_contract.py").write_text(
        f"import pytest\n{decorator}\ndef test_behavior():\n    {description}\n    assert True\n"
    )
    with pytest.raises(AssertionError):
        scenarios(tmp_path)


@pytest.mark.requirement("GOV-001")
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


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize("marker", ["terms", "mechanism", "architecture", "builtin", "diagram"])
@pytest.mark.parametrize("fault", ["missing-case", "unknown-name", "unrelated-rule"])
def test_traceability_drift_is_rejected(marker, fault):
    """Given broken scenario evidence, when vocabulary or diagram links are checked, then reject."""
    definitions = {"name": {"CAL-001"}}
    cases = {"scenario": {"requirement": {"CAL-001"}, marker: {"name"}}}
    message = "missing scenario evidence"
    if fault == "missing-case":
        cases = {}
    elif fault == "unknown-name":
        cases["scenario"][marker] = {"renamed"}
        message = "undefined"
    else:
        cases["scenario"]["requirement"] = {"SES-001"}
        message = "unrelated"
    with pytest.raises(AssertionError, match=message):
        assert_evidence(definitions, cases, marker)


@pytest.mark.requirement("GOV-001")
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


@pytest.mark.requirement("GOV-001")
def test_extension_interfaces_cannot_silently_become_domain_terms():
    """Given an application class, when put into a domain diagram, then the boundary rejects it."""
    with pytest.raises(AssertionError, match="undefined vocabulary term"):
        diagram_regions("domain", "class ExtensionRegistry", {"EXT-001"}, {"Session", "Call"})
    with pytest.raises(AssertionError, match="Unknown diagram boundary"):
        diagram_boundary("' @boundary unchecked")


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "declaration", ["component Client", "interface Service", "package Harness"]
)
def test_architecture_concepts_cannot_silently_become_domain_terms(declaration):
    """Given a product component, when placed in a domain diagram, then reject the boundary."""
    with pytest.raises(AssertionError, match="undefined vocabulary term"):
        diagram_regions("domain", declaration, {"ARC-001"}, {"Session", "Call"})
    assert diagram_boundary("' @boundary architecture") == "architecture"


@pytest.mark.requirement("GOV-001")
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


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "from duraagent.harness.domain import InventedEntity",
        "from duraagent.services.infrastructure.storage.sqlite import SqliteRuntimeStore",
        "from duraagent.clients.cli.transport import UndeclaredClient",
        "import duraagent.services.infrastructure.storage.sqlite as storage",
    ],
)
def test_test_code_cannot_silently_define_the_production_model(source):
    """Given an undeclared API or implementation dependency, when linked, then reject it."""
    with pytest.raises(AssertionError):
        assert_public_imports(
            ast.parse(source),
            {"duraagent.harness.domain.Session": "harness/domain/records.class:events"},
        )


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "source",
    [
        "from duraagent.harness.domain import Session as AgentSession",
        "import duraagent.harness.domain as domain",
        "import duraagent.harness.domain",
        "from duraagent.harness import domain",
        "value.model_copy(update={})",
        "value.fingerprint",
    ],
)
def test_public_contract_imports_do_not_prescribe_spelling_or_local_member_names(source):
    """Given equivalent public imports or local members, when checked, then accept their syntax."""
    assert_public_imports(
        ast.parse(source),
        {"duraagent.harness.domain.Session": "harness/domain/records.class:events"},
    )


@pytest.mark.requirement("GOV-001")
@pytest.mark.parametrize(
    "row",
    [
        "| duraagent.harness.domain.Session | | harness/domain/records.class:events |",
        "| duraagent.harness.domain.Session | Own accepted Events | missing:anchor |",
    ],
)
def test_public_contracts_need_a_role_and_real_model_anchor(row):
    """Given an unjustified declaration, when inspected, then reject the public contract."""
    with pytest.raises(AssertionError, match="Unmodeled public contract"):
        public_contracts(
            "## Public behavior contracts\n" + row,
            {"harness/domain/records.class:events": {"SES-001"}},
        )
