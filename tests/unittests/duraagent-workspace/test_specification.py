"""Spec-as-Code guardrails enforcing public-contract isolation and test hygiene."""

import ast
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tests._support.paths import ROOT, TESTS
from tests._support.spec import Spec, spec
from tests._support.spec_export import extract_specs_from_items, render_markdown


def assert_no_private_duraagent_imports(tree, *, label="<source>"):
    """Reject private duraagent module or symbol imports in test code."""
    importlib_aliases = {"importlib"}
    import_module_aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or alias.name)
                if alias.name == "duraagent" or alias.name.startswith("duraagent."):
                    assert not any(part.startswith("_") for part in alias.name.split(".")), (
                        f"{label}:{node.lineno}: private duraagent module import: {alias.name}"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        import_module_aliases.add(alias.asname or alias.name)
            if node.module and (node.module == "duraagent" or node.module.startswith("duraagent.")):
                assert not any(part.startswith("_") for part in node.module.split(".")), (
                    f"{label}:{node.lineno}: private duraagent module import: {node.module}"
                )
                for alias in node.names:
                    assert not alias.name.startswith("_"), (
                        f"{label}:{node.lineno}: private duraagent symbol import: "
                        f"{node.module}.{alias.name}"
                    )

    def _const_str(expr):
        return (
            expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_dynamic = False
        if isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
            is_dynamic = (
                isinstance(node.func.value, ast.Name) and node.func.value.id in importlib_aliases
            )
        elif isinstance(node.func, ast.Name):
            is_dynamic = node.func.id in import_module_aliases or node.func.id == "__import__"
        if not is_dynamic:
            continue
        kw = {k.arg: _const_str(k.value) for k in node.keywords if k.arg}
        target = _const_str(node.args[0]) if node.args else kw.get("name")
        package = _const_str(node.args[1]) if len(node.args) > 1 else kw.get("package")
        if not target:
            continue
        if (
            target.startswith(".")
            and package
            and (package == "duraagent" or package.startswith("duraagent."))
        ):
            parts = target.lstrip(".").split(".")
            assert not any(part.startswith("_") for part in parts if part), (
                f"{label}:{node.lineno}: dynamic private duraagent import: {package}{target}"
            )
        elif target == "duraagent" or target.startswith("duraagent."):
            assert not any(part.startswith("_") for part in target.split(".")), (
                f"{label}:{node.lineno}: dynamic private duraagent import: {target}"
            )


def assert_no_unconditional_bypass(tree, *, label="<source>"):
    """Reject unconditional skip/xfail bypasses in any test module."""
    aliases = {"pytest": "pytest"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.name == "pytest":
                    aliases[name.asname or name.name] = "pytest"
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for name in node.names:
                assert name.name != "*", f"{label}: wildcard pytest import"
                aliases[name.asname or name.name] = f"pytest.{name.name}"
    forbidden = {
        "pytest.skip",
        "pytest.xfail",
        "pytest.importorskip",
        "pytest.mark.skip",
        "pytest.mark.xfail",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name | ast.Attribute):
            head, *tail = ast.unparse(node).split(".")
            qualified = ".".join((aliases.get(head, head), *tail))
            assert qualified not in forbidden, f"{label}: unconditional test bypass: {qualified}"


@spec(
    given="test code importing private duraagent internals",
    when="checked",
    then="reject it",
)
@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            "from duraagent.clients.cli._wire import decode",
            id="from-private-module",
        ),
        pytest.param(
            "from duraagent.harness.extensions.builtin.telemetry import _sdk",
            id="from-private-symbol",
        ),
        pytest.param(
            "import duraagent.harness.extensions.builtin.skills._document",
            id="import-private-module",
        ),
        pytest.param(
            "import importlib\nimportlib.import_module('duraagent.clients.cli._wire')",
            id="importlib-positional",
        ),
        pytest.param(
            "from importlib import import_module as im\nim('duraagent.clients.cli._wire')",
            id="import-module-alias",
        ),
        pytest.param(
            "import importlib\nimportlib.import_module(name='duraagent.clients.cli._wire')",
            id="importlib-keyword",
        ),
        pytest.param(
            "import importlib\nimportlib.import_module('._wire', 'duraagent.clients.cli')",
            id="importlib-relative",
        ),
        pytest.param(
            "__import__('duraagent.clients.cli._wire')",
            id="dunder-import",
        ),
    ],
)
def test_spec_as_code_guardrail_rejects_private_duraagent_imports(source):
    with pytest.raises(AssertionError, match="private duraagent"):
        assert_no_private_duraagent_imports(ast.parse(source))


@spec(
    given="test code containing unconditional skip or xfail",
    when="checked",
    then="reject it",
)
@pytest.mark.parametrize(
    "source",
    [
        pytest.param("import pytest\n@pytest.mark.skip\ndef test_x(): pass", id="mark-skip"),
        pytest.param("import pytest\n@pytest.mark.xfail\ndef test_x(): pass", id="mark-xfail"),
        pytest.param("import pytest\ndef test_x(): pytest.skip('later')", id="call-skip"),
        pytest.param("from pytest import xfail as xf\ndef test_x(): xf('later')", id="call-xfail"),
        pytest.param(
            "import pytest\ndef test_x(): pytest.importorskip('foo')",
            id="call-importorskip",
        ),
    ],
)
def test_spec_as_code_guardrail_rejects_unconditional_bypasses(source):
    with pytest.raises(AssertionError, match="unconditional test bypass"):
        assert_no_unconditional_bypass(ast.parse(source))


def _make_item(
    *,
    nodeid: str = "tests/system/demo/test_demo.py::test_demo",
    module_doc: str | None = "Demo Feature.",
    cls_doc: str | None = None,
    cls_name: str | None = None,
    marker: pytest.Mark | pytest.MarkDecorator | None = None,
    params: dict[str, object] | None = None,
) -> pytest.Item:
    cls = SimpleNamespace(__doc__=cls_doc, __name__=cls_name) if cls_name else None
    callspec = SimpleNamespace(params=params) if params is not None else None
    return cast(
        pytest.Item,
        SimpleNamespace(
            nodeid=nodeid,
            module=SimpleNamespace(__doc__=module_doc),
            cls=cls,
            callspec=callspec,
            get_closest_marker=lambda name: marker if name == "spec" else None,
        ),
    )


@spec(
    given="empty or whitespace-only clauses passed to @spec",
    when="the decorator is constructed",
    then="reject them immediately with ValueError",
)
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"given": "", "when": "w", "then": "t"}, id="empty-given"),
        pytest.param({"given": "g", "when": "   ", "then": "t"}, id="whitespace-when"),
        pytest.param({"given": "g", "when": "w", "then": []}, id="empty-then-list"),
        pytest.param({"given": ["valid", ""], "when": "w", "then": "t"}, id="blank-clause-in-list"),
    ],
)
def test_spec_decorator_rejects_empty_clauses(kwargs):
    with pytest.raises(ValueError):
        spec(**kwargs)


@spec(
    given=[
        "collected pytest items decorated with @spec",
        "multi-clause given/then lists and @pytest.mark.parametrize <param> placeholders",
    ],
    when="extracted and rendered to Markdown",
    then="output deterministic fixed-format Markdown with an Examples table",
)
def test_spec_exporter_renders_multi_clause_and_parametrized_examples():
    marker = pytest.mark.spec(
        Spec(
            given=("an active Session", "a mode update to <mode>"),
            when=("PATCH /metadata is sent",),
            then=("return HTTP <status>", "preserve the original mode"),
            notes="Mode is immutable after creation.",
        )
    )
    items = [
        _make_item(
            nodeid="tests/system/demo/test_demo.py::test_mode_update[invalid-400]",
            module_doc="Session Mode.\n\nMode is fixed at creation time.",
            marker=marker,
            params={"mode": "invalid", "status": 400},
        ),
        _make_item(
            nodeid="tests/system/demo/test_demo.py::test_mode_update[background-400]",
            module_doc="Session Mode.\n\nMode is fixed at creation time.",
            marker=marker,
            params={"mode": "background", "status": 400},
        ),
    ]
    scenarios = extract_specs_from_items(items)
    assert len(scenarios) == 1
    rendered = render_markdown(scenarios, title="Demo Spec", language_doc=None)
    assert "# Demo Spec" in rendered
    assert "| `system` | Session Mode | 1 |" in rendered
    assert "### Session Mode" in rendered
    assert "Mode is fixed at creation time." in rendered
    assert "#### 1. Mode update" in rendered
    assert "- **Given**:\n  - an active Session\n  - a mode update to <mode>" in rendered
    assert "- **When**: PATCH /metadata is sent" in rendered
    assert "- **Then**:\n  - return HTTP <status>\n  - preserve the original mode" in rendered
    assert "- **Notes**: Mode is immutable after creation." in rendered
    assert "| mode | status |" in rendered
    assert "| `'invalid'` | `400` |" in rendered
    assert "| `'background'` | `400` |" in rendered


@spec(
    given=(
        "collected pytest items with missing @spec, raw marks, malformed Feature docstrings, or "
        "unknown placeholders"
    ),
    when="validated by extract_specs_from_items",
    then="reject each invalid item with an actionable error message",
)
@pytest.mark.parametrize(
    ("item_kwargs", "match"),
    [
        pytest.param({"marker": None}, "missing @spec", id="missing-spec"),
        pytest.param(
            {"marker": pytest.mark.spec(given="a", when="b", then="c")},
            "instead of raw",
            id="raw-pytest-mark",
        ),
        pytest.param(
            {"module_doc": None, "marker": pytest.mark.spec(Spec(("a",), ("b",), ("c",)))},
            "missing module or Test\\* class Feature docstring",
            id="missing-feature-doc",
        ),
        pytest.param(
            {"module_doc": "# Heading", "marker": pytest.mark.spec(Spec(("a",), ("b",), ("c",)))},
            "must not start with '#'",
            id="markdown-heading-feature",
        ),
        pytest.param(
            {
                "module_doc": "Given a, when b, then c.",
                "marker": pytest.mark.spec(Spec(("a",), ("b",), ("c",))),
            },
            "must name a Feature",
            id="gwt-in-feature-doc",
        ),
        pytest.param(
            {
                "module_doc": "Line 1\nLine 2 without blank line",
                "marker": pytest.mark.spec(Spec(("a",), ("b",), ("c",))),
            },
            "blank line after the title",
            id="missing-blank-line-in-feature-doc",
        ),
        pytest.param(
            {
                "marker": pytest.mark.spec(Spec(("a <missing_param>",), ("b",), ("c",))),
                "params": {"mode": "x"},
            },
            "not found in @pytest.mark.parametrize",
            id="unknown-placeholder",
        ),
    ],
)
def test_spec_exporter_rejects_invalid_spec_items(item_kwargs, match):
    with pytest.raises(AssertionError, match=match):
        extract_specs_from_items([_make_item(**item_kwargs)])


@spec(
    given="a test decorated with @spec",
    when="collected and executed under the spec_export pytest plugin",
    then=[
        "attach spec_given, spec_when, and spec_then to item.user_properties",
        "render a Specification section in failure reports",
        "export deterministic Markdown via --export-spec without executing tests",
    ],
)
def test_spec_plugin_hooks_and_cli_export(request: pytest.FixtureRequest, tmp_path: Path):
    props = dict(request.node.user_properties)
    assert props["spec_given"] == "a test decorated with @spec"
    assert props["spec_when"] == "collected and executed under the spec_export pytest plugin"
    assert "attach spec_given" in props["spec_then"]

    failing_file = tmp_path / "test_failing_sample.py"
    failing_file.write_text(
        '"""Sample Feature."""\n\n'
        "from tests._support.spec import spec\n\n"
        '@spec(given="a precondition", when="an action fails", then="show contract context")\n'
        "def test_sample_failure():\n"
        "    assert False\n",
        encoding="utf-8",
    )
    fail_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(ROOT / "pyproject.toml"),
            "-q",
            "--no-header",
            str(failing_file),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_run.returncode == 1
    assert "Specification" in fail_run.stdout
    assert "Given: a precondition" in fail_run.stdout
    assert "When: an action fails" in fail_run.stdout
    assert "Then: show contract context" in fail_run.stdout

    exported = tmp_path / "spec.md"
    export_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(ROOT / "pyproject.toml"),
            "-q",
            "--no-header",
            f"--export-spec={exported}",
            "--export-spec-no-language-doc",
            str(failing_file),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert export_run.returncode == 0, export_run.stderr or export_run.stdout
    content = exported.read_text(encoding="utf-8")
    assert "### Sample Feature" in content
    assert "- **Given**: a precondition" in content


@spec(
    given="all tests and support modules under tests/",
    when="audited",
    then=[
        "none import private duraagent internals or bypass unconditionally",
        (
            "every collected test across all three levels has a valid Feature docstring and typed "
            "@spec(...)"
        ),
    ],
)
def test_all_tests_follow_spec_as_code_guardrails(subtests: pytest.Subtests):
    for path in sorted(TESTS.rglob("*.py")):
        label = path.relative_to(ROOT).as_posix()
        with subtests.test(msg=label):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=label)
            assert_no_private_duraagent_imports(tree, label=label)
            assert_no_unconditional_bypass(tree, label=label)

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header", "--check-specs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


@spec(
    given="all Web frontend Vitest suites under packages/duraagent-clients-web/src/__tests__/",
    when="audited for Spec-as-Code compliance",
    then=(
        "every test file declares Given-When-Then specs via spec(...) "
        "with no bare it()/test() or skips"
    ),
)
def test_web_vitest_suites_follow_spec_as_code_guardrails(subtests: pytest.Subtests):
    web_tests_dir = ROOT / "packages" / "duraagent-clients-web" / "src" / "__tests__"
    test_files = sorted(web_tests_dir.glob("*.test.ts*"))
    assert test_files, f"No Web Vitest files found under {web_tests_dir}"
    bare_test_re = re.compile(r"(?m)^\s*(?:it|test)(?:\.(?:skip|only|todo))?\s*\(")
    for path in test_files:
        label = path.relative_to(ROOT).as_posix()
        with subtests.test(msg=label):
            source = path.read_text(encoding="utf-8")
            assert "spec(" in source, f"{label}: missing spec(...) Given-When-Then declarations"
            assert not bare_test_re.search(source), (
                f"{label}: use spec({{ given, when, then }}, ...) instead of bare it()/test()"
            )
