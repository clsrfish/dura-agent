"""Pytest plugin for @spec validation, failure context, JUnit metadata, and Markdown export."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests._support.paths import ROOT
from tests._support.spec import SPEC_MARK_NAME, Spec

LANGUAGE_DOC = ROOT / "docs" / "ubiquitous-language.md"

LEVEL_ORDER = ("acceptance", "system", "integration", "unittests")
LEVEL_TITLES = {
    "acceptance": "Acceptance Specifications",
    "system": "System Specifications",
    "integration": "Integration Specifications",
    "unittests": "Unit Specifications",
}

_PLACEHOLDER_RE = re.compile(r"<([A-Za-z_][A-Za-z0-9_]*)>")

_FEATURE_FORMAT_HINT = (
    'Expected module or Test* class docstring: single-line Feature title (no leading "#" or '
    '"Given "), optionally followed by a blank line and description paragraph.'
)
_SPEC_USAGE_HINT = (
    'Decorate every test_* with @spec(given="...", when="...", then="...") '
    "from tests._support.spec."
)


@dataclass(frozen=True)
class SpecScenario:
    """One behavioral scenario collected from pytest items."""

    level: str
    feature: str
    feature_description: str
    title: str
    given: tuple[str, ...]
    when: tuple[str, ...]
    then: tuple[str, ...]
    source: str
    notes: str = ""
    example_columns: tuple[str, ...] = ()
    examples: tuple[tuple[str, ...], ...] = ()


def _validate_feature_docstring(doc: str | None, *, location: str) -> tuple[str, str]:
    if not doc or not doc.strip():
        return "", ""
    lines = doc.strip().splitlines()
    first = lines[0].strip()
    if first.startswith("#"):
        raise AssertionError(
            f"{location}: Feature docstring title must not start with '#' (got {first!r}). "
            f"{_FEATURE_FORMAT_HINT}"
        )
    if first.lower().startswith("given "):
        raise AssertionError(
            f"{location}: Feature docstring title must name a Feature, not a Given-When-Then "
            f"scenario (got {first!r}). {_FEATURE_FORMAT_HINT}"
        )
    if len(lines) > 1 and lines[1].strip() != "":
        raise AssertionError(
            f"{location}: multi-line Feature docstring must have a blank line after the title "
            f"line. {_FEATURE_FORMAT_HINT}"
        )
    title = first.rstrip(".")
    body = "\n".join(lines[2:]).strip() if len(lines) > 2 else ""
    return title, body


def _humanize_test_name(nodeid: str) -> str:
    func_name = nodeid.rsplit("::", 1)[-1]
    stem = func_name.removeprefix("test_")
    return stem.replace("_", " ").strip().capitalize()


def _infer_level(nodeid: str) -> str:
    parts = Path(nodeid.split("::", 1)[0]).parts
    if len(parts) >= 3 and parts[0] == "tests" and parts[1] in LEVEL_TITLES:
        return parts[1]
    return "unittests"


def _format_example_value(value: object) -> str:
    text = repr(value)
    text = " ".join(text.split())
    if len(text) > 80:
        text = f"{text[:77]}..."
    return text.replace("|", "\\|")


def _extract_placeholders(spec_obj: Spec) -> tuple[str, ...]:
    seen: list[str] = []
    for clause in (*spec_obj.given, *spec_obj.when, *spec_obj.then):
        for match in _PLACEHOLDER_RE.finditer(clause):
            name = match.group(1)
            if name not in seen:
                seen.append(name)
    return tuple(seen)


def extract_specs_from_items(items: Sequence[pytest.Item]) -> list[SpecScenario]:
    """Validate and extract SpecScenario entries from collected pytest items."""
    grouped: dict[str, list[pytest.Item]] = defaultdict(list)
    for item in items:
        base_nodeid = item.nodeid.split("[", 1)[0]
        grouped[base_nodeid].append(item)

    scenarios: list[SpecScenario] = []
    for base_nodeid, group in grouped.items():
        first = group[0]
        marker = first.get_closest_marker(SPEC_MARK_NAME)
        if marker is None:
            raise AssertionError(f"{base_nodeid}: missing @spec(...) decorator. {_SPEC_USAGE_HINT}")
        if len(marker.args) != 1 or not isinstance(marker.args[0], Spec) or marker.kwargs:
            raise AssertionError(
                f"{base_nodeid}: use typed @spec(given=..., when=..., then=...) instead of raw "
                f"@pytest.mark.spec(...). {_SPEC_USAGE_HINT}"
            )
        spec_obj = marker.args[0]

        module = getattr(first, "module", None)
        cls = getattr(first, "cls", None)
        path_part = base_nodeid.split("::", 1)[0]
        module_feature = _validate_feature_docstring(
            getattr(module, "__doc__", None),
            location=f"{path_part}:1",
        )
        cls_feature = (
            _validate_feature_docstring(
                getattr(cls, "__doc__", None),
                location=f"{path_part}::{cls.__name__}",
            )
            if cls is not None
            else ("", "")
        )
        feature_title, feature_desc = cls_feature if cls_feature[0] else module_feature
        if not feature_title:
            raise AssertionError(
                f"{base_nodeid}: missing module or Test* class Feature docstring. "
                f"{_FEATURE_FORMAT_HINT}"
            )

        placeholders = _extract_placeholders(spec_obj)
        example_columns: tuple[str, ...] = ()
        examples: list[tuple[str, ...]] = []
        callspecs = [cs for item in group if (cs := getattr(item, "callspec", None)) is not None]
        if callspecs and placeholders:
            available = set(callspecs[0].params.keys())
            missing = [name for name in placeholders if name not in available]
            if missing:
                raise AssertionError(
                    f"{base_nodeid}: @spec placeholder(s) {missing} not found in "
                    f"@pytest.mark.parametrize parameters {sorted(available)}."
                )
            example_columns = placeholders
            for cs in callspecs:
                row = tuple(_format_example_value(cs.params[col]) for col in example_columns)
                examples.append(row)

        scenarios.append(
            SpecScenario(
                level=_infer_level(base_nodeid),
                feature=feature_title,
                feature_description=feature_desc,
                title=_humanize_test_name(base_nodeid),
                given=spec_obj.given,
                when=spec_obj.when,
                then=spec_obj.then,
                notes=spec_obj.notes,
                source=base_nodeid,
                example_columns=example_columns,
                examples=tuple(examples),
            )
        )

    return scenarios


def _get_valid_spec(item: pytest.Item) -> Spec | None:
    marker = item.get_closest_marker(SPEC_MARK_NAME)
    if (
        marker is None
        or len(marker.args) != 1
        or not isinstance(marker.args[0], Spec)
        or marker.kwargs
    ):
        return None
    return marker.args[0]


def _format_spec_section(spec_obj: Spec) -> str:
    lines: list[str] = []
    for label, clauses in (
        ("Given", spec_obj.given),
        ("When", spec_obj.when),
        ("Then", spec_obj.then),
    ):
        if len(clauses) == 1:
            lines.append(f"{label}: {clauses[0]}")
        else:
            lines.append(f"{label}:")
            lines.extend(f"  - {clause}" for clause in clauses)
    if spec_obj.notes:
        lines.append(f"Notes: {spec_obj.notes}")
    return "\n".join(lines)


def _attach_user_properties(items: Sequence[pytest.Item]) -> None:
    for item in items:
        spec_obj = _get_valid_spec(item)
        if spec_obj is None:
            continue
        item.user_properties.extend(
            [
                ("spec_given", " ; ".join(spec_obj.given)),
                ("spec_when", " ; ".join(spec_obj.when)),
                ("spec_then", " ; ".join(spec_obj.then)),
            ]
        )
        if spec_obj.notes:
            item.user_properties.append(("spec_notes", spec_obj.notes))


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("spec", "Typed @spec living specification checks and Markdown export")
    group.addoption(
        "--check-specs",
        action="store_true",
        default=False,
        help=(
            "Validate Feature docstrings, typed @spec(...), and <param> bindings "
            "without running tests."
        ),
    )
    group.addoption(
        "--export-spec",
        action="store",
        default=None,
        metavar="PATH",
        help="Export collected @spec(...) scenarios as Markdown to PATH without running tests.",
    )
    group.addoption(
        "--export-spec-no-language-doc",
        action="store_true",
        default=False,
        help="Omit docs/ubiquitous-language.md when exporting with --export-spec.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _attach_user_properties(items)
    check_specs = bool(config.getoption("--check-specs"))
    export_target: str | None = config.getoption("--export-spec")
    if not check_specs and export_target is None:
        return

    try:
        scenarios = extract_specs_from_items(items)
    except AssertionError as exc:
        raise pytest.UsageError(str(exc)) from None

    if export_target is not None:
        markdown = render_markdown(
            scenarios,
            language_doc=(
                None if config.getoption("--export-spec-no-language-doc") else LANGUAGE_DOC
            ),
        )
        output_path = Path(export_target)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")


def pytest_runtestloop(session: pytest.Session) -> bool | None:
    if session.config.getoption("--check-specs") or session.config.getoption("--export-spec"):
        return True
    return None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.failed:
        spec_obj = _get_valid_spec(item)
        if spec_obj is not None:
            report.sections.append(("Specification", _format_spec_section(spec_obj)))
    return report


def _render_clauses(label: str, clauses: tuple[str, ...]) -> list[str]:
    if len(clauses) == 1:
        return [f"- **{label}**: {clauses[0]}"]
    lines = [f"- **{label}**:"]
    lines.extend(f"  - {clause}" for clause in clauses)
    return lines


def render_markdown(
    scenarios: Sequence[SpecScenario],
    *,
    title: str = "dura-agent Specification",
    language_doc: Path | None = LANGUAGE_DOC,
) -> str:
    """Render collected scenarios into a deterministic Markdown specification."""
    lines: list[str] = [
        f"# {title}",
        "",
        "> Generated from executable `@spec(...)` tests. "
        "Do not edit manually; update the owning tests and re-export.",
        "",
    ]

    if language_doc is not None and language_doc.is_file():
        doc_body = language_doc.read_text(encoding="utf-8").strip()
        if doc_body.startswith("# "):
            _, _, doc_body = doc_body.partition("\n")
            doc_body = doc_body.lstrip("\n")
        lines.extend(["## Domain Vocabulary & Architectural Boundaries", "", doc_body, ""])

    by_level: dict[str, dict[str, list[SpecScenario]]] = defaultdict(lambda: defaultdict(list))
    for item in scenarios:
        by_level[item.level][item.feature].append(item)

    ordered_levels = [lvl for lvl in LEVEL_ORDER if lvl in by_level]

    lines.extend(["## Summary", ""])
    if not scenarios:
        lines.extend(["No specification scenarios found.", ""])
        return "\n".join(lines)

    lines.extend(["| Level | Feature | Scenarios |", "| --- | --- | ---: |"])
    for level in ordered_levels:
        for feature in sorted(by_level[level]):
            lines.append(f"| `{level}` | {feature} | {len(by_level[level][feature])} |")
    lines.append("")

    for level in ordered_levels:
        heading = LEVEL_TITLES.get(level, f"{level.capitalize()} Specifications")
        lines.extend([f"## {heading}", ""])
        for feature in sorted(by_level[level]):
            items = by_level[level][feature]
            lines.extend([f"### {feature}", ""])
            feature_desc = next(
                (it.feature_description for it in items if it.feature_description), ""
            )
            if feature_desc:
                lines.extend([feature_desc, ""])
            for idx, item in enumerate(items, start=1):
                lines.extend([f"#### {idx}. {item.title}", ""])
                lines.extend(_render_clauses("Given", item.given))
                lines.extend(_render_clauses("When", item.when))
                lines.extend(_render_clauses("Then", item.then))
                if item.notes:
                    lines.append(f"- **Notes**: {item.notes}")
                lines.append(f"- **Source**: `{item.source}`")
                if item.example_columns and item.examples:
                    lines.extend(
                        [
                            "",
                            "| " + " | ".join(item.example_columns) + " |",
                            "| " + " | ".join("---" for _ in item.example_columns) + " |",
                        ]
                    )
                    for row in item.examples:
                        lines.append("| " + " | ".join(f"`{cell}`" for cell in row) + " |")
                lines.append("")

    return "\n".join(lines)
