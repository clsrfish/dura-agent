from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.extensions.spec import ExtensionSpec
from dura_agent.profiles.frontmatter import parse_frontmatter
from dura_agent.profiles.models import AgentCatalog, AgentDocument, AgentProfile, ResourceDocument


class _AgentFrontmatter(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str | None = None
    description: str | None = None
    skills: list[str] = Field(default_factory=list)
    commands: list[str] = Field(default_factory=list)
    builtin_tools: list[str] = Field(default_factory=list)
    extensions: list[ExtensionSpec] = Field(default_factory=list)
    max_operations_per_run: int | None = Field(default=None, gt=0)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


def load_agent_catalog(root: str | Path) -> AgentCatalog:
    root_path = Path(root).resolve()
    agents_root = root_path / ".agents"
    _check_path(agents_root, root_path)

    skills = _read_resources(agents_root, directory="skills")
    commands = _read_resources(agents_root, directory="commands")
    agent_docs = _read_agent_documents(agents_root)
    return AgentCatalog(
        root=str(root_path),
        skills=skills,
        commands=commands,
        agents=agent_docs,
    )


def load_agent_profile(root: str | Path, name: str) -> AgentProfile:
    return resolve_agent_profile(load_agent_catalog(root), name=name)


def resolve_agent_profile(catalog: AgentCatalog, *, name: str) -> AgentProfile:
    document = next((item for item in catalog.agents if item.name == name), None)
    if document is None:
        raise LookupError(f"agent not found: {name}")

    frontmatter = _AgentFrontmatter.model_validate(document.frontmatter)
    skills = _resolve_resources(
        catalog.skills,
        references=frontmatter.skills,
        resource_type="skill",
    )
    commands = _resolve_resources(
        catalog.commands,
        references=frontmatter.commands,
        resource_type="command",
    )

    if frontmatter.name is not None and frontmatter.name != document.name:
        raise ValueError("agent frontmatter name must match the .agent.md filename")
    if len(set(frontmatter.builtin_tools)) != len(frontmatter.builtin_tools):
        raise ValueError("builtin_tools must not contain duplicate names")
    if len({spec.id for spec in frontmatter.extensions}) != len(frontmatter.extensions):
        raise ValueError("duplicate extensions declaration")

    return AgentProfile(
        name=document.name,
        relative_path=document.relative_path,
        description=frontmatter.description,
        system_prompt=document.body,
        metadata=frontmatter.metadata,
        skills=skills,
        commands=commands,
        extensions=tuple(frontmatter.extensions),
        max_operations_per_run=frontmatter.max_operations_per_run,
        builtin_tools=tuple(frontmatter.builtin_tools),
    )


def _read_resources(
    agents_root: Path,
    *,
    directory: str,
) -> tuple[ResourceDocument, ...]:
    base = agents_root / directory
    _check_path(base, agents_root)
    if not base.exists():
        return ()
    if not base.is_dir():
        raise ValueError(f"{directory} resources must be a directory: {base}")
    if directory == "skills":
        return _read_skill_bundles(base, agents_root)
    documents: list[ResourceDocument] = []
    names: set[str] = set()
    paths = sorted(base.rglob("*"))
    for path in paths:
        _check_path(path, base)
    for file_path in paths:
        if not file_path.is_file() or any(
            part.startswith(".") for part in file_path.relative_to(base).parts
        ):
            continue
        name = file_path.stem
        if name in names:
            raise ValueError(f"duplicate {directory} resource name: {name}")
        names.add(name)
        relative_path = str(file_path.relative_to(agents_root))
        documents.append(
            ResourceDocument(
                name=name,
                relative_path=relative_path,
                content=file_path.read_text(encoding="utf-8"),
            )
        )
    return tuple(documents)


def _read_skill_bundles(base: Path, agents_root: Path) -> tuple[ResourceDocument, ...]:
    documents: list[ResourceDocument] = []
    for bundle in sorted(base.iterdir()):
        _check_path(bundle, base)
        if bundle.name.startswith("."):
            continue
        skill_file = bundle / "SKILL.md"
        if (
            not bundle.is_dir()
            or not any(path.name == "SKILL.md" for path in bundle.iterdir())
            or not skill_file.is_file()
        ):
            raise ValueError(f"invalid skill layout: expected <skill>/SKILL.md, found {bundle}")
        _check_path(skill_file, bundle)
        documents.append(
            ResourceDocument(
                name=bundle.name,
                relative_path=str(skill_file.relative_to(agents_root)),
                content=skill_file.read_text(encoding="utf-8"),
                resources=_bundle_resources(bundle),
            )
        )
    return tuple(documents)


def _read_agent_documents(agents_root: Path) -> tuple[AgentDocument, ...]:
    base = agents_root / "agents"
    _check_path(base, agents_root)
    if not base.exists():
        return ()
    documents: list[AgentDocument] = []
    for file_path in sorted(base.glob("*.agent.md")):
        _check_path(file_path, base)
        name = file_path.name.removesuffix(".agent.md")
        content = file_path.read_text(encoding="utf-8")
        frontmatter, body = parse_frontmatter(content)
        _AgentFrontmatter.model_validate(frontmatter)
        documents.append(
            AgentDocument(
                name=name,
                relative_path=str(file_path.relative_to(agents_root)),
                frontmatter=frontmatter,
                body=body,
                content=content,
            )
        )
    return tuple(documents)


def _resolve_resources(
    resources: tuple[ResourceDocument, ...],
    *,
    references: list[str],
    resource_type: str,
) -> tuple[ResourceDocument, ...]:
    if len(set(references)) != len(references):
        raise ValueError(f"duplicate {resource_type} reference")
    resolved: list[ResourceDocument] = []
    for reference in references:
        target = next((item for item in resources if item.name == reference), None)
        if target is None:
            raise LookupError(f"{resource_type} not found: {reference}")
        resolved.append(target)
    return tuple(resolved)


def _check_path(path: Path, root: Path) -> None:
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"resource path escapes its root: {path}")


def _bundle_resources(bundle: Path) -> dict[str, str]:
    resources: dict[str, str] = {}
    for path in sorted(bundle.rglob("*")):
        _check_path(path, bundle)
        relative = path.relative_to(bundle)
        if (
            path.is_file()
            and relative.as_posix() != "SKILL.md"
            and not any(part.startswith(".") for part in relative.parts)
        ):
            try:
                resources[relative.as_posix()] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(f"skill resources must be UTF-8 text: {relative}") from error
    return resources


def load_skill_documents(root: str | Path) -> tuple[ResourceDocument, ...]:
    """Freeze skill bodies and bundled text resources from a project root."""
    root_path = Path(root).resolve()
    agents_root = root_path / ".agents"
    _check_path(agents_root, root_path)
    return _read_resources(agents_root, directory="skills")
