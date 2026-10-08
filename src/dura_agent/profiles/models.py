from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dura_agent.extensions.spec import ExtensionSpec

type FrontmatterValue = JsonValue


class ResourceDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    relative_path: str
    content: str
    resources: dict[str, str] = Field(default_factory=dict)


class AgentDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    relative_path: str
    frontmatter: dict[str, FrontmatterValue]
    body: str
    content: str


class AgentCatalog(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    root: str
    skills: tuple[ResourceDocument, ...] = ()
    commands: tuple[ResourceDocument, ...] = ()
    agents: tuple[AgentDocument, ...] = ()


class AgentProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    relative_path: str
    description: str | None = None
    system_prompt: str
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    skills: tuple[ResourceDocument, ...] = ()
    commands: tuple[ResourceDocument, ...] = ()
    extensions: tuple[ExtensionSpec, ...] = ()
    max_operations_per_run: int | None = Field(default=None, gt=0)
    builtin_tools: tuple[str, ...] = ()
