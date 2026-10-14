from __future__ import annotations

from pydantic import BaseModel, ConfigDict, JsonValue

from dura_agent.core.profile import ResourceDocument

type FrontmatterValue = JsonValue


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
