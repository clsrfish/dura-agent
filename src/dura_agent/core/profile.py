"""Reusable agent configuration, independent of file formats and extension factories."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from dura_agent.core.session.models import ModelSettings


class ExtensionSpec(BaseModel):
    """Select a registered extension by identity, never by a Python import path."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    config: dict[str, JsonValue] = Field(default_factory=dict)


class ResourceDocument(BaseModel):
    """Parsed resource content, not a file handle; optional paths record provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    content: str
    relative_path: str | None = None
    resources: dict[str, str] = Field(default_factory=dict)


class AgentProfile(BaseModel):
    """Configuration template for creating a Session, not a running Agent.

    Loaders resolve references and composition builds tools and extensions; this
    model only stores declarations. Restoring a Session uses its persisted effective
    configuration, not a new Profile that would overwrite historical choices.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    system_prompt: str
    description: str | None = None
    relative_path: str | None = None
    model: ModelSettings | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    skills: tuple[ResourceDocument, ...] = ()
    commands: tuple[ResourceDocument, ...] = ()
    extensions: tuple[ExtensionSpec, ...] = ()
    max_operations_per_run: int | None = Field(default=None, gt=0)
    builtin_tools: tuple[str, ...] = ()

    @model_validator(mode="after")
    def unique_contributions(self) -> Self:
        if len(set(self.builtin_tools)) != len(self.builtin_tools):
            raise ValueError("builtin_tools must not contain duplicate names")
        if len({spec.id for spec in self.extensions}) != len(self.extensions):
            raise ValueError("duplicate extensions declaration")
        for kind, resources in (("skill", self.skills), ("command", self.commands)):
            if len({resource.name for resource in resources}) != len(resources):
                raise ValueError(f"duplicate {kind} name")
        return self
