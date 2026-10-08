from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator


class SkillResource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    content: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            not value
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in value
            or path.as_posix() != value
            or value == "."
        ):
            raise ValueError("skill resource path must be a canonical relative path")
        return value


class SkillDefinition(BaseModel):
    """Immutable skill snapshot; its version binds the body and all resources."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    version: str = ""
    description: str = ""
    content: str
    resources: tuple[SkillResource, ...] = ()

    @model_validator(mode="after")
    def bind_version(self) -> SkillDefinition:
        if len({item.path for item in self.resources}) != len(self.resources):
            raise ValueError("duplicate skill resource path")
        canonical = json.dumps(
            {
                "name": self.name,
                "description": self.description,
                "content": self.content,
                "resources": {item.path: item.content for item in self.resources},
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if self.version and self.version != digest:
            raise ValueError("skill version does not match snapshot content")
        object.__setattr__(self, "version", digest)
        return self

    def to_tool_result(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "version": self.version,
            "content": self.content,
            "resources": [item.path for item in self.resources],
        }
