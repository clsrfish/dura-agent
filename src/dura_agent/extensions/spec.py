from pydantic import BaseModel, ConfigDict, Field, JsonValue


class ExtensionSpec(BaseModel):
    """An explicitly registered extension, never an import path."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    config: dict[str, JsonValue] = Field(default_factory=dict)
