from __future__ import annotations

import hashlib
import json
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class Operation(BaseModel):
    """One recoverable model or tool call, not a separate workflow.

    operation_id stays stable across waiting and recovery; events distinguish attempts
    with attempt_id. Arguments remain JSON until the tool boundary converts them to
    typed parameters, keeping persisted history independent of Python classes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation_id: str = Field(default_factory=lambda: str(uuid4()))
    kind: Literal["model", "tool"]
    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        """Bind passed decisions to exact inputs, preventing approval reuse after edits."""
        encoded = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(encoded.encode()).hexdigest()
