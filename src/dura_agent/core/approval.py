"""Approval requested by an interceptor, never a tool result."""

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from dura_agent.core._validation import validate_actor, validate_receipt


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    prompt: str
    allowed_actors: tuple[str, ...] = Field(min_length=1)
    expires_at: AwareDatetime | None = None

    @field_validator("allowed_actors")
    @classmethod
    def validate_actors(cls, actors: tuple[str, ...]) -> tuple[str, ...]:
        for actor in actors:
            validate_actor(actor)
        return actors


class ApprovalResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(min_length=1)
    actor_id: str = Field(min_length=1)
    approved: bool = Field(strict=True)

    _actor = field_validator("actor_id")(validate_actor)


def validate_approval(
    request: ApprovalRequest, response: ApprovalResponse, *, now: datetime | None = None
) -> None:
    if response.request_id != request.request_id:
        raise ValueError("response request_id does not match the pending approval")
    validate_receipt(
        actor_id=response.actor_id,
        allowed_actors=request.allowed_actors,
        expires_at=request.expires_at,
        received_at=now if now is not None else datetime.now(UTC),
    )
