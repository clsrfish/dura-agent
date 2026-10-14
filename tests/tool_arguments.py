from pydantic import BaseModel, ConfigDict


class EmptyArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AddArguments(EmptyArguments):
    left: int
    right: int


class DeployArguments(EmptyArguments):
    region: str
