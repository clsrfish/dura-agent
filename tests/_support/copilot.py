from copy import deepcopy

import httpx
import pytest

from duraagent.harness.domain import (
    ModelSettings,
    UserInputEvent,
)
from duraagent.harness.extensions.api import (
    ToolDefinition,
)
from duraagent.harness.extensions.github_copilot import (
    GitHubCopilotProvider,
)
from duraagent.harness.runtime import ModelContext, ModelDescriptor

MODEL = "github-copilot/openai/gpt-4.1"

TOOL = ToolDefinition(
    name="add",
    description="Add one to an integer.",
    input_schema={
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    },
)


def model_entry(model="gpt-4.1", vendor="OpenAI", **fields):
    return {
        "id": model,
        "vendor": vendor,
        "capabilities": {"type": "chat"},
        "supported_endpoints": ["/chat/completions"],
        **fields,
    }


@pytest.fixture
def authenticated(monkeypatch, tmp_path):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path / "credentials"))

    def no_network(*args, **kwargs):
        raise AssertionError("Offline provider acceptance must not access the network")

    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    import litellm
    from litellm.llms.github_copilot.authenticator import Authenticator

    monkeypatch.setattr(Authenticator, "get_api_key", lambda self: "offline-test-token")
    monkeypatch.setattr(Authenticator, "get_api_base", lambda self: "https://api.githubcopilot.com")

    return litellm


@pytest.fixture
def litellm(authenticated, monkeypatch):
    async def models(self):
        return tuple(
            ModelDescriptor(
                provider_id=self.instance_id,
                provider_type="github-copilot",
                vendor=vendor,
                model_id=model,
            )
            for vendor, model in (("openai", "gpt-4.1"), ("anthropic", "claude-sonnet-4"))
        )

    monkeypatch.setattr(GitHubCopilotProvider, "models", models)
    return authenticated


def wire_calls(*, arguments='{"value":2}', name="add", identity="proposal"):
    return [
        {
            "id": identity,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
    ]


def output(litellm, *, content="done", reason="stop", calls=None, refusal=None):
    response = litellm.ModelResponse(
        model="gpt-4.1",
        choices=[
            {
                "index": 0,
                "finish_reason": reason,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": calls,
                    "refusal": refusal,
                },
            }
        ],
    )
    response.choices[0].finish_reason = reason
    return response


def observed(kwargs, response):
    kwargs["logger_fn"](
        {
            "log_event_type": "post_api_call",
            "original_response": response.model_dump(),
        }
    )
    return response


@pytest.fixture
def completion(litellm, monkeypatch):
    calls = []
    responses = []

    async def complete(**kwargs):
        calls.append(deepcopy(kwargs))
        assert responses, "Unexpected model invocation"
        result = responses.pop(0)
        if isinstance(result, BaseException):
            raise result
        return observed(kwargs, result)

    monkeypatch.setattr(litellm, "acompletion", complete)
    return calls, responses


def model_context(
    *, events=None, tools=(), settings=None, prompt=None, system="System instructions"
):
    return ModelContext(
        events=(UserInputEvent(session_id="session", content="Hello"),)
        if events is None
        else events,
        model=settings or ModelSettings(name=MODEL),
        tools=tools,
        prompt=prompt,
        system_prompt=system,
    )
