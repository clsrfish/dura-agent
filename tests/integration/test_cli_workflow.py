import asyncio
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import _service_harness as bootstrap
import httpx
import pytest

from duraagent.harness.domain import (
    AnswerEvent,
    ModelSettings,
    Session,
    SessionChoices,
    ToolProposal,
)
from duraagent.harness.extensions.api import BoundTool, CallContributions, Extension, ToolDefinition
from duraagent.harness.runtime import (
    AssignmentTerms,
    Continue,
    ModelResponse,
    Reject,
    Wait,
    create_runtime,
)
from duraagent.services.infrastructure.llm.providers.copilot import CopilotProvider
from duraagent.services.infrastructure.storage.sqlite import SqliteStore

MODEL = "github_copilot/gpt-4.1"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path / "credentials"))

    def forbidden(*args, **kwargs):
        raise AssertionError("CLI acceptance must not access the network")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)


@pytest.fixture
def provider(monkeypatch):
    requests, responses = [], []

    async def complete(self, context):
        requests.append(context)
        assert responses, "Unexpected model invocation"
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return ModelResponse(
            session_id=context.session_id, call_id=context.request.call_id, **result
        )

    monkeypatch.setattr(CopilotProvider, "complete", complete)
    return requests, responses


@pytest.fixture
def store(tmp_path):
    return SqliteStore(location=tmp_path / "store", now=lambda: datetime.now(UTC))


@pytest.fixture
def invoke(store, capsys):
    def call(*arguments):
        code = bootstrap.main(["--store", str(store.path.parent), *arguments])
        output = capsys.readouterr()
        return code, json.loads(output.out) if output.out else None, output.err

    return call


@pytest.fixture
def install_extension(monkeypatch):
    def install(extension):
        module = ModuleType("cli_capabilities")
        module.build = lambda: extension
        monkeypatch.setitem(sys.modules, module.__name__, module)
        return ("--extension", "cli_capabilities:build")

    return install


def restored(store):
    history = asyncio.run(store.read_history(session_id="demo"))
    return Session.replay(entry.event for entry in history)


def test_create_send_and_idempotent_resume_use_fixed_choices(invoke, store, provider):
    requests, responses = provider
    code, report, error = invoke(
        "create",
        "demo",
        "--model",
        MODEL,
        "--system-prompt",
        "Be brief",
        "--reasoning-effort",
        "low",
    )
    assert code == 0 and not error and report["state"] == "idle"
    code, _, error = invoke("create", "demo", "--model", "github_copilot/another")
    assert code == 1 and "already exists" in error
    responses.append({"content": "5"})
    code, report, error = invoke("send", "demo", "2 + 3?", "--input-id", "message-1")
    assert code == 0 and not error
    assert report["latest_model_result"]["content"] == "5"
    assert report["admission"] == {"created": True, "event_id": "message-1"}
    original = restored(store).history
    code, report, _ = invoke("send", "demo", "ignored replacement", "--input-id", "message-1")
    assert code == 0 and not report["admission"]["created"]
    assert invoke("resume", "demo")[0] == 0
    assert restored(store).history == original
    assert len(requests) == 1
    assert requests[0].model_input.system_prompt == "Be brief"
    assert requests[0].model_input.model == ModelSettings(name=MODEL, reasoning_effort="low")
    code, history, _ = invoke("history", "demo")
    assert code == 0 and len(history) == len(original)
    assert [entry["index"] for entry in history] == list(range(len(history)))
    assert history[-1]["event"]["record"]["type"] == "ModelResultEvent"


@pytest.mark.parametrize("command", ["send", "resume", "status", "history", "answer", "confirm"])
def test_missing_session_is_not_created_by_a_non_creation_request(invoke, store, command):
    trailing = {
        "send": ["message"],
        "answer": ["question", "true"],
        "confirm": ["call", "--outcome", "succeeded", "--result", '"known"'],
    }.get(command, [])
    code, report, error = invoke(command, "demo", *trailing)
    assert code == 1 and report is None and "Unknown Session" in error
    assert asyncio.run(store.read_history(session_id="demo")) == ()


def test_missing_session_is_not_implicitly_created(invoke, store, provider):
    assert invoke("create", "another", "--model", MODEL)[0] == 0
    assert invoke("send", "demo", "message")[0] == 1
    assert asyncio.run(store.read_history(session_id="demo")) == ()
    assert not provider[0]


def test_lease_competition_reports_pending_admission(invoke, store, provider):
    requests, responses = provider
    invoke("create", "demo", "--model", MODEL)
    assert asyncio.run(store.acquire_run(session_id="demo", owner="other", lease_seconds=60))
    code, report, _ = invoke("send", "demo", "queued", "--input-id", "queued")
    assert code == 3 and report["state"] == "pending"
    assert report["pending_inputs"] == [{"event_id": "queued", "type": "UserInputEvent"}]
    assert requests == []
    assert invoke("status", "demo")[1]["state"] == "pending"
    asyncio.run(store.release_run(session_id="demo", owner="other"))
    responses.append({"content": "done"})
    assert invoke("resume", "demo")[0] == 0
    assert len(requests) == 1


class Approval:
    id = "approval"
    version = "1"
    phases = ("before",)
    binding: ClassVar[dict[str, object]] = {}

    async def intercept(self, context):
        answer = next((event for event in context.events if isinstance(event, AnswerEvent)), None)
        if answer is not None:
            return Continue() if answer.value else Reject(reason="Permission denied")
        question = context.question(
            "permission", {"prompt": "Continue?"}, answer_kind="decision", answer_version=7
        )
        return Wait(events=(question,), dependencies=(question.event_id,))


@pytest.mark.parametrize("approved", [True, False])
def test_question_answers_preserve_protocol_and_resume(
    invoke, store, provider, install_extension, approved
):
    requests, responses = provider
    flags = install_extension(
        Extension(
            id="approval", version="1", model_call=CallContributions(interceptors=(Approval(),))
        )
    )
    invoke(*flags, "create", "demo", "--model", MODEL)
    code, report, _ = invoke(*flags, "send", "demo", "work")
    assert code == 3 and report["state"] == "waiting" and not requests
    question = report["questions"][0]
    assert question["required"] and question["answer_version"] == 7
    assert invoke(*flags, "resume", "demo")[1]["questions"] == report["questions"]
    code, _, error = invoke(*flags, "answer", "demo", "absent", "true")
    assert code == 1 and "not open" in error
    responses.append({"content": "approved"})
    code, report, _ = invoke(
        *flags, "answer", "demo", question["question_id"], json.dumps(approved)
    )
    assert code == (0 if approved else 1)
    assert report["state"] == ("idle" if approved else "failed")
    assert report["questions"] == [] and len(requests) == int(approved)
    answer = next(event for event in restored(store).history if isinstance(event, AnswerEvent))
    assert answer.name == "decision" and answer.data_version == 7
    assert answer.origin_id == "approval" and answer.question_id == question["question_id"]
    assert invoke(*flags, "answer", "demo", question["question_id"], "true")[0] == 1


def test_inspection_does_not_load_capabilities_but_execution_requires_binding(
    invoke, store, provider, install_extension
):
    flags = install_extension(
        Extension(
            id="approval", version="1", model_call=CallContributions(interceptors=(Approval(),))
        )
    )
    invoke(*flags, "create", "demo", "--model", MODEL)
    invoke(*flags, "send", "demo", "work")
    before = restored(store).history
    for command in ("status", "history"):
        assert invoke("--extension", "missing_module:factory", command, "demo")[0] == 0
    code, _, error = invoke("send", "demo", "should not enter the inbox")
    assert code == 1 and "[binding_mismatch]" in error
    assert restored(store).history == before and not provider[0]
    assert asyncio.run(store.pending_inputs(session_id="demo")) == ()


def test_unknown_model_outcome_requires_explicit_text_confirmation(invoke, store, provider):
    requests, responses = provider
    invoke("create", "demo", "--model", MODEL)
    responses.append({"content": "partial", "stop_reason": "length"})
    code, report, _ = invoke("send", "demo", "work")
    assert code == 3 and report["state"] == "unresolved"
    call_id = report["active_calls"][0]["call_id"]
    assert report["active_calls"][0]["unresolved"] is not None
    assert invoke("resume", "demo")[0] == 3 and len(requests) == 1
    before = restored(store).history
    code, _, error = invoke("confirm", "demo", call_id, "--outcome", "succeeded", "--result", "5")
    assert code == 1 and "[confirmation_rejected]" in error and "requires text" in error
    assert restored(store).history == before
    code, report, _ = invoke(
        "confirm", "demo", call_id, "--outcome", "succeeded", "--result", '"known answer"'
    )
    assert code == 0 and report["latest_model_result"]["content"] == "known answer"
    assert restored(store).calls[call_id].result.confirmation is not None
    assert len(requests) == 1


def test_confirmation_cannot_contradict_known_staged_result(
    invoke, store, provider, install_extension
):
    class BrokenAfter:
        id = "after"
        version = "1"
        phases = ("after",)
        binding: ClassVar[dict[str, object]] = {}

        async def intercept(self, context):
            raise ValueError("After policy failed")

    flags = install_extension(
        Extension(
            id="after", version="1", model_call=CallContributions(interceptors=(BrokenAfter(),))
        )
    )
    invoke(*flags, "create", "demo", "--model", MODEL)
    provider[1].append({"content": "authoritative"})
    code, _, error = invoke(*flags, "send", "demo", "work")
    assert code == 1 and "Internal service failure" in error
    call_id = restored(store).active_call.request.call_id
    code, _, error = invoke(
        *flags, "confirm", "demo", call_id, "--outcome", "succeeded", "--result", '"invented"'
    )
    assert code == 1 and "[confirmation_rejected]" in error and "contradicts" in error
    assert (
        invoke(
            *flags,
            "confirm",
            "demo",
            call_id,
            "--outcome",
            "succeeded",
            "--result",
            '"authoritative"',
        )[0]
        == 0
    )
    assert len(provider[0]) == 1


@dataclass(frozen=True)
class AddArguments:
    value: int


def arithmetic(handler):
    async def prepare(arguments):
        return AssignmentTerms(
            arguments={"value": arguments.value}, result_schema={"type": "integer"}
        )

    return Extension(
        id="arithmetic",
        version="1",
        tools=(
            BoundTool(
                definition=ToolDefinition(
                    name="add",
                    input_schema={
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                ),
                arguments_type=AddArguments,
                handler=handler,
                prepare=prepare,
            ),
        ),
    )


def tool_response():
    return {
        "content": "",
        "tool_calls": (ToolProposal(proposal_id="one", name="add", arguments={"value": 4}),),
    }


def test_operation_bound_reports_pending_unaccepted_work(
    invoke, store, provider, install_extension
):
    effects = []

    async def add(arguments):
        effects.append(arguments.value)
        return arguments.value + 1

    extension = arithmetic(add)
    flags = install_extension(extension)

    async def create():
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            provider=CopilotProvider(),
            extensions=(extension,),
            default_session_config=SessionChoices(
                model=ModelSettings(name=MODEL),
                max_operations_per_run=1,
            ),
        )
        await runtime.initialize()
        await runtime.create_session(session_id="demo")

    asyncio.run(create())
    provider[1].extend([tool_response(), {"content": "5"}])
    code, report, _ = invoke(*flags, "send", "demo", "add")
    assert code == 3 and report["state"] == "pending" and report["active_calls"] == []
    assert effects == []
    assert invoke(*flags, "resume", "demo")[0] == 3
    assert effects == [4]
    assert invoke(*flags, "resume", "demo")[0] == 0
    before = restored(store).history
    assert invoke(*flags, "resume", "demo")[0] == 0
    assert restored(store).history == before and len(provider[0]) == 2 and effects == [4]


def test_uncertain_tool_is_confirmed_without_repeating_the_effect(
    invoke, store, provider, install_extension
):
    effects = []

    async def uncertain(arguments):
        effects.append(arguments.value)
        raise OSError("Effect result was lost")

    flags = install_extension(arithmetic(uncertain))
    invoke(*flags, "create", "demo", "--model", MODEL)
    provider[1].extend([tool_response(), {"content": "5"}])
    code, _, error = invoke(*flags, "send", "demo", "add")
    assert code == 1 and "Internal service failure" in error
    code, report, _ = invoke(*flags, "resume", "demo")
    assert code == 3 and report["state"] == "unresolved"
    call_id = report["active_calls"][0]["call_id"]
    code, report, _ = invoke(
        *flags, "confirm", "demo", call_id, "--outcome", "succeeded", "--result", "5"
    )
    assert code == 0 and report["latest_model_result"]["content"] == "5"
    assert effects == [4] and len(provider[0]) == 2
    assert restored(store).calls[call_id].tool_result.result == 5


@pytest.mark.parametrize("value", ["not-json", "NaN", "Infinity", "1e999", '{"a":1,"a":2}'])
def test_invalid_json_fails_before_creating_a_store(invoke, store, value):
    with pytest.raises(SystemExit) as error:
        invoke("answer", "demo", "question", value)
    assert error.value.code == 2 and not store.path.exists()


@pytest.mark.parametrize("value", ["", " "])
def test_create_requires_a_nonblank_provider_independent_model(invoke, store, value):
    with pytest.raises(SystemExit) as error:
        invoke("create", "demo", "--model", value)
    assert error.value.code == 2 and not store.path.exists()


@pytest.mark.parametrize(
    "specification", ["bad-format", "cli_capabilities:absent", "cli_capabilities:build"]
)
def test_invalid_extension_fails_before_store_creation(
    invoke, store, install_extension, specification
):
    install_extension(object())
    code, _, error = invoke("--extension", specification, "create", "demo", "--model", MODEL)
    assert code == 1 and error and not store.path.exists()


def test_provider_failure_is_durable_and_new_input_can_continue(invoke, store, provider):
    invoke("create", "demo", "--model", MODEL)
    provider[1].append(ValueError("Protocol error"))
    code, _, error = invoke("send", "demo", "fail", "--input-id", "failed-message")
    assert code == 1 and "Internal service failure" in error
    before = restored(store).history
    assert invoke("resume", "demo")[0] == 1
    assert restored(store).history == before and len(provider[0]) == 1
    provider[1].append({"content": "recovered"})
    assert invoke("send", "demo", "try again", "--input-id", "new-message")[0] == 0
    assert len(provider[0]) == 2


def test_optional_litellm_is_not_needed_for_create_inspect_or_idle_resume(invoke, monkeypatch):
    for name in tuple(sys.modules):
        if name.startswith("litellm."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "litellm", None)
    assert invoke("create", "demo", "--model", MODEL)[0] == 0
    assert invoke("status", "demo")[0] == 0
    assert invoke("history", "demo")[0] == 0
    assert invoke("resume", "demo")[0] == 0
    code, _, error = invoke("login")
    assert code == 1 and "duraagent-services[copilot]" in error


@pytest.mark.parametrize("saved", [True, False])
def test_login_is_synchronous_and_requires_saved_credentials(invoke, store, monkeypatch, saved):
    from litellm.llms.github_copilot.authenticator import Authenticator

    def login(self):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        print("Device authorization instructions")
        if saved:
            Path(self.access_token_file).write_text("offline-test-credential")
        return "offline-test-credential"

    monkeypatch.setattr(Authenticator, "get_access_token", login)
    code, report, error = invoke("login")
    if saved:
        assert code == 0 and report["authentication"] == "cached"
        assert not report["model_access_verified"]
    else:
        assert code == 1 and report is None and "not saved" in error
    assert "offline-test-credential" not in str(report) + error
    assert "Device authorization instructions" in error
    assert not store.path.exists()


def test_module_entrypoint_restores_completed_history_in_a_new_process(invoke, store, provider):
    invoke("create", "demo", "--model", MODEL)
    provider[1].append({"content": "persisted"})
    invoke("send", "demo", "message")
    before = restored(store).history
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).parent),
    }
    command = [
        sys.executable,
        "-c",
        "import runpy, sys; sys.modules['litellm'] = None; "
        "runpy.run_module('_service_harness', run_name='__main__')",
        "--store",
        str(store.path.parent),
        "resume",
        "demo",
    ]
    result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["latest_model_result"]["content"] == "persisted"
    assert restored(store).history == before
