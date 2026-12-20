"""CLI workflow durability, idempotency, and validation."""

import asyncio
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import httpx
import pytest
from litellm.llms.github_copilot.authenticator import Authenticator

from duraagent.harness.domain import (
    ModelResultEvent,
    ModelSettings,
    ModelToolCall,
    ResumeRequestedEvent,
    Session,
    SessionChoices,
    ToolCallRequestEvent,
    ToolResultEvent,
    TurnLimitReachedEvent,
)
from duraagent.harness.extensions.api import (
    BoundTool,
    Extension,
    ExtensionSpec,
    Json,
    ToolDefinition,
)
from duraagent.harness.extensions.builtin import builtin
from duraagent.harness.extensions.github_copilot import GitHubCopilotProvider, github_copilot
from duraagent.harness.runtime import (
    Await,
    Continue,
    ModelResponse,
    Reject,
    ToolResultSpec,
    create_runtime,
)
from duraagent.services.infrastructure.storage.sqlite import SqliteStore
from tests._support import service_harness as bootstrap
from tests._support.paths import ROOT
from tests._support.spec import spec

MODEL = "github-copilot/openai/gpt-4.1"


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

    async def complete(self, model_context, *, session_id, call_id):
        requests.append(model_context)
        assert responses, "Unexpected model invocation"
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return ModelResponse(session_id=session_id, call_id=call_id, **result)

    monkeypatch.setattr(GitHubCopilotProvider, "complete", complete)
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
    @dataclass(frozen=True)
    class Settings:
        pass

    def install(extension):
        module = ModuleType("cli_capabilities")

        def register(registry):
            if not isinstance(extension, Extension):
                raise ValueError("Invalid test extension")
            registry.register(extension.id, extension.version, Settings, lambda config: extension)
            return ExtensionSpec(id=extension.id, version=extension.version)

        monkeypatch.setattr(module, "build", register, raising=False)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        return ("--extension", "cli_capabilities:build")

    return install


def restored(store):
    history = asyncio.run(store.read_history(session_id="demo"))
    return Session.replay(entry.event for entry in history)


@spec(
    given="a Session created via the CLI with explicit model and reasoning choices",
    when="repeating create, send, and resume commands with existing IDs",
    then=(
        "duplicate creation fails, repeated event IDs are idempotent, and model calls use the "
        "fixed choices"
    ),
)
def test_create_send_and_idempotent_resume_use_fixed_choices(invoke, store, provider):
    requests, responses = provider
    code, report, error = invoke(
        "session",
        "create",
        "--session-id",
        "demo",
        "--model",
        MODEL,
        "--reasoning-effort",
        "low",
    )
    assert code == 0 and not error and report["calls"] == [] and report["version"] == 1
    code, _, error = invoke(
        "session", "create", "--session-id", "demo", "--model", "github-copilot/openai/another"
    )
    assert code == 1 and "already exists" in error
    responses.append({"content": "5"})
    code, report, error = invoke("session", "send", "demo", "2 + 3?", "--event-id", "message-1")
    assert code == 0 and not error
    assert report == {"session_id": "demo", "created": True, "event_id": "message-1"}
    last = restored(store).history[-1]
    assert isinstance(last, ModelResultEvent) and last.content == "5"
    original = restored(store).history
    code, report, _ = invoke(
        "session", "send", "demo", "ignored replacement", "--event-id", "message-1"
    )
    assert code == 0 and not report["created"]
    assert invoke("session", "resume", "demo", "--event-id", "resume-1")[0] == 0
    assert restored(store).history[:-1] == original
    assert isinstance(restored(store).history[-1], ResumeRequestedEvent)
    original = restored(store).history
    assert invoke("session", "resume", "demo", "--event-id", "resume-1")[0] == 0
    assert restored(store).history == original
    assert len(requests) == 1
    assert requests[0].system_prompt == ""
    assert requests[0].model == ModelSettings(name=MODEL, reasoning_effort="low")
    code, history, _ = invoke("session", "history", "demo")
    assert code == 0 and len(history) == len(original)
    assert [entry["index"] for entry in history] == list(range(len(history)))
    assert history[-1]["event"]["record"]["type"] == "ResumeRequestedEvent"


@spec(
    given="an empty store with no Session for the requested ID",
    when="running a non-creation CLI command",
    then="the command fails with an unknown Session error without creating a Session",
)
@pytest.mark.parametrize("command", ["send", "resume", "status", "history", "receipt"])
def test_missing_session_is_not_created_by_a_non_creation_request(invoke, store, command):
    trailing = {
        "send": ["message"],
        "receipt": ["call", '{"answer":true}'],
    }.get(command, [])
    code, report, error = invoke("session", command, "demo", *trailing)
    assert code == 1 and report is None and "Unknown Session" in error
    assert asyncio.run(store.read_history(session_id="demo")) == ()


@spec(
    given="a store containing a different Session",
    when="sending a message to an unknown Session ID",
    then="the CLI fails without creating the unknown Session or invoking the model",
)
def test_missing_session_is_not_implicitly_created(invoke, store, provider):
    assert invoke("session", "create", "--session-id", "another", "--model", MODEL)[0] == 0
    assert invoke("session", "send", "demo", "message")[0] == 1
    assert asyncio.run(store.read_history(session_id="demo")) == ()
    assert not provider[0]


@spec(
    given="another owner holding the active execution lease for a Session",
    when="sending user input via the CLI and resuming after the lease is released",
    then=(
        "the input is admitted as pending without running the model until the lease is released "
        "and resumed"
    ),
)
def test_lease_competition_reports_pending_admission(invoke, store, provider):
    requests, responses = provider
    invoke("session", "create", "--session-id", "demo", "--model", MODEL)
    assert asyncio.run(store.acquire_run(session_id="demo", owner="other", lease_seconds=60))
    code, report, _ = invoke("session", "send", "demo", "queued", "--event-id", "queued")
    assert code == 0 and report == {"session_id": "demo", "event_id": "queued", "created": True}
    assert requests == []
    assert invoke("session", "status", "demo")[1]["pending_inputs"] == [
        {"event_id": "queued", "type": "UserInputEvent", "disposition": "pending"}
    ]
    asyncio.run(store.release_run(session_id="demo", owner="other"))
    responses.append({"content": "done"})
    assert invoke("session", "resume", "demo")[0] == 0
    assert len(requests) == 1


class Approval:
    id = "approval"
    version = "1"
    phases = ("before",)

    @property
    def binding(self) -> dict[str, Json]:
        return {}

    async def intercept(self, session, call_id, point, *, report=None):
        request = session.derive_call(
            call_id,
            ToolCallRequestEvent(
                session_id=session.session_id,
                name="inquire",
                arguments={"prompt": "Continue?"},
            ),
            key="approval",
            point=point.point,
        )
        inquiry = next(
            (
                call
                for call in session.call(call_id).received(point.point)
                if call.request == request
            ),
            None,
        )
        if inquiry is not None and inquiry.result is not None:
            return (
                Continue()
                if inquiry.result.result["answer"]
                else Reject(reason="Permission denied")
            )
        return Await(calls=(request,))


@spec(
    given="a Session paused on a pending approval inquiry",
    when="submitting invalid, valid, and duplicate inquiry receipts via the CLI",
    then=(
        "unknown calls are rejected, valid receipts settle the model call once, and duplicates "
        "are idempotent"
    ),
)
@pytest.mark.parametrize("approved", [True, False])
def test_inquiry_receipts_preserve_protocol_and_resume(
    invoke, store, provider, install_extension, approved
):
    requests, responses = provider
    flags = install_extension(
        Extension(
            id="approval",
            version="1",
            tools=builtin().tools,
            model_call=(Approval(),),
        )
    )
    invoke(*flags, "session", "create", "--session-id", "demo", "--model", MODEL)
    code, report, _ = invoke(*flags, "session", "send", "demo", "work")
    assert code == 0 and report["created"] and not requests
    report = invoke(*flags, "session", "status", "demo")[1]
    inquiry = next(
        call for call in report["calls"] if call["kind"] == "tool" and call["start"] is not None
    )
    assert inquiry["start"]["record"]["fields"]["call_id"] == inquiry["call_id"]
    assert invoke(*flags, "session", "resume", "demo")[1]["created"]
    assert invoke(*flags, "session", "status", "demo")[1]["calls"] == report["calls"]
    code, _, error = invoke(*flags, "session", "receipt", "demo", "absent", '{"answer":true}')
    assert code == 1 and "[invalid_request]" in error
    responses.append({"content": "approved"})
    code, report, _ = invoke(
        *flags,
        "session",
        "receipt",
        "demo",
        inquiry["call_id"],
        json.dumps({"answer": approved}),
    )
    assert code == 0 and report["created"]
    assert restored(store).quiescent and len(requests) == int(approved)
    last = restored(store).history[-1]
    assert isinstance(last, ModelResultEvent)
    assert last.outcome == ("succeeded" if approved else "failed")
    answer = next(
        event
        for event in restored(store).history
        if isinstance(event, ToolResultEvent) and event.call_id == inquiry["call_id"]
    )
    assert isinstance(answer, ToolResultEvent) and answer.result == {"answer": approved}
    retry = invoke(
        *flags,
        "session",
        "receipt",
        "demo",
        inquiry["call_id"],
        json.dumps({"answer": approved}),
    )[1]
    assert retry["created"] is False


@spec(
    given="a Session bound to an extension capability",
    when="running status and history without that extension versus sending new input",
    then=(
        "read-only inspection succeeds without loading extensions while sending fails with "
        "binding_mismatch"
    ),
)
def test_inspection_does_not_load_capabilities_but_execution_requires_binding(
    invoke, store, provider, install_extension
):
    flags = install_extension(
        Extension(
            id="approval",
            version="1",
            tools=builtin().tools,
            model_call=(Approval(),),
        )
    )
    invoke(*flags, "session", "create", "--session-id", "demo", "--model", MODEL)
    invoke(*flags, "session", "send", "demo", "work")
    before = restored(store).history
    for command in ("status", "history"):
        assert invoke("--extension", "missing_module:factory", "session", command, "demo")[0] == 0
    code, _, error = invoke("session", "send", "demo", "should not enter the inbox")
    assert code == 1 and "[binding_mismatch]" in error
    assert restored(store).history == before and not provider[0]
    assert asyncio.run(store.pending_inputs(session_id="demo")) == ()


@spec(
    given="a Session whose model provider returns a length-truncated response",
    when="sending input and subsequently resuming",
    then=(
        "the Model Call fails without exposing partial text and resuming does not re-invoke the "
        "model"
    ),
)
def test_incomplete_model_report_fails_without_exposing_partial_output(invoke, store, provider):
    requests, responses = provider
    invoke("session", "create", "--session-id", "demo", "--model", MODEL)
    responses.append({"content": "partial", "stop_reason": "length"})
    code, report, _ = invoke("session", "send", "demo", "work")
    assert code == 0 and report["created"]
    report = invoke("session", "status", "demo")[1]
    assert report["calls"] == []
    last = restored(store).history[-1]
    assert isinstance(last, ModelResultEvent)
    assert last.content is None
    assert last.outcome == "failed"
    assert invoke("session", "resume", "demo")[0] == 0
    assert len(requests) == 1


@spec(
    given="a Session whose after-call interceptor fails after the model response is staged",
    when="fixing the interceptor and resuming the Session",
    then="the staged model response commits as the Final result without calling the model again",
)
def test_after_policy_recovery_reuses_known_staged_result(
    invoke, store, provider, install_extension
):

    class BrokenAfter:
        broken = True
        id = "after"
        version = "1"
        phases = ("after",)

        @property
        def binding(self) -> dict[str, Json]:
            return {}

        async def intercept(self, session, call_id, point, *, report=None):
            if self.broken:
                raise ValueError("After policy failed")
            return Continue()

    flags = install_extension(Extension(id="after", version="1", model_call=(BrokenAfter(),)))
    invoke(*flags, "session", "create", "--session-id", "demo", "--model", MODEL)
    provider[1].append({"content": "authoritative"})
    code, _, error = invoke(*flags, "session", "send", "demo", "work")
    assert code == 0
    active_call = restored(store).active_call
    assert active_call is not None and active_call.result is None
    BrokenAfter.broken = False
    code, report, error = invoke(*flags, "session", "resume", "demo")
    assert code == 0 and not error
    result = next(
        event for event in reversed(restored(store).history) if isinstance(event, ModelResultEvent)
    )
    assert report["created"] and result.content == "authoritative"
    assert len(provider[0]) == 1


@dataclass(frozen=True)
class AddArguments:
    value: int


def arithmetic(handler):
    async def prepare(arguments):
        return ToolResultSpec(result_schema={"type": "integer"})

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
        "tool_calls": (ModelToolCall(tool_call_id="one", name="add", arguments={"value": 4}),),
    }


@spec(
    given="a Session configured with a one-operation-per-run limit",
    when="sending input and explicitly resuming across multiple runs",
    then=(
        "each run advances one operation at a time and finishes without replaying completed effects"
    ),
)
def test_operation_bound_preserves_work_and_requires_fresh_input(
    invoke, store, provider, install_extension
):
    effects = []

    async def add(arguments, context):
        effects.append(arguments.value)
        return arguments.value + 1

    extension = arithmetic(add)
    flags = install_extension(extension)

    async def create():
        runtime = create_runtime(
            store=store,
            tool_executions=store,
            extensions=(
                extension,
                github_copilot(),
            ),
            default_session_config=SessionChoices(
                model=ModelSettings(name=MODEL),
                max_operations_per_run=1,
            ),
        )
        await runtime.initialize()
        await runtime.create_session(session_id="demo")

    asyncio.run(create())
    provider[1].extend([tool_response(), {"content": "5"}])
    code, report, _ = invoke(*flags, "session", "send", "demo", "add")
    assert code == 0 and report["created"]
    assert isinstance(restored(store).history[-1], TurnLimitReachedEvent)
    assert effects == []
    assert invoke(*flags, "session", "resume", "demo")[0] == 0
    assert effects == [4]
    assert invoke(*flags, "session", "resume", "demo")[0] == 0
    before = restored(store).history
    assert invoke(*flags, "session", "resume", "demo")[0] == 0
    assert restored(store).history[:-1] == before and len(provider[0]) == 2 and effects == [4]


@spec(
    given="a tool invocation whose reply is lost after applying its side effect",
    when="resuming the Session via the CLI",
    then="the same Tool Call ID retries and completes the turn without repeating the side effect",
)
def test_lost_tool_reply_retries_the_same_execution_without_repeating_the_effect(
    invoke, store, provider, install_extension
):
    effects = []
    call_ids = []

    async def uncertain(arguments, context):
        if not effects:
            effects.append(arguments.value)
            raise ConnectionError("Effect result was lost")
        return 5

    class _RecordExecution:
        id = "record-execution"
        version = "1"
        phases = ("around",)
        binding: ClassVar[dict[str, object]] = {}

        async def around(self, context, call_next):
            call_ids.append(context.request.call_id)
            return await call_next()

    flags = install_extension(
        replace(
            arithmetic(uncertain),
            tool_call=(_RecordExecution(),),
        )
    )
    invoke(*flags, "session", "create", "--session-id", "demo", "--model", MODEL)
    provider[1].extend([tool_response(), {"content": "5"}])
    code, _, _ = invoke(*flags, "session", "send", "demo", "add")
    assert code == 0
    code, report, _ = invoke(*flags, "session", "resume", "demo")
    last = restored(store).history[-1]
    assert code == 0 and report["created"] and isinstance(last, ModelResultEvent)
    assert last.content == "5"
    assert effects == [4] and len(provider[0]) == 2
    assert len(call_ids) == 2 and len(set(call_ids)) == 1


@spec(
    given="malformed or non-standard JSON passed to the CLI receipt command",
    when="parsing CLI arguments",
    then="the CLI exits with status 2 before initializing the store",
)
@pytest.mark.parametrize("value", ["not-json", "NaN", "Infinity", "1e999", '{"a":1,"a":2}'])
def test_invalid_json_fails_before_creating_a_store(invoke, store, value):
    with pytest.raises(SystemExit) as error:
        invoke("session", "receipt", "demo", "call", value)
    assert error.value.code == 2 and not store.path.exists()


@spec(
    given="an empty or whitespace-only model name",
    when="creating a Session via the CLI",
    then="the CLI exits with status 2 before initializing the store",
)
@pytest.mark.parametrize("value", ["", " "])
def test_create_requires_a_nonblank_provider_independent_model(invoke, store, value):
    with pytest.raises(SystemExit) as error:
        invoke("session", "create", "--session-id", "demo", "--model", value)
    assert error.value.code == 2 and not store.path.exists()


@spec(
    given="a malformed, missing, or invalid extension specification",
    when="creating a Session via the CLI",
    then="the CLI exits with an error before initializing the store",
)
@pytest.mark.parametrize(
    "specification", ["bad-format", "cli_capabilities:absent", "cli_capabilities:build"]
)
def test_invalid_extension_fails_before_store_creation(
    invoke, store, install_extension, specification
):
    install_extension(object())
    code, _, error = invoke(
        "--extension",
        specification,
        "session",
        "create",
        "--session-id",
        "demo",
        "--model",
        MODEL,
    )
    assert code == 1 and error and not store.path.exists()


@spec(
    given="a Session whose model call fails with a provider error",
    when="resuming and later sending new user input",
    then="resuming does not replay the failed call while new input invokes the model and recovers",
)
def test_provider_failure_is_durable_and_new_input_can_continue(invoke, store, provider):
    invoke("session", "create", "--session-id", "demo", "--model", MODEL)
    provider[1].append(ValueError("Protocol error"))
    code, _, _ = invoke("session", "send", "demo", "fail", "--event-id", "failed-message")
    assert code == 0
    before = restored(store).history
    assert invoke("session", "resume", "demo")[0] == 0
    assert restored(store).history[:-1] == before and len(provider[0]) == 1
    provider[1].append({"content": "recovered"})
    assert invoke("session", "send", "demo", "try again", "--event-id", "new-message")[0] == 0
    assert len(provider[0]) == 2


@spec(
    given="an unauthenticated CLI environment",
    when="running session create, status, history, and idle resume",
    then="all commands succeed without triggering provider authentication or model calls",
)
def test_create_inspect_and_idle_resume_do_not_authenticate_or_invoke_models(
    invoke, monkeypatch, provider
):

    def unexpected_login(self):
        raise AssertionError("Idle operations must not authenticate with GitHub Copilot")

    monkeypatch.setattr(Authenticator, "get_access_token", unexpected_login)
    assert invoke("session", "create", "--session-id", "demo", "--model", MODEL)[0] == 0
    assert invoke("session", "status", "demo")[0] == 0
    assert invoke("session", "history", "demo")[0] == 0
    assert invoke("session", "resume", "demo")[0] == 0
    assert provider[0] == []


@spec(
    given="a synchronous login command",
    when="credentials are saved or fail to save",
    then="login reports cached status or an error without leaking tokens or creating a store",
)
@pytest.mark.parametrize("saved", [True, False])
def test_login_is_synchronous_and_requires_saved_credentials(
    invoke, store, monkeypatch, caplog, saved
):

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
        assert caplog.records == []
    else:
        assert code == 1 and report is None
        assert caplog.record_tuples == [
            (
                "duraagent.harness.extensions.github_copilot.auth",
                logging.ERROR,
                "error: GitHub Copilot credentials were not saved; "
                "check the LiteLLM token directory",
            )
        ]
    assert "offline-test-credential" not in str(report) + error
    assert error == "Device authorization instructions\n"
    assert not store.path.exists()


@spec(
    given="a completed Session persisted in SQLite",
    when="resuming the Session from a fresh subprocess",
    then="the persisted history is restored intact with the new resume event appended",
)
def test_module_entrypoint_restores_completed_history_in_a_new_process(invoke, store, provider):
    invoke("session", "create", "--session-id", "demo", "--model", MODEL)
    provider[1].append({"content": "persisted"})
    invoke("session", "send", "demo", "message")
    before = restored(store).history
    environment = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
    }
    command = [
        sys.executable,
        "-m",
        "tests._support.service_harness",
        "--store",
        str(store.path.parent),
        "session",
        "resume",
        "demo",
    ]
    result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["created"]
    assert isinstance(before[-1], ModelResultEvent) and before[-1].content == "persisted"
    assert restored(store).history[:-1] == before
