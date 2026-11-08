"""Host-side adaptation of an existing Runtime to the client protocol."""

import json

from dura_agent.application._contracts import Admission
from dura_agent.application._runtime import Runtime
from dura_agent.codec import encode_fact
from dura_agent.domain import ModelResult, ModelSettings, Session, SessionChoices
from dura_agent.domain._records import Fact

from .protocol import HistoryItem, Json, Outcome, SessionState, SessionView


def _fact(fact: Fact) -> dict[str, Json]:
    value = json.loads(encode_fact(fact))
    if not isinstance(value, dict):
        raise TypeError("A Fact encoding must be a JSON object")
    return value


class RuntimeEndpoint:
    """Expose a host-owned Runtime without exposing its objects to clients."""

    def __init__(self, runtime: Runtime):
        self._runtime = runtime

    async def create(
        self,
        *,
        session_id: str,
        model: str,
        system_prompt: str = "",
        reasoning_effort: str | None = None,
    ) -> SessionView:
        if await self._runtime.store.read_history(session_id=session_id):
            raise ValueError(f"Session already exists: {session_id}; use send or resume")
        session = await self._runtime.create_session(
            session_id=session_id,
            config=SessionChoices(
                model=ModelSettings(name=model, reasoning_effort=reasoning_effort),
                system_prompt=system_prompt,
            ),
        )
        return await self._snapshot(session)

    async def send(
        self,
        *,
        session_id: str,
        content: str,
        input_id: str | None = None,
    ) -> SessionView:
        await self._runtime.restore(session_id=session_id)
        admission = await self._runtime.submit_message(
            session_id=session_id,
            content=content,
            fact_id=input_id,
        )
        return await self._advance(session_id, admission)

    async def resume(self, *, session_id: str) -> SessionView:
        return await self._advance(session_id)

    async def status(self, *, session_id: str) -> SessionView:
        return await self._snapshot(await self._runtime.inspect(session_id=session_id))

    async def history(self, *, session_id: str) -> list[HistoryItem]:
        entries = await self._runtime.store.read_history(session_id=session_id)
        if not entries:
            raise LookupError(f"Unknown Session: {session_id}")
        return [
            {
                "index": entry.index,
                "recorded_at": entry.recorded_at.isoformat(),
                "fact": _fact(entry.fact),
            }
            for entry in entries
        ]

    async def answer(
        self,
        *,
        session_id: str,
        question_id: str,
        value: Json,
    ) -> SessionView:
        admission = await self._runtime.answer_question(
            session_id=session_id,
            question_id=question_id,
            value=value,
        )
        return await self._advance(session_id, admission)

    async def confirm(
        self,
        *,
        session_id: str,
        call_id: str,
        outcome: Outcome,
        result: Json,
    ) -> SessionView:
        await self._runtime.restore(session_id=session_id)
        await self._runtime.confirm_outcome(
            session_id=session_id,
            call_id=call_id,
            outcome=outcome,
            result=result,
        )
        return await self._advance(session_id)

    async def _advance(self, session_id: str, admission: Admission | None = None) -> SessionView:
        await self._runtime.run(session_id=session_id)
        report = await self._snapshot(await self._runtime.restore(session_id=session_id))
        if admission is not None:
            if not isinstance(admission.item, Fact):
                raise TypeError("Client input admission must contain a Fact")
            report["admission"] = {"created": admission.created, "fact_id": admission.item.fact_id}
        return report

    async def _snapshot(self, session: Session) -> SessionView:
        pending = await self._runtime.store.pending_inputs(session_id=session.session_id)
        calls = session.calls
        request = session.next_request()
        current = calls.get(request.call_id) if request is not None else None
        latest = next(
            (
                fact
                for fact in reversed(session.history)
                if isinstance(fact, ModelResult) and calls[fact.call_id].parent is None
            ),
            None,
        )
        state: SessionState
        if current is not None and current.blocked:
            state = "unresolved"
        elif current is not None and current.dependency_wait is not None:
            state = "waiting"
        elif request is not None or pending:
            state = "pending"
        elif latest is not None and latest.outcome == "failed":
            state = "failed"
        else:
            state = "idle"
        required = {question.fact_id for question in session.required_questions}
        config = session.config
        return {
            "session_id": session.session_id,
            "choices": {
                "system_prompt": config.system_prompt,
                "model": {
                    "name": config.model.name,
                    "reasoning_effort": config.model.reasoning_effort,
                    "context_window_tokens": config.model.context_window_tokens,
                },
                "max_operations_per_run": config.max_operations_per_run,
                "tools": list(config.tools) if config.tools is not None else None,
            },
            "state": state,
            "pending_inputs": [
                {"fact_id": fact.fact_id, "type": type(fact).__name__} for fact in pending
            ],
            "active_calls": [
                {
                    "call_id": call.request.call_id,
                    "kind": call.request.kind,
                    "dependencies": list(call.dependencies),
                    "assignment": _fact(call.assignment) if call.assignment is not None else None,
                    "unresolved": _fact(call.unresolved) if call.unresolved is not None else None,
                }
                for call in calls.values()
                if not call.finished
            ],
            "questions": [
                {
                    "question_id": question.fact_id,
                    "call_id": question.call_id,
                    "value": question.value,
                    "answer_kind": question.answer_kind,
                    "answer_version": question.answer_version,
                    "required": question.fact_id in required,
                }
                for question in session.open_questions
            ],
            "latest_model_result": (
                {
                    "call_id": latest.call_id,
                    "outcome": latest.outcome,
                    "content": latest.content,
                    "error": latest.error,
                }
                if latest is not None
                else None
            ),
        }
