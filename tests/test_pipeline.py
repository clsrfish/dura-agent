import asyncio

import pytest

from dura_agent.core.pipeline import (
    LifecycleObserver,
    PipelineHandler,
    compose_pipeline,
    observer_wrapper,
)


async def test_explicit_wrapper_chain_preserves_onion_order() -> None:
    trace: list[str] = []

    async def started(context: str) -> None:
        trace.append(f"started:{context}")

    async def completed(context: str, result: str) -> None:
        trace.append(f"completed:{context}:{result}")

    async def second_started(context: str) -> None:
        trace.append(f"second_started:{context}")

    async def second_completed(context: str, result: str) -> None:
        trace.append(f"second_completed:{context}:{result}")

    async def outer(context: str, call_next: PipelineHandler[str, str]) -> str:
        trace.append("outer_before")
        result = await call_next(context)
        trace.append("outer_after")
        return result

    async def inner(context: str, call_next: PipelineHandler[str, str]) -> str:
        trace.append("inner_before")
        result = await call_next(context)
        trace.append("inner_after")
        return result

    async def terminal(context: str) -> str:
        trace.append("terminal")
        return context.upper()

    operation = compose_pipeline(
        terminal,
        (
            observer_wrapper(
                LifecycleObserver(
                    started=started,
                    completed=completed,
                )
            ),
            observer_wrapper(
                LifecycleObserver(
                    started=second_started,
                    completed=second_completed,
                )
            ),
            outer,
            inner,
        ),
    )

    result = await operation("input")

    assert result == "INPUT"
    assert trace == [
        "started:input",
        "second_started:input",
        "outer_before",
        "inner_before",
        "terminal",
        "inner_after",
        "outer_after",
        "second_completed:input:INPUT",
        "completed:input:INPUT",
    ]


async def test_observer_wraps_a_short_circuited_pipeline() -> None:
    trace: list[str] = []

    async def started(context: str) -> None:
        trace.append(f"started:{context}")

    async def completed(context: str, result: str) -> None:
        trace.append(f"completed:{context}:{result}")

    async def short_circuit(
        context: str,
        call_next: PipelineHandler[str, str],
    ) -> str:
        del context, call_next
        return "cached"

    async def terminal(context: str) -> str:
        raise AssertionError(f"terminal called for {context}")

    operation = compose_pipeline(
        terminal,
        (
            observer_wrapper(
                LifecycleObserver(
                    started=started,
                    completed=completed,
                )
            ),
            short_circuit,
        ),
    )

    assert await operation("input") == "cached"
    assert trace == ["started:input", "completed:input:cached"]


async def test_cancellation_is_not_reported_as_completion_or_failure() -> None:
    trace: list[str] = []

    async def started(context: str) -> None:
        trace.append(f"started:{context}")

    async def completed(context: str, result: str) -> None:
        trace.append(f"completed:{context}:{result}")

    async def failed(context: str, error: Exception) -> None:
        trace.append(f"failed:{context}:{error}")

    async def terminal(context: str) -> str:
        del context
        raise asyncio.CancelledError

    operation = compose_pipeline(
        terminal,
        (
            observer_wrapper(
                LifecycleObserver(
                    started=started,
                    completed=completed,
                    failed=failed,
                )
            ),
        ),
    )

    with pytest.raises(asyncio.CancelledError):
        await operation("input")

    assert trace == ["started:input"]


async def test_cancellation_cleanup_observer_does_not_replace_cancellation() -> None:
    trace = []

    async def cancelled(context: str) -> None:
        trace.append(context)
        raise RuntimeError("observer unavailable")

    async def terminal(context: str) -> str:
        raise asyncio.CancelledError

    pipeline = compose_pipeline(
        terminal, (observer_wrapper(LifecycleObserver(cancelled=cancelled)),)
    )
    with pytest.raises(asyncio.CancelledError):
        await pipeline("input")
    assert trace == ["input"]
