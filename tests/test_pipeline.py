import asyncio

import pytest

from dura_agent.runtime.pipeline import PipelineHandler, compose_pipeline


async def test_empty_pipeline_calls_terminal() -> None:
    async def terminal(context: dict[str, int]) -> int:
        return context["value"]

    assert await compose_pipeline(terminal, ())({"value": 7}) == 7


async def test_pipeline_preserves_onion_order_and_context() -> None:
    trace: list[str] = []

    async def outer(context: str, call_next: PipelineHandler[str, str]) -> str:
        trace.append(f"outer_before:{context}")
        result = await call_next(context)
        trace.append(f"outer_after:{result}")
        return result

    async def inner(context: str, call_next: PipelineHandler[str, str]) -> str:
        trace.append(f"inner_before:{context}")
        result = await call_next(context)
        trace.append(f"inner_after:{result}")
        return result

    async def terminal(context: str) -> str:
        trace.append("terminal")
        return context.upper()

    assert await compose_pipeline(terminal, (outer, inner))("input") == "INPUT"
    assert trace == [
        "outer_before:input",
        "inner_before:input",
        "terminal",
        "inner_after:INPUT",
        "outer_after:INPUT",
    ]


async def test_short_circuit_still_unwinds_outer_wrapper() -> None:
    trace: list[str] = []

    async def outer(context: str, call_next: PipelineHandler[str, str]) -> str:
        result = await call_next(context)
        trace.append(result)
        return result

    async def cached(context: str, call_next: PipelineHandler[str, str]) -> str:
        return "cached"

    async def terminal(context: str) -> str:
        raise AssertionError(f"terminal called for {context}")

    assert await compose_pipeline(terminal, (outer, cached))("input") == "cached"
    assert trace == ["cached"]


@pytest.mark.parametrize("error", [LookupError("failed"), asyncio.CancelledError()])
async def test_error_and_cancellation_unwind_finally_blocks(error: BaseException) -> None:
    trace = []

    async def outer(context, call_next):
        try:
            return await call_next(context)
        finally:
            trace.append("outer")

    async def inner(context, call_next):
        try:
            return await call_next(context)
        finally:
            trace.append("inner")

    async def terminal(context):
        raise error

    with pytest.raises(type(error)) as caught:
        await compose_pipeline(terminal, (outer, inner))("input")
    assert caught.value is error
    assert trace == ["inner", "outer"]


async def test_wrapper_can_retry_and_transform_results() -> None:
    attempts = []

    async def retry(context, call_next):
        first = await call_next(context)
        return first + await call_next(context + 1)

    async def terminal(context):
        attempts.append(context)
        return context * 2

    assert await compose_pipeline(terminal, (retry,))(3) == 14
    assert attempts == [3, 4]


async def test_pipeline_accepts_awaitables_and_is_reusable_concurrently() -> None:
    def terminal(context: int) -> asyncio.Future[int]:
        result = asyncio.get_running_loop().create_future()
        result.set_result(context)
        return result

    async def wrapper(context: int, call_next: PipelineHandler[int, int]) -> int:
        await asyncio.sleep(0)
        return await call_next(context) + 1

    pipeline = compose_pipeline(terminal, (wrapper,))
    assert await asyncio.gather(*(pipeline(value) for value in range(8))) == list(range(1, 9))
