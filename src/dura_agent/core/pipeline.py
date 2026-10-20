"""Composable asynchronous call chains, independent of agent execution."""

from collections.abc import Awaitable, Callable, Sequence

type PipelineHandler[ContextT, ResultT] = Callable[[ContextT], Awaitable[ResultT]]

type PipelineWrapper[ContextT, ResultT] = Callable[
    [ContextT, PipelineHandler[ContextT, ResultT]], Awaitable[ResultT]
]


def compose_pipeline[ContextT, ResultT](
    terminal: PipelineHandler[ContextT, ResultT],
    wrappers: Sequence[PipelineWrapper[ContextT, ResultT]],
) -> PipelineHandler[ContextT, ResultT]:
    """Compose a chain with the first wrapper outermost."""
    handler = terminal
    for wrapper in reversed(wrappers):
        handler = _bind(wrapper, handler)
    return handler


def _bind[ContextT, ResultT](
    wrapper: PipelineWrapper[ContextT, ResultT],
    call_next: PipelineHandler[ContextT, ResultT],
) -> PipelineHandler[ContextT, ResultT]:
    async def wrapped(context: ContextT) -> ResultT:
        return await wrapper(context, call_next)

    return wrapped
