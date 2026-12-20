"""Embedded runtime example execution and resume."""

import runpy
from argparse import Namespace

from tests._support.copilot import authenticated as authenticated
from tests._support.copilot import completion as completion
from tests._support.copilot import litellm as litellm
from tests._support.copilot import output
from tests._support.paths import ROOT
from tests._support.spec import spec


@spec(
    given="an embedded Harness runtime that has completed a user turn",
    when="re-running the example without new input",
    then="it prints the persisted answer without invoking the model again",
)
async def test_example_uses_real_runtime_and_resumes_without_new_model_work(
    litellm, completion, tmp_path, capsys
):
    calls, responses = completion
    responses.append(output(litellm, content="5"))
    example = runpy.run_path(str(ROOT / "examples" / "embedded_agent.py"))
    args = Namespace(
        model="work/openai/gpt-4.1",
        provider_id="work",
        store=tmp_path / "example",
        session="example",
        message="What is 2 + 3?",
        input_id="input",
    )
    await example["run"](args)
    assert capsys.readouterr().out.strip() == "5"
    args.message = None
    await example["run"](args)
    assert capsys.readouterr().out.strip() == "5"
    assert len(calls) == 1
    assert calls[0]["messages"][-1]["content"] == "What is 2 + 3?"
