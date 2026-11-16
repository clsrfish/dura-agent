import json
import runpy
from argparse import Namespace

from tests._support.copilot import authenticated as authenticated
from tests._support.copilot import completion as completion
from tests._support.copilot import litellm as litellm
from tests._support.copilot import output, wire_calls
from tests._support.paths import ROOT


async def test_example_uses_real_runtime_and_resumes_without_new_model_work(
    litellm, completion, tmp_path, capsys
):
    calls, responses = completion
    responses.extend(
        (
            output(
                litellm, reason="tool_calls", calls=wire_calls(arguments='{"left":2,"right":3}')
            ),
            output(litellm, content="5"),
        )
    )
    example = runpy.run_path(str(ROOT / "examples" / "github_copilot.py"))
    args = Namespace(
        model="work/openai/gpt-4.1",
        provider_id="work",
        store=tmp_path / "example",
        session="example",
        message="Add 2 and 3",
        input_id="input",
    )
    await example["run"](args)
    assert capsys.readouterr().out.strip() == "5"
    args.message = None
    await example["run"](args)
    assert capsys.readouterr().out.strip() == "5"
    assert len(calls) == 2
    assert json.loads(calls[1]["messages"][-1]["content"])["result"] == 5
