import pytest


@pytest.fixture
def snapshot():
    return {
        "session_id": "session",
        "version": 1,
        "config": {
            "system_prompt": "",
            "model": {
                "name": "github-copilot/openai/model",
                "reasoning_effort": None,
                "context_window_tokens": None,
            },
            "max_operations_per_run": 16,
            "tools": None,
            "extension_config": {},
        },
        "metadata": {},
        "pending_inputs": [],
        "calls": [],
    }
