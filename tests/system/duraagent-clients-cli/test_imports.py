"""CLI packaging and import isolation."""

import os
import subprocess
import sys

from tests._support.spec import spec


@spec(
    given="Harness, Service implementation, and LiteLLM modules are unavailable",
    when="importing the CLI parser and console entrypoints",
    then="both modules load and parse commands without core implementations",
)
def test_client_imports_without_core_implementations():
    script = """
import sys
for module in (
    'duraagent.harness',
    'duraagent.harness.runtime', 'duraagent.harness.domain', 'duraagent.services.infrastructure',
    'duraagent.harness.extensions', 'duraagent.harness.codec', 'duraagent.harness.testing',
    'duraagent.services.application.runtime', 'duraagent.harness.bootstrap', 'litellm',
    'duraagent.services.bootstrap', 'duraagent.services.interfaces',
):
    sys.modules[module] = None
from duraagent.clients import cli
from duraagent.clients.cli import console
parsed = cli.parser().parse_args(['session', 'status', 'session'])
assert (parsed.resource, parsed.action) == ('session', 'status')
assert callable(console.run)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
