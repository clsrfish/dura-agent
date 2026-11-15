"""Explicit host-side GitHub Copilot sign-in; credentials stay with the SDK."""

import argparse
import json
import logging
import sys
from contextlib import redirect_stdout
from pathlib import Path

logger = logging.getLogger(__name__)


def login() -> None:
    from litellm.llms.github_copilot.authenticator import Authenticator

    authenticator = Authenticator()
    with redirect_stdout(sys.stderr):
        authenticator.get_access_token()
    token_file = Path(authenticator.access_token_file)
    if not token_file.is_file() or token_file.stat().st_size == 0:
        raise OSError(
            "GitHub Copilot credentials were not saved; check the LiteLLM token directory"
        )
    print(json.dumps({"authentication": "cached", "model_access_verified": False}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("login",))
    parser.parse_args(argv)
    try:
        login()
        return 0
    except (ValueError, LookupError, OSError) as error:
        logger.error("error: %s", str(error) or type(error).__name__)
        return 1
