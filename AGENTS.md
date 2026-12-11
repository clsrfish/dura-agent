# Agent Guardrails

Project facts, architecture navigation, and usage live in [README.md](README.md).
This file holds only AI-specific operating guardrails.

- **Use the locked environment**: run Python commands via `uv run --no-sync ...` (`pytest`, `ruff`, `pyright`).
- **Web frontend uses pnpm**: run checks via `pnpm --dir packages/duraagent-clients-web run typecheck|test|build`.
- **Write behavior-first tests across all levels**: once a requirement is clear, write Given-When-Then tests for observable behavior first (UT, integration, system, acceptance), then implement until green. Do not chase line coverage or couple assertions to internal implementation details; if tests keep failing, revisit the requirement rather than weakening the tests.
- **Never weaken the exam to pass**: do not relax assertions, skip/xfail contract tests, or loosen `test_specification.py` / `test_dependencies.py` / `.githooks/` to turn checks green. When behavior intentionally changes, update `docs/ubiquitous-language.md` and its diagrams alongside the code.
- **Keep docs single-sourced**: document project structure and usage in owning `README.md` files (with `--help` for CLI scripts), not here.
- **Git hygiene**: do not commit, switch branches, or push unless explicitly requested.
