# Agent Guardrails

Project facts, architecture navigation, and usage live in [README.md](README.md).
This file holds only AI-specific operating guardrails.

- **Use the locked environment**: run Python commands via `uv run --no-sync ...` (`pytest`, `ruff`, `pyright`).
- **Web frontend uses pnpm**: run checks via `pnpm --dir packages/duraagent-clients-web run typecheck|test|build`.
- **Practice Spec-as-Code (TDD/BDD), spec-first and blind to implementation**: executable tests across the 3-layer layout (`unittests`, `integration`, `system`)—with `@pytest.mark.acceptance` (release-gate consumer acceptance goals) and `@pytest.mark.contract` as orthogonal markers—are the behavioral source of truth. Before reading implementation code, derive Given-When-Then tests from `docs/ubiquitous-language.md` (domain vocabulary and architectural boundaries) and public contracts. Confirm the tests fail for the missing behavior (Red), then implement until they pass (Green). Test only public APIs and observable behavior—never private `_*` internals or line coverage. If tests persistently fail, revisit the requirement decomposition rather than weakening the tests.
- **Never weaken the exam to pass**: do not relax assertions, skip/xfail tests, or loosen `test_specification.py` / `test_dependencies.py` / `.githooks/` to turn checks green. When domain vocabulary or architectural boundaries intentionally change, update `docs/ubiquitous-language.md` alongside the code.
- **Keep docs single-sourced**: document project structure and usage in owning `README.md` files (with `--help` for CLI scripts), not here.
- **Git hygiene**: do not commit, switch branches, or push unless explicitly requested.
