# Test suites

Tests are organized under `tests/<kind>/<owner>/`, sharing the root
`pyproject.toml` pytest configuration and directory-scoped `conftest.py`
fixtures.

| Kind | Scope |
| --- | --- |
| `unittests` | Isolated domain rules, modules, and defensive regressions |
| `integration` | Cooperation between real components, adapters, storage, or transport |
| `system` | End-to-end application, browser, process, and installed-wheel flows |
| `acceptance` | Consumer acceptance goals against documented delivery criteria |

## Philosophy

Every test level is behavior-driven (Given condition → When action → Then
observable outcome), not line-by-line coverage:

- **Test first from clear requirements**: write executable behavior tests across
  the relevant levels before implementing, then build until they pass.
- **Decouple from implementation details**: assert public contracts and
  observable outcomes so internal refactors do not break tests.
- **Treat persistent failure as a requirement signal**: if tests keep failing,
  revisit the implementation or requirement definition—never weaken assertions.

## Layout conventions

- **1:1 unit-test file mapping**: under `tests/unittests/<distribution>/`, mirror
  the package directory below `src/duraagent/...` and prefix the source filename
  with `test_` (for example `domain/aggregate_roots.py` →
  `duraagent-harness/domain/test_aggregate_roots.py`, `skills/_document.py` →
  `duraagent-harness-extensions-builtin/skills/test__document.py`). Keep all
  cases for one source file together.
- **Shared helpers**: put shared test utilities in `tests/_support/` and import
  them explicitly rather than importing across test modules. Pure Harness
  fixtures live in `tests/_support/harness.py` (used unchanged in isolated wheel
  verification); concrete Runtime/Service fixtures are opt-in via directory
  `conftest.py`.
- **Self-enforced governance**: package dependency directions, specification/UML
  traceability, public-contract imports, no-skip/no-xfail rules, and
  TypeScript/protocol parity are enforced directly by
  `tests/unittests/duraagent-workspace/`.

## Run

```bash
uv run --no-sync pytest                                # full suite
uv run --no-sync pytest tests/unittests                # one level
uv run --no-sync pytest tests/integration/duraagent-services  # one owner
uv run --no-sync pytest -m contract                    # behavioral contracts only
```

Tests use deterministic providers and loopback collectors, not live models or
login. Browser test prerequisites live in the
[Web README](../packages/duraagent-clients-web/README.md#browser-system-tests).
