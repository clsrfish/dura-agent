# Test suites

Tests are organized under `tests/<kind>/<owner>/`, sharing the root
`pyproject.toml` pytest configuration and directory-scoped `conftest.py`
fixtures.

| Kind | Scope |
| --- | --- |
| `unittests` | Isolated domain rules, modules, and defensive regressions |
| `integration` | Cooperation between real components, adapters, storage, or transport |
| `system` | End-to-end application, browser, process, and installed-wheel flows |

Orthogonal pytest markers cut across these three directory levels:

- `@pytest.mark.contract` — behavioral contract tests across any level.
- `@pytest.mark.acceptance` — release-gate consumer acceptance goals against
  documented delivery criteria.

## Philosophy

Every test level is Spec-as-Code and behavior-driven (Given condition → When
action → Then observable outcome), not line-by-line coverage:

- **Spec first, blind to implementation**: executable tests are the behavioral
  source of truth. Derive Given-When-Then behavior tests from
  `docs/ubiquitous-language.md` (domain vocabulary and boundaries) and declared
  public contracts before reading implementation code. Confirm Red, then
  implement until Green.
- **Public contracts only**: assert public APIs and observable outcomes—never
  import private `_*` modules or symbols—so internal refactors do not break
  tests.
- **Treat persistent failure as a requirement signal**: if tests keep failing,
  revisit the implementation or requirement decomposition—never weaken
  assertions.

## Layout conventions

- **Behavior-oriented test modules**: under `tests/<kind>/<owner>/`, organize
  test files by public contract or domain capability rather than mirroring
  private `_*.py` implementation files.
- **Shared helpers**: put shared test utilities in `tests/_support/` and import
  them explicitly rather than importing across test modules. Pure Harness
  fixtures live in `tests/_support/harness.py` (used unchanged in isolated wheel
  verification); concrete Runtime/Service fixtures are opt-in via directory
  `conftest.py`.
- **Self-enforced governance**: package dependency directions, public-contract
  import boundaries, Feature docstrings, typed `@spec(...)` declarations across
  all test levels, no-skip/no-xfail rules, and TypeScript/protocol parity are
  enforced directly by `tests/unittests/duraagent-workspace/`.

## Living specification export

Every test module (or `Test*` class) defines a **Feature** docstring (single-line
title, optionally followed by a blank line and context paragraph), and every
`test_*` function declares its **Scenario** with the typed `@spec(...)`
decorator from `tests._support.spec` (backed by `pytest.mark.spec`):

```python
from tests._support.spec import spec


@spec(
    given="a foreground Session",
    when="mode is updated to <mode>",
    then="return HTTP <status>",
)
@pytest.mark.parametrize(("mode", "status"), [("invalid", 400), ("background", 400)])
def test_rejects_invalid_mode_update(mode, status): ...
```

`given`, `when`, and `then` each accept a single string or a sequence of strings.
`<param>` placeholders bind directly to `@pytest.mark.parametrize` parameters
and export as Markdown `Examples` tables. The `tests._support.spec_export`
pytest plugin is loaded by default via `pyproject.toml`: it attaches `@spec`
metadata to `item.user_properties` (for `--junitxml`), appends a `Specification`
section to failure reports, and provides native `--check-specs` and
`--export-spec` CLI flags:

```bash
uv run --no-sync pytest --check-specs
uv run --no-sync pytest --export-spec=/tmp/dura-agent-spec.md tests/system
uv run --no-sync pytest -m acceptance --export-spec=/tmp/acceptance.md
uv run --no-sync pytest -m contract --export-spec=/tmp/contracts.md
```

## Run

```bash
uv run --no-sync pytest                                # full suite
uv run --no-sync pytest tests/unittests                # one level
uv run --no-sync pytest tests/integration/duraagent-services  # one owner
uv run --no-sync pytest -m acceptance                  # release-gate acceptance goals
uv run --no-sync pytest -m contract                    # behavioral contracts only
```

Tests use deterministic providers and loopback collectors, not live models or
login. Browser test prerequisites live in the
[Web README](../packages/duraagent-clients-web/README.md#browser-system-tests).
