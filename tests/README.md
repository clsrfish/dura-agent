# Test projects

Each `tests/<kind>/<owner>/` is an independent pytest project with its own
`pytest.ini`, root directory and fixture scope. Projects share the locked uv
development environment, not collection state or globally registered fixtures.

| Kind | Scope |
| --- | --- |
| `unittests` | Isolated domain rules, modules and defensive regressions |
| `integration` | Cooperation between real components, adapters, storage or transport |
| `system` | Complete application, browser, process and installed-distribution flows |
| `acceptance` | Explicit consumer acceptance goals against documented delivery criteria |

A public API, requirement ID, private import or temporary file does not determine
the test level. Acceptance currently checks the installed product's durable
approval/recovery and browser/CLI agreement under WEB-009, including the composed
Skills/telemetry delivery conditions. Related component and browser checks keep
their integration or system home; scenarios are not copied between levels.

Owners use the full distribution names from `packages/`. `duraagent-workspace`
owns repository/build checks; `system` owns cross-package workflows. Unit paths
mirror the package's internal modules, omitting `src/duraagent/...`; for example,
builtin `skills/_document.py` maps to
`unittests/duraagent-harness-extensions-builtin/skills/test_document.py`.
Use `test_init.py` for `__init__.py` and omit a private module's leading underscore.
Large module suites may have a target-named directory containing focused files.
Only create projects containing actual tests.

## Run

From the repository root, using the existing locked development environment:

```bash
# All projects, each in a separate pytest process.
uv run --no-sync python tools/test_projects.py

# One test level.
uv run --no-sync python tools/test_projects.py --kind unittests

# Discover each project's tests without running them.
uv run --no-sync python tools/test_projects.py -- --collect-only -q

# One project, or one file in that project, uses pytest directly.
uv run --no-sync pytest tests/integration/duraagent-services
uv run --no-sync pytest \
  tests/unittests/duraagent-harness-extensions-builtin/skills/test_document.py
```

Running `pytest` from inside a project also works. Do not pass several projects
to one pytest invocation: pytest does not combine their configurations. Root
recursive pytest is rejected with the aggregate command instead.
The aggregate runs every selected project and exits nonzero if any fails,
including collection failures. Common pytest options follow `--`; an empty
selection in a project remains pytest exit 5, not a silently successful result.
For focused `-k`/`-m` selections, prefer the relevant project directly.

`--basetemp /absolute/path` on the aggregate creates a separate temporary directory
per kind/owner. Pytest clears these directories when used; choose a dedicated
disposable location. Browser requirements, the installed Chrome override and
screenshot artifacts are described in the [CLI guide](../docs/cli.md#local-host-and-tests).
Tests use deterministic providers and loopback collectors, not live models or login.

## Behavioral contracts and fixtures

`pytest.mark.contract` identifies specification behavior evidence independently
of level. `requirement`, vocabulary and diagram markers preserve traceability.
Contract scenarios and their helper/fixture closure use declared public contracts
and cannot skip or xfail. Structural checks cannot substitute for behavior.
The `acceptance` marker belongs only to consumer acceptance scenarios; it no
longer means every normative contract. See [GOV-001](../docs/specs/ubiquitous-language.md#gov-001--traceable-behavioral-contracts-and-supporting-checks).

Fixtures stay in the smallest project or module needing them. Real shared
helpers live in `tests/_support/` and are imported explicitly, never through
another test module. `importlib` mode and pytest's namespace-package resolution
allow repeated basenames and mirrored `examples`/`tools` directories without
patching `sys.path` or `sys.modules`.

Pure Harness fixtures come from `tests/_support/harness.py`; shared model-catalog
and extension-declaration helpers also import only Harness APIs. Concrete Runtime
and Service fixtures are opt-in through project conftests. The distribution project copies the Harness
project and that same pure support outside the
checkout, compares the selected contract nodeids and runs them against only the
Harness wheel plus pytest. Its isolated configuration exposes the copied test
support, never checkout sources or outer fixtures.
