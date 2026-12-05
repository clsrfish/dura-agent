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
owns repository/build checks; `system` owns cross-package workflows.

Unit tests map one-to-one to the Python source files they exercise. Each
distribution's test root corresponds to its innermost owned package root under
`src/duraagent/...`; preserve all directories below that root. Prefix the exact
source filename with `test_`, retaining every underscore:

| Source relative to the owned package root | Unit path below `tests/unittests/` |
| --- | --- |
| Harness `domain/aggregate_roots.py` | `duraagent-harness/domain/test_aggregate_roots.py` |
| Harness `runtime/_model_input.py` | `duraagent-harness/runtime/test__model_input.py` |
| builtin `skills/_document.py` | `duraagent-harness-extensions-builtin/skills/test__document.py` |
| builtin `skills/__init__.py` | `duraagent-harness-extensions-builtin/skills/test___init__.py` |
| CLI `__init__.py` | `duraagent-clients-cli/test___init__.py` |

Keep all cases for a source file in that one test file, not in separate thematic
files or a directory named after the module. Split mixed-module suites by their
primary asserted behavior, including parameter cases when their behaviors have
different owners. Collaborators and fixtures may come from other modules.
Public re-exports do not change ownership: use the defining implementation's
path, while retaining public imports for contract scenarios. Do not replace
behavior assertions with internal-structure checks or create empty test files
for untested modules.

Workspace Python targets mirror repository paths:
`examples/shared_runtime.py` maps to
`duraagent-workspace/examples/test_shared_runtime.py`, and
`tools/test_projects.py` to `duraagent-workspace/tools/test_test_projects.py`.
The existing workspace `test_dependencies.py`, `test_specification.py` and
`test_workspace.py` are narrow exceptions for repository-wide import directions,
specification/UML resources and workspace/distribution manifests respectively;
they do not claim a single production Python target. This exception does not
apply to ordinary module unit tests. Only create projects containing actual tests.

## Run

From the repository root, using the existing locked development environment:

```bash
# Unified check (ruff, pyright, web typecheck/Vitest, and pytest; silent on success).
uv run --no-sync python tools/check.py          # fast (unittests + lint + web)
uv run --no-sync python tools/check.py all      # full suite + web build

# All projects, each in a separate pytest process.
uv run --no-sync python tools/test_projects.py

# One test level.
uv run --no-sync python tools/test_projects.py --kind unittests

# Discover each project's tests without running them.
uv run --no-sync python tools/test_projects.py -- --collect-only -q

# One project, or one file in that project, uses pytest directly.
uv run --no-sync pytest tests/integration/duraagent-services
uv run --no-sync pytest \
  tests/unittests/duraagent-harness-extensions-builtin/skills/test__document.py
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
screenshot artifacts are described in the
[Web README](../packages/duraagent-clients-web/README.md#browser-system-tests).
Tests use deterministic providers and loopback collectors, not live models or login.

## Behavioral contracts and fixtures

`pytest.mark.contract` identifies specification behavior evidence independently
of level. `requirement`, vocabulary and diagram markers preserve traceability.
Contract scenarios and their helper/fixture closure use declared public contracts
and cannot skip or xfail. Structural checks cannot substitute for behavior.
The `acceptance` marker belongs only to consumer acceptance scenarios; it no
longer means every normative contract. See [GOV-001](../docs/ubiquitous-language.md#gov-001--traceable-behavioral-contracts-and-supporting-checks).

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
