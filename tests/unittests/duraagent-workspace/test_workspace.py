"""Workspace configuration checks, separate from installed-product acceptance."""

import json
import subprocess
import tomllib
from typing import get_args

from duraagent.services.protocol import contracts
from tests._support.paths import ROOT
from tests._support.spec import spec


@spec(
    given="the root pyproject.toml workspace configuration",
    when="workspace members are inspected",
    then="resolve each member with its own distribution metadata",
)
def test_workspace_is_virtual_and_resolves_independent_distribution_members():
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    settings = manifest["tool"]["uv"]
    assert settings["package"] is False
    workspace = settings["workspace"]
    paths = {path for pattern in workspace["members"] for path in ROOT.glob(pattern)}
    excluded = {path for pattern in workspace.get("exclude", []) for path in ROOT.glob(pattern)}
    members = {}
    for path in paths - excluded:
        metadata = tomllib.loads((path / "pyproject.toml").read_text())
        name = metadata["project"]["name"]
        assert name == path.name and name not in members
        assert metadata["project"]["version"]
        assert metadata["build-system"]["build-backend"]
        assert settings["sources"][name]["workspace"] is True
        members[name] = path
    assert set(members) == {
        "duraagent-harness",
        "duraagent-services",
        "duraagent-services-protocol",
        "duraagent-clients-cli",
        "duraagent-harness-extensions-builtin",
        "duraagent-harness-extensions-github-copilot",
        "duraagent-harness-extensions-mcp",
        "duraagent-harness-extensions-providers",
        "duraagent-harness-extensions-workspace",
    }


_TS_AST_SCRIPT = """
import fs from "node:fs";
import ts from "typescript";

const filePath = process.argv[1];
const sf = ts.createSourceFile(
  filePath,
  fs.readFileSync(filePath, "utf8"),
  ts.ScriptTarget.Latest,
  true,
);
const isExported = (n) => (ts.getCombinedModifierFlags(n) & ts.ModifierFlags.Export) !== 0;

const interfaces = {};
const unions = {};
sf.forEachChild((node) => {
  if (!isExported(node)) return;
  if (ts.isInterfaceDeclaration(node)) {
    interfaces[node.name.text] = node.members
      .filter(
        (m) => ts.isPropertySignature(m) && (ts.isIdentifier(m.name) || ts.isStringLiteral(m.name)),
      )
      .map((m) => m.name.text);
  } else if (ts.isTypeAliasDeclaration(node)) {
    const members = ts.isUnionTypeNode(node.type) ? node.type.types : [node.type];
    const literals = members
      .filter((t) => ts.isLiteralTypeNode(t) && ts.isStringLiteral(t.literal))
      .map((t) => t.literal.text);
    if (literals.length > 0 && literals.length === members.length) {
      unions[node.name.text] = literals;
    }
  }
});
process.stdout.write(JSON.stringify({ interfaces, unions }));
"""


def _read_ts_declarations() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    web_dir = ROOT / "packages" / "duraagent-clients-web"
    types_path = web_dir / "src" / "api" / "types.ts"
    result = subprocess.run(
        ["node", "--input-type=module", "-e", _TS_AST_SCRIPT, str(types_path)],
        cwd=web_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    interfaces = {name: set(fields) for name, fields in payload["interfaces"].items()}
    unions = {name: set(values) for name, values in payload["unions"].items()}
    return interfaces, unions


@spec(
    given="Web TypeScript resource definitions and services-protocol contracts",
    when="compared",
    then="keep resource interfaces and literal unions aligned",
)
def test_web_client_types_match_services_protocol_contracts():
    ts_interfaces, ts_unions = _read_ts_declarations()

    shared_interfaces = [
        contracts.ModelResource,
        contracts.ModelConfiguration,
        contracts.SessionConfiguration,
        contracts.InputReference,
        contracts.CallResource,
        contracts.SessionSummary,
        contracts.SessionUsageMetrics,
        contracts.SessionResource,
        contracts.HistoryItem,
        contracts.EphemeralUpdateItem,
        contracts.RuntimeObservationItem,
        contracts.ExtensionActionResource,
        contracts.ExtensionCapabilities,
        contracts.ExtensionResource,
        contracts.UpdateExtensionResult,
        contracts.InvokeExtensionActionResult,
    ]
    for typed_dict in shared_interfaces:
        name = typed_dict.__name__
        assert name in ts_interfaces, f"Missing TypeScript interface {name} in types.ts"
        expected = set(typed_dict.__annotations__)
        actual = ts_interfaces[name]
        assert actual == expected, (
            f"Web types.ts interface {name} drifted from services-protocol: "
            f"missing={expected - actual}, extra={actual - expected}"
        )

    shared_unions = [
        contracts.EphemeralKind,
        contracts.SessionExecutionState,
        contracts.InboxDisposition,
        contracts.RuntimeObservationKind,
        contracts.ExtensionStatus,
        contracts.ExtensionReloadPolicy,
    ]
    for alias in shared_unions:
        name = alias.__name__
        assert name in ts_unions, f"Missing TypeScript union {name} in types.ts"
        expected = set(get_args(alias.__value__))
        actual = ts_unions[name]
        assert actual == expected, (
            f"Web types.ts union {name} drifted from services-protocol: "
            f"missing={expected - actual}, extra={actual - expected}"
        )
