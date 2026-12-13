"""Tests for pluggable Service storage backend discovery and configuration."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest

from duraagent.services.bootstrap import create_service_runtime
from duraagent.services.config import ConfigError, parse_toml_config
from duraagent.services.infrastructure.storage import (
    DEFAULT_STORAGE_BACKEND,
    SqliteStore,
    StorageBundle,
    open_storage,
    resolve_storage_backend,
)
from duraagent.services.protocol import Json
from tests._support.spec import spec

_captured_options: list[tuple[Path, dict[str, Json]]] = []


def sample_custom_backend(data_dir: Path, options: Mapping[str, Json]) -> StorageBundle:
    _captured_options.append((data_dir, dict(options)))
    store = SqliteStore(location=data_dir / "custom", now=lambda: datetime.now(UTC))
    return StorageBundle(
        store=store,
        tool_executions=store,
        release_stale_leases=store.release_stale_leases,
    )


@spec(
    given="the default backend",
    when="opened",
    then="a SqliteStore bundle is returned",
)
def test_open_storage_defaults_to_sqlite(tmp_path):
    bundle = open_storage(DEFAULT_STORAGE_BACKEND, data_dir=tmp_path / "data")
    assert isinstance(bundle.store, SqliteStore)
    assert bundle.tool_executions is bundle.store
    assert bundle.release_stale_leases is not None


@spec(
    given="module specs and registries",
    when="resolved",
    then="valid ones load and bad ones fail",
)
def test_resolve_storage_backend_supports_custom_registry_and_module_spec(tmp_path):
    _captured_options.clear()
    spec = f"{__name__}:sample_custom_backend"
    bundle = open_storage(spec, data_dir=tmp_path / "data", options={"pool_size": 4})
    assert isinstance(bundle.store, SqliteStore)
    assert _captured_options == [(tmp_path / "data", {"pool_size": 4})]

    with pytest.raises(ValueError, match="Unknown storage backend"):
        resolve_storage_backend("nonexistent-backend")

    with pytest.raises(TypeError, match="StorageBundle"):
        open_storage(
            "bad",
            data_dir=tmp_path / "data",
            backends={"bad": lambda _d, _o: "not-a-bundle"},  # type: ignore[arg-type,return-value]
        )


@spec(
    given="storage backend and options in TOML",
    when="parsed",
    then="valid loads and empty fails",
)
def test_toml_config_parses_storage_backend_and_options(tmp_path):
    cfg = parse_toml_config(
        """
[storage]
data_dir = "./state"
backend = "custom-pg"

[storage.options]
dsn = "postgres://localhost/dura"
pool_size = 8
""",
        base_dir=tmp_path,
    )
    profile = cfg.select_profile()
    assert profile.data_dir == (tmp_path / "state").resolve()
    assert profile.storage_backend == "custom-pg"
    assert profile.storage_options == {"dsn": "postgres://localhost/dura", "pool_size": 8}

    with pytest.raises(ConfigError):
        parse_toml_config(
            """
[storage]
backend = ""
""",
            base_dir=tmp_path,
        )


@spec(
    given="a custom storage backend spec",
    when="runtime is created",
    then="it opens that backend",
)
async def test_create_service_runtime_uses_configured_storage_backend(tmp_path):
    _captured_options.clear()
    spec = f"{__name__}:sample_custom_backend"
    runtime = await create_service_runtime(
        tmp_path / "svc",
        storage_backend=spec,
        storage_options={"mode": "test"},
    )
    await runtime.close()
    assert _captured_options == [(tmp_path / "svc", {"mode": "test"})]
    assert (tmp_path / "svc" / "custom").exists()
