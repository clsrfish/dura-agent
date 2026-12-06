"""Pluggable storage backend discovery and resolution for Service."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import cast

from duraagent.harness.domain._validation import Json, finite_json
from duraagent.harness.runtime import RuntimeStore, ToolExecutions

from .sqlite import SqliteStore

logger = logging.getLogger(__name__)

STORAGE_BACKEND_ENTRY_POINT_GROUP = "duraagent.storage_backends"
DEFAULT_STORAGE_BACKEND = "sqlite"


@dataclass(frozen=True, kw_only=True)
class StorageBundle:
    """Resolved Harness storage ports returned by a StorageBackendFactory."""

    store: RuntimeStore
    tool_executions: ToolExecutions
    release_stale_leases: Callable[[], int] | None = None


type StorageBackendFactory = Callable[[Path, Mapping[str, Json]], StorageBundle]


def _sqlite_backend(data_dir: Path, options: Mapping[str, Json]) -> StorageBundle:
    if options:
        unknown = ", ".join(sorted(options))
        raise ValueError(f"Unsupported sqlite storage options: {unknown}")
    store = SqliteStore(location=data_dir, now=lambda: datetime.now(UTC))
    return StorageBundle(
        store=store,
        tool_executions=store,
        release_stale_leases=store.release_stale_leases,
    )


_BUILTIN_BACKENDS: dict[str, StorageBackendFactory] = {
    DEFAULT_STORAGE_BACKEND: _sqlite_backend,
}


def discover_storage_backends() -> dict[str, StorageBackendFactory]:
    """Return built-in storage backends merged with installed entry points."""
    backends: dict[str, StorageBackendFactory] = dict(_BUILTIN_BACKENDS)
    for ep in metadata.entry_points(group=STORAGE_BACKEND_ENTRY_POINT_GROUP):
        try:
            loaded = ep.load()
        except Exception as error:
            logger.warning("Failed to load storage backend entry point '%s': %s", ep.name, error)
            continue
        if not callable(loaded):
            logger.warning("Ignoring non-callable storage backend entry point '%s'", ep.name)
            continue
        backends[ep.name] = cast(StorageBackendFactory, loaded)
    return backends


def resolve_storage_backend(
    name: str,
    *,
    backends: Mapping[str, StorageBackendFactory] | None = None,
) -> StorageBackendFactory:
    """Resolve a storage backend by registered name or explicit `module:factory` spec."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Storage backend name must be a non-empty string")
    target = name.strip()
    catalog = discover_storage_backends() if backends is None else backends
    if target in catalog:
        return catalog[target]
    if ":" in target:
        module_name, _, attr = target.partition(":")
        if not module_name or not attr:
            raise ValueError(f"Invalid storage backend specification: {target!r}")
        factory = getattr(importlib.import_module(module_name), attr, None)
        if not callable(factory):
            raise ValueError(f"Storage backend factory is not callable: {target!r}")
        return cast(StorageBackendFactory, factory)
    available = ", ".join(sorted(catalog))
    raise ValueError(f"Unknown storage backend {target!r}; available: {available}")


def open_storage(
    backend: str = DEFAULT_STORAGE_BACKEND,
    *,
    data_dir: Path,
    options: Mapping[str, Json] | None = None,
    backends: Mapping[str, StorageBackendFactory] | None = None,
) -> StorageBundle:
    """Resolve and instantiate a StorageBundle for the requested backend."""
    opts: dict[str, Json] = {} if options is None else dict(options)
    finite_json(opts)
    factory = resolve_storage_backend(backend, backends=backends)
    bundle = factory(data_dir, opts)
    if not isinstance(bundle, StorageBundle):
        raise TypeError(f"Storage backend {backend!r} must return a StorageBundle")
    return bundle
