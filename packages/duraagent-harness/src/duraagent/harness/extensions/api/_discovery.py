"""Entry-point extension discovery and Installed x Configured reconciliation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from importlib.metadata import entry_points
from typing import Literal, cast

from duraagent.harness.domain._validation import Json, finite_json

from ._contracts import ExtensionSpec
from ._registry import ExtensionConfigurationError, ExtensionRegistry

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "duraagent.extensions"

type ExtensionStatus = Literal["active", "disabled", "missing"]
type ExtensionReloadPolicy = Literal["immediate", "restart_required"]
type ExtensionRegistrar = Callable[[ExtensionRegistry], ExtensionSpec | Sequence[ExtensionSpec]]


def normalize_registered_specs(result: object) -> tuple[ExtensionSpec, ...]:
    """Normalize a registrar return value into a tuple of ExtensionSpec objects."""
    if isinstance(result, ExtensionSpec):
        return (result,)
    if isinstance(result, Sequence) and not isinstance(result, (str, bytes, bytearray)):
        specs = tuple(result)
        if all(isinstance(item, ExtensionSpec) for item in specs):
            return specs
    raise TypeError(
        "Extension registrar must return an ExtensionSpec or sequence of ExtensionSpec objects"
    )


@dataclass(frozen=True, kw_only=True)
class DiscoveredExtension:
    """An installed extension discovered via Python entry points."""

    name: str
    register: ExtensionRegistrar
    entry_point: str


@dataclass(frozen=True, kw_only=True)
class ExtensionConfigOverride:
    """User/runtime override for a single extension identified by id."""

    enabled: bool = True
    config: dict[str, Json] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("Extension enabled flag must be a boolean")
        if not isinstance(self.config, dict):
            raise ValueError("Extension override configuration must be a JSON object")
        finite_json(self.config)
        object.__setattr__(self, "config", deepcopy(self.config))


@dataclass(frozen=True, kw_only=True)
class ReconciledExtension:
    """Resolved state of an extension after reconciling installed packages and config."""

    id: str
    version: str | None = None
    status: ExtensionStatus = "active"
    enabled: bool = True
    warning: str | None = None
    config_schema: dict[str, Json] = field(default_factory=dict)
    defaults: dict[str, Json] = field(default_factory=dict)
    config: dict[str, Json] = field(default_factory=dict)
    reload_policy: ExtensionReloadPolicy = "restart_required"

    def __post_init__(self) -> None:
        object.__setattr__(self, "config_schema", deepcopy(self.config_schema))
        object.__setattr__(self, "defaults", deepcopy(self.defaults))
        object.__setattr__(self, "config", deepcopy(self.config))


def discover_installed_extensions(
    *,
    group: str = ENTRY_POINT_GROUP,
) -> tuple[DiscoveredExtension, ...]:
    """Discover installed extensions declared under the given entry_points group."""
    found: list[DiscoveredExtension] = []
    seen_targets: set[str] = set()
    for ep in sorted(entry_points(group=group), key=lambda item: (item.name, item.value)):
        if ep.value in seen_targets:
            continue
        try:
            loaded = ep.load()
        except Exception as error:
            logger.warning(
                "Failed to load extension entry point '%s' (%s): %s",
                ep.name,
                ep.value,
                error,
            )
            continue
        if not callable(loaded):
            logger.warning(
                "Extension entry point '%s' (%s) is not callable; skipping.",
                ep.name,
                ep.value,
            )
            continue
        seen_targets.add(ep.value)
        found.append(
            DiscoveredExtension(
                name=ep.name,
                register=cast(ExtensionRegistrar, loaded),
                entry_point=ep.value,
            )
        )
    return tuple(found)


def reconcile_extensions(
    installed: Sequence[DiscoveredExtension],
    overrides: Mapping[str, ExtensionConfigOverride] | None = None,
    *,
    registry: ExtensionRegistry | None = None,
) -> tuple[ExtensionRegistry, tuple[ExtensionSpec, ...], tuple[ReconciledExtension, ...]]:
    """Reconcile installed extensions with configured overrides.

    Rules:
    - Installed + no override (or enabled=True): active with merged config.
      If default config is incomplete (e.g. a provider requiring base_url/api_key)
      and no explicit override was provided, gracefully remain disabled with a
      warning rather than crashing startup.
    - Installed + enabled=False: disabled, not activated.
    - Missing + enabled=True (or residual config): skip loading, emit warning,
      surface as status="missing" so the user can install or disable it.
    - Missing + enabled=False: ignored completely (entry naturally pruned).
    """
    active_registry = ExtensionRegistry() if registry is None else registry
    override_map = {} if overrides is None else dict(overrides)

    registered_specs: dict[str, ExtensionSpec] = {}
    for item in installed:
        try:
            raw_result = item.register(active_registry)
        except Exception as error:
            logger.warning(
                "Failed to register extension '%s' (%s): %s",
                item.name,
                item.entry_point,
                error,
            )
            continue
        try:
            specs = normalize_registered_specs(raw_result)
        except TypeError:
            logger.warning(
                "Extension registrar '%s' returned %r instead of ExtensionSpec; skipping.",
                item.name,
                type(raw_result).__name__,
            )
            continue
        for spec in specs:
            if spec.id in registered_specs:
                continue
            registered_specs[spec.id] = spec

    active_specs: list[ExtensionSpec] = []
    records: list[ReconciledExtension] = []

    for ext_id, spec in registered_specs.items():
        schema = active_registry.schema(spec.id, spec.version)
        defaults = active_registry.defaults(spec.id, spec.version)
        override = override_map.get(ext_id)
        if (override is not None and not override.enabled) or (
            override is None and not spec.default_enabled
        ):
            records.append(
                ReconciledExtension(
                    id=ext_id,
                    version=spec.version,
                    status="disabled",
                    enabled=False,
                    config_schema=schema,
                    defaults=defaults,
                    config={**defaults, **spec.config, **(override.config if override else {})},
                )
            )
            continue

        merged_raw = {**spec.config, **(override.config if override is not None else {})}
        try:
            configured = active_registry.configure(replace(spec, config=merged_raw))
        except (ValueError, ExtensionConfigurationError) as error:
            if override is None:
                logger.info(
                    "Installed extension '%s' requires configuration before activation: %s",
                    ext_id,
                    error,
                )
                records.append(
                    ReconciledExtension(
                        id=ext_id,
                        version=spec.version,
                        status="disabled",
                        enabled=False,
                        warning=f"Requires configuration before enabling: {error}",
                        config_schema=schema,
                        defaults=defaults,
                        config=merged_raw,
                    )
                )
                continue
            raise

        active_specs.append(configured)
        records.append(
            ReconciledExtension(
                id=ext_id,
                version=spec.version,
                status="active",
                enabled=True,
                config_schema=schema,
                defaults=defaults,
                config=configured.config,
            )
        )

    for ext_id, override in override_map.items():
        if ext_id in registered_specs:
            continue
        if not override.enabled:
            # Missing and explicitly disabled: naturally pruned
            continue
        warning = f"Extension '{ext_id}' is configured but not installed"
        logger.warning("%s; skipping.", warning)
        records.append(
            ReconciledExtension(
                id=ext_id,
                version=None,
                status="missing",
                enabled=True,
                warning=warning,
                config_schema={},
                defaults={},
                config=override.config,
            )
        )

    return active_registry, tuple(active_specs), tuple(records)
