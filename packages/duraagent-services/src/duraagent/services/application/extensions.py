"""Extension catalog use cases: listing, validation, persistence, and missing-entry cleanup."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from duraagent.harness.domain._validation import Json, finite_json
from duraagent.harness.extensions.api import (
    Extension,
    ExtensionAction,
    ExtensionConfigOverride,
    ExtensionConfigurationError,
    ExtensionRegistry,
    ReconciledExtension,
)
from duraagent.harness.runtime import Runtime
from duraagent.services.protocol.contracts import (
    ExtensionActionResource,
    ExtensionCapabilities,
    ExtensionResource,
    InvokeExtensionActionResult,
    RequestError,
    UpdateExtensionResult,
)

logger = logging.getLogger(__name__)

EXTENSIONS_STATE_FILENAME = "extensions.json"


def load_persisted_overrides(path: Path | None) -> dict[str, ExtensionConfigOverride]:
    """Load persisted runtime extension overrides from `{data_dir}/extensions.json`."""
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning("Failed to read extension overrides from %s: %s", path, error)
        return {}
    if not isinstance(raw, dict):
        logger.warning("Ignoring malformed extension overrides at %s (expected object)", path)
        return {}
    overrides: dict[str, ExtensionConfigOverride] = {}
    for ext_id, entry in raw.items():
        if not isinstance(ext_id, str) or not ext_id.strip() or not isinstance(entry, dict):
            continue
        enabled = entry.get("enabled", True)
        cfg = entry.get("config", {})
        if not isinstance(enabled, bool) or not isinstance(cfg, dict):
            continue
        try:
            overrides[ext_id] = ExtensionConfigOverride(enabled=enabled, config=cfg)
        except ValueError as error:
            logger.warning("Ignoring invalid override for extension '%s': %s", ext_id, error)
    return overrides


def save_persisted_overrides(
    path: Path | None,
    overrides: Mapping[str, ExtensionConfigOverride],
) -> None:
    """Atomically write extension overrides to `{data_dir}/extensions.json`."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        ext_id: {"enabled": item.enabled, "config": item.config}
        for ext_id, item in sorted(overrides.items())
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _capabilities_from_extension(extension: Extension) -> ExtensionCapabilities:
    caps: ExtensionCapabilities = {}
    tools = [tool.definition.name for tool in extension.tools]
    if extension.tools_provider is not None:
        try:
            for tool in extension.tools_provider():
                if tool.definition.name not in tools:
                    tools.append(tool.definition.name)
        except Exception:
            pass
    if tools:
        caps["tools"] = tools
    providers = [p.provider_id for p in extension.providers]
    if providers:
        caps["providers"] = providers
    interceptors = [
        *(ic.id for ic in extension.model_call.interceptors),
        *(ic.id for ic in extension.tool_call.interceptors),
    ]
    if interceptors:
        caps["interceptors"] = interceptors
    actions: list[ExtensionActionResource] = [
        {
            "name": action.name,
            "description": action.description,
            "input_schema": deepcopy(action.input_schema),
        }
        for action in extension.actions
    ]
    if actions:
        caps["actions"] = actions
    return caps


class ExtensionCatalog:
    """Runtime-scoped catalog for inspecting and updating extension configuration."""

    def __init__(
        self,
        *,
        registry: ExtensionRegistry,
        records: Sequence[ReconciledExtension],
        overrides: Mapping[str, ExtensionConfigOverride] | None = None,
        active_extensions: Sequence[Extension] = (),
        overrides_path: Path | None = None,
    ) -> None:
        self._registry = registry
        self._records: dict[str, ReconciledExtension] = {rec.id: rec for rec in records}
        self._startup_state: dict[str, tuple[bool, dict[str, Json]]] = {
            rec.id: (rec.enabled, deepcopy(rec.config)) for rec in records
        }
        self._overrides: dict[str, ExtensionConfigOverride] = (
            {} if overrides is None else dict(overrides)
        )
        self._active_by_id: dict[str, Extension] = {ext.id: ext for ext in active_extensions}
        self._overrides_path = overrides_path

    @classmethod
    def from_runtime(
        cls,
        runtime: Runtime,
        *,
        overrides_path: Path | None = None,
    ) -> ExtensionCatalog:
        """Build a catalog reflecting extensions currently active in a Runtime."""
        composition = getattr(runtime, "composition", None)
        extensions: tuple[Extension, ...] = getattr(composition, "extensions", ()) or ()
        registry: ExtensionRegistry = (
            getattr(runtime, "_registry", None)
            or getattr(runtime, "extension_registry", None)
            or ExtensionRegistry()
        )
        records: list[ReconciledExtension] = []
        for ext in extensions:
            try:
                schema = registry.schema(ext.id, ext.version)
                defaults = registry.defaults(ext.id, ext.version)
            except LookupError:
                schema = {}
                defaults = {}
            records.append(
                ReconciledExtension(
                    id=ext.id,
                    version=ext.version,
                    status="active",
                    enabled=True,
                    config_schema=schema,
                    defaults=defaults,
                    config=ext.config,
                )
            )
        return cls(
            registry=registry,
            records=records,
            overrides=load_persisted_overrides(overrides_path),
            active_extensions=extensions,
            overrides_path=overrides_path,
        )

    def _to_resource(self, record: ReconciledExtension) -> ExtensionResource:
        startup = self._startup_state.get(record.id)
        pending_restart = (
            record.reload_policy == "restart_required"
            and startup is not None
            and (record.enabled, record.config) != startup
        )
        resource: ExtensionResource = {
            "id": record.id,
            "version": record.version,
            "status": record.status,
            "enabled": record.enabled,
            "config_schema": deepcopy(record.config_schema),
            "defaults": deepcopy(record.defaults),
            "config": deepcopy(record.config),
            "reload_policy": record.reload_policy,
            "pending_restart": pending_restart,
        }
        if record.warning is not None:
            resource["warning"] = record.warning
        active = self._active_by_id.get(record.id)
        if active is not None:
            caps = _capabilities_from_extension(active)
            if caps:
                resource["capabilities"] = caps
        return resource

    def list(self) -> list[ExtensionResource]:
        return [self._to_resource(self._records[key]) for key in sorted(self._records)]

    def update(
        self,
        extension_id: str,
        *,
        enabled: bool | None = None,
        config: dict[str, Json] | None = None,
    ) -> UpdateExtensionResult:
        record = self._records.get(extension_id)
        if record is None:
            raise RequestError(
                code="extension_not_found",
                message=f"Extension '{extension_id}' is not registered or configured",
            )
        if enabled is None and config is None:
            raise RequestError(
                code="invalid_request",
                message="Update must provide 'enabled' and/or 'config'",
            )
        if enabled is not None and not isinstance(enabled, bool):
            raise RequestError(code="invalid_request", message="enabled must be a boolean")
        if config is not None:
            if not isinstance(config, dict):
                raise RequestError(code="invalid_request", message="config must be a JSON object")
            try:
                finite_json(config)
            except ValueError as error:
                raise RequestError(code="invalid_request", message=str(error)) from error

        # Missing extension being disabled -> clean up its entry completely
        if record.status == "missing":
            if enabled is False:
                self._records.pop(extension_id, None)
                self._overrides.pop(extension_id, None)
                save_persisted_overrides(self._overrides_path, self._overrides)
                return {
                    "extension": None,
                    "removed": True,
                    "restart_required": False,
                }
            raise RequestError(
                code="invalid_request",
                message=(
                    f"Extension '{extension_id}' is not installed; install the package "
                    "or disable it to remove the entry"
                ),
            )

        next_enabled = record.enabled if enabled is None else enabled
        next_config = deepcopy(record.config) if config is None else deepcopy(config)

        # Validate config through the extension's own config_type when registered
        if record.version is not None:
            try:
                next_config = self._registry.validate(record.id, record.version, next_config)
            except LookupError:
                pass
            except (ValueError, ExtensionConfigurationError) as error:
                if next_enabled or config is not None:
                    raise RequestError(
                        code="invalid_request",
                        message=f"Invalid configuration for '{extension_id}': {error}",
                    ) from error

        next_status = "active" if next_enabled else "disabled"
        updated = replace(
            record,
            enabled=next_enabled,
            status=next_status,
            warning=None if next_enabled else record.warning,
            config=next_config,
        )
        self._records[extension_id] = updated
        self._overrides[extension_id] = ExtensionConfigOverride(
            enabled=next_enabled,
            config=next_config,
        )
        save_persisted_overrides(self._overrides_path, self._overrides)
        return {
            "extension": self._to_resource(updated),
            "removed": False,
            "restart_required": updated.reload_policy == "restart_required",
        }

    async def invoke_action(
        self,
        extension_id: str,
        action: str,
        *,
        arguments: dict[str, Json] | None = None,
    ) -> InvokeExtensionActionResult:
        record = self._records.get(extension_id)
        if record is None:
            raise RequestError(
                code="extension_not_found",
                message=f"Extension '{extension_id}' is not registered or configured",
            )
        active = self._active_by_id.get(extension_id)
        if active is None:
            raise RequestError(
                code="extension_action_not_found",
                message=f"Extension '{extension_id}' is not active",
            )
        selected: ExtensionAction | None = next(
            (item for item in active.actions if item.name == action),
            None,
        )
        if selected is None:
            raise RequestError(
                code="extension_action_not_found",
                message=f"Extension '{extension_id}' has no action '{action}'",
            )
        payload: dict[str, Json] = {} if arguments is None else arguments
        if not isinstance(payload, dict):
            raise RequestError(
                code="invalid_request",
                message="arguments must be a JSON object",
            )
        try:
            finite_json(payload)
            Draft202012Validator(selected.input_schema).validate(payload)
        except (ValueError, ValidationError) as error:
            raise RequestError(
                code="invalid_request",
                message=f"Invalid arguments for '{extension_id}.{action}': {error}",
            ) from error
        try:
            result = await selected.handler(deepcopy(payload))
        except RequestError:
            raise
        except (ValueError, LookupError) as error:
            raise RequestError(
                code="invalid_request",
                message=str(error),
            ) from error
        finite_json(result)
        return {
            "extension_id": extension_id,
            "action": action,
            "result": result,
        }
