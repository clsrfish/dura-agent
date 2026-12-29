"""Instance-scoped, namespace-isolated state store for channel bindings and replay protection."""

from __future__ import annotations

import json
import os
import tempfile
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

type CorrelationKind = Literal["approval", "inquiry"]
IM_CHANNEL_TYPES = frozenset({"telegram", "feishu"})


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class SessionBinding:
    """Mapping from an external channel chat/account to a DuraAgent Session."""

    namespace: str
    channel_type: str
    account_id: str
    external_chat_id: str
    session_id: str
    last_history_index: int = -1
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.updated_at:
            object.__setattr__(self, "updated_at", _utc_now())


@dataclass(frozen=True)
class PendingCorrelation:
    """Correlation record tying an outbound Needs-Attention notification to a waiting Call."""

    correlation_id: str
    namespace: str
    session_id: str
    call_id: str
    kind: CorrelationKind
    channel_type: str
    account_id: str
    external_chat_id: str
    prompt: str
    requested_action: str
    created_at: str = ""
    resolved: bool = False

    def __post_init__(self) -> None:
        if not self.created_at:
            object.__setattr__(self, "created_at", _utc_now())


class BridgeStore(Protocol):
    """Explicitly injected persistence boundary for bridge bindings, correlations, and dedup."""

    def get_binding(
        self,
        namespace: str,
        channel_type: str,
        account_id: str,
        external_chat_id: str,
    ) -> SessionBinding | None: ...

    def set_binding(self, binding: SessionBinding) -> None: ...

    def bindings_for_session(self, namespace: str, session_id: str) -> list[SessionBinding]: ...

    def list_bindings(self, namespace: str | None = None) -> list[SessionBinding]: ...

    def get_correlation(
        self,
        namespace: str,
        correlation_id: str,
    ) -> PendingCorrelation | None: ...

    def find_correlation_for_call(
        self,
        namespace: str,
        session_id: str,
        call_id: str,
    ) -> PendingCorrelation | None: ...

    def find_latest_open_correlation_for_session(
        self,
        namespace: str,
        session_id: str,
    ) -> PendingCorrelation | None: ...

    def save_correlation(self, correlation: PendingCorrelation) -> None: ...

    def mark_correlation_resolved(self, namespace: str, correlation_id: str) -> bool: ...

    def record_delivery_if_new(
        self,
        namespace: str,
        channel_type: str,
        account_id: str,
        delivery_id: str,
    ) -> bool: ...

    def has_delivery(
        self,
        namespace: str,
        channel_type: str,
        account_id: str,
        delivery_id: str,
    ) -> bool: ...


def _binding_key(namespace: str, channel_type: str, account_id: str, external_chat_id: str) -> str:
    return json.dumps([namespace, channel_type, account_id, external_chat_id])


def _correlation_key(namespace: str, correlation_id: str) -> str:
    return json.dumps([namespace, correlation_id])


def _delivery_key(namespace: str, channel_type: str, account_id: str, delivery_id: str) -> str:
    return json.dumps([namespace, channel_type, account_id, delivery_id])


class InMemoryBridgeStore:
    """In-memory, instance-scoped bridge state store."""

    def __init__(self, *, max_deliveries: int = 10_000) -> None:
        if max_deliveries < 1:
            raise ValueError("max_deliveries must be >= 1")
        self._max_deliveries = max_deliveries
        self._bindings: dict[str, SessionBinding] = {}
        self._correlations: dict[str, PendingCorrelation] = {}
        self._deliveries: OrderedDict[str, str] = OrderedDict()

    def get_binding(
        self,
        namespace: str,
        channel_type: str,
        account_id: str,
        external_chat_id: str,
    ) -> SessionBinding | None:
        return self._bindings.get(
            _binding_key(namespace, channel_type, account_id, external_chat_id)
        )

    def set_binding(self, binding: SessionBinding) -> None:
        key = _binding_key(
            binding.namespace,
            binding.channel_type,
            binding.account_id,
            binding.external_chat_id,
        )
        if binding.channel_type in IM_CHANNEL_TYPES:
            for existing_key, existing in self._bindings.items():
                if (
                    existing_key != key
                    and existing.namespace == binding.namespace
                    and existing.session_id == binding.session_id
                    and existing.channel_type in IM_CHANNEL_TYPES
                ):
                    raise ValueError(
                        f"Session {binding.session_id!r} is already bound to "
                        f"{existing.channel_type}:{existing.account_id}:{existing.external_chat_id}"
                    )
        self._bindings[key] = binding
        self._persist()

    def bindings_for_session(self, namespace: str, session_id: str) -> list[SessionBinding]:
        return [
            binding
            for binding in self._bindings.values()
            if binding.namespace == namespace and binding.session_id == session_id
        ]

    def list_bindings(self, namespace: str | None = None) -> list[SessionBinding]:
        if namespace is None:
            return list(self._bindings.values())
        return [b for b in self._bindings.values() if b.namespace == namespace]

    def get_correlation(
        self,
        namespace: str,
        correlation_id: str,
    ) -> PendingCorrelation | None:
        return self._correlations.get(_correlation_key(namespace, correlation_id))

    def find_correlation_for_call(
        self,
        namespace: str,
        session_id: str,
        call_id: str,
    ) -> PendingCorrelation | None:
        for item in self._correlations.values():
            if (
                item.namespace == namespace
                and item.session_id == session_id
                and item.call_id == call_id
            ):
                return item
        return None

    def find_latest_open_correlation_for_session(
        self,
        namespace: str,
        session_id: str,
    ) -> PendingCorrelation | None:
        candidates = [
            item
            for item in self._correlations.values()
            if item.namespace == namespace and item.session_id == session_id and not item.resolved
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda item: item.created_at)
        return candidates[-1]

    def save_correlation(self, correlation: PendingCorrelation) -> None:
        key = _correlation_key(correlation.namespace, correlation.correlation_id)
        self._correlations[key] = correlation
        self._persist()

    def mark_correlation_resolved(self, namespace: str, correlation_id: str) -> bool:
        key = _correlation_key(namespace, correlation_id)
        existing = self._correlations.get(key)
        if existing is None or existing.resolved:
            return False
        self._correlations[key] = replace(existing, resolved=True)
        self._persist()
        return True

    def record_delivery_if_new(
        self,
        namespace: str,
        channel_type: str,
        account_id: str,
        delivery_id: str,
    ) -> bool:
        key = _delivery_key(namespace, channel_type, account_id, delivery_id)
        if key in self._deliveries:
            return False
        self._deliveries[key] = _utc_now()
        while len(self._deliveries) > self._max_deliveries:
            self._deliveries.popitem(last=False)
        self._persist()
        return True

    def has_delivery(
        self,
        namespace: str,
        channel_type: str,
        account_id: str,
        delivery_id: str,
    ) -> bool:
        return _delivery_key(namespace, channel_type, account_id, delivery_id) in self._deliveries

    def _persist(self) -> None:
        """Hook overridden by file-backed stores."""


class JsonFileBridgeStore(InMemoryBridgeStore):
    """JSON-file-backed bridge store using atomic file replacement for crash safety."""

    def __init__(self, path: Path, *, max_deliveries: int = 10_000) -> None:
        super().__init__(max_deliveries=max_deliveries)
        self._path = path.expanduser()
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        if not self._path.exists():
            return
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid bridge state file: {self._path}")
        for key, item in raw.get("bindings", {}).items():
            self._bindings[key] = SessionBinding(**item)
        for key, item in raw.get("correlations", {}).items():
            self._correlations[key] = PendingCorrelation(**item)
        for key, timestamp in raw.get("deliveries", {}).items():
            self._deliveries[key] = str(timestamp)
        while len(self._deliveries) > self._max_deliveries:
            self._deliveries.popitem(last=False)

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "bindings": {key: asdict(value) for key, value in self._bindings.items()},
            "correlations": {key: asdict(value) for key, value in self._correlations.items()},
            "deliveries": dict(self._deliveries),
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._path.parent),
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
