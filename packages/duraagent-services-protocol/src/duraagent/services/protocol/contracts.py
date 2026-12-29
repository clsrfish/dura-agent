"""Transport-independent Service inputs, outputs and request errors."""

from typing import Literal, NotRequired, Required, TypedDict

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None
type Outcome = Literal["succeeded", "failed"]
type EphemeralKind = Literal["model_delta", "tool_progress"]
type SessionExecutionState = Literal["running", "waiting", "idle"]
type RuntimeObservationKind = Literal[
    "session_created",
    "session_metadata_updated",
    "session_config_updated",
    "session_state_changed",
]
type RequestErrorCode = Literal[
    "unauthorized",
    "invalid_request",
    "session_not_found",
    "session_exists",
    "binding_mismatch",
    "execution_conflict",
    "trigger_not_found",
    "trigger_exists",
    "trigger_paused",
    "extension_not_found",
    "extension_action_not_found",
    "pending_input_not_found",
    "input_already_consumed",
]
type ExtensionStatus = Literal["active", "disabled", "missing"]
type ExtensionReloadPolicy = Literal["immediate", "restart_required"]
type TriggerKind = Literal["cron", "interval", "once", "webhook"]
type TriggerStatus = Literal["active", "paused", "completed"]
type MisfirePolicy = Literal["skip", "fire_once", "catch_up"]


class RequestErrorData(TypedDict):
    code: RequestErrorCode
    message: str


class RequestError(RuntimeError):
    """An expected request rejection, not an execution result or an internal fault."""

    def __init__(self, *, code: RequestErrorCode, message: str) -> None:
        self.code: RequestErrorCode = code
        self.message = message
        super().__init__(f"[{code}] {message}")

    def as_dict(self) -> RequestErrorData:
        return {"code": self.code, "message": self.message}


class SessionInput(TypedDict):
    session_id: str


class SessionOverrides(TypedDict, total=False):
    reasoning_effort: str | None
    context_window_tokens: int | None
    max_operations_per_run: int
    tools: list[str] | None
    extension_config: dict[str, dict[str, Json]]
    metadata: dict[str, Json]


class CreateSessionInput(SessionInput, SessionOverrides):
    model: str


class ForkSessionInput(SessionInput):
    target_session_id: NotRequired[str | None]
    up_to_sequence: NotRequired[int | None]
    metadata: NotRequired[dict[str, Json]]
    request_id: NotRequired[str | None]


class UpdateSessionMetadataInput(SessionInput):
    metadata: dict[str, Json]
    event_id: NotRequired[str | None]


class UpdateSessionConfigInput(SessionInput):
    model: NotRequired[str]
    reasoning_effort: NotRequired[str | None]
    context_window_tokens: NotRequired[int | None]
    max_operations_per_run: NotRequired[int]
    event_id: NotRequired[str | None]


class UpdateSessionBindingInput(SessionInput):
    extension_config: NotRequired[dict[str, dict[str, Json]]]
    event_id: NotRequired[str | None]


class ListSessionsInput(TypedDict, total=False):
    include_archived: bool
    query: str | None


class RenameSessionInput(SessionInput):
    title: str
    event_id: NotRequired[str | None]


class ArchiveSessionInput(SessionInput):
    event_id: NotRequired[str | None]


class UnarchiveSessionInput(SessionInput):
    event_id: NotRequired[str | None]


class ContentBlockInput(TypedDict, total=False):
    type: Required[Literal["text", "image", "file"]]
    text: str | None
    media_type: str | None
    data: str | None
    name: str | None


class SendMessageInput(SessionInput):
    content: str
    input_id: NotRequired[str | None]
    content_blocks: NotRequired[list[ContentBlockInput]]


class ResumeSessionInput(SessionInput):
    input_id: NotRequired[str | None]


class CancelSessionInput(SessionInput):
    reason: NotRequired[str | None]


class SubmitEventInput(SessionInput):
    event: dict[str, Json]


class SubmitExternalEventInput(SessionInput):
    source: str
    name: str
    value: Json
    event_id: NotRequired[str | None]
    causation_id: NotRequired[str | None]
    correlation_id: NotRequired[str | None]


class SubmitToolResultInput(SessionInput):
    call_id: str
    result: Json
    outcome: NotRequired[Outcome]


class ModelResource(TypedDict):
    name: str
    provider_id: str
    provider_type: str
    vendor: str
    model_id: str
    display_name: NotRequired[str]
    reasoning_efforts: NotRequired[list[str]]
    max_context_window_tokens: NotRequired[int]
    max_output_tokens: NotRequired[int]


class ModelConfiguration(TypedDict):
    name: str
    reasoning_effort: str | None
    context_window_tokens: int | None


class SessionConfiguration(TypedDict):
    system_prompt: str
    model: ModelConfiguration
    max_operations_per_run: int
    tools: list[str] | None
    extension_config: dict[str, dict[str, Json]]


type InboxDisposition = Literal["queued", "pending"]


class InputReference(TypedDict):
    event_id: str
    type: str
    disposition: InboxDisposition


class PendingInputUpdatedResult(TypedDict):
    session_id: str
    event_id: str
    content: str


class PendingInputDeletedResult(TypedDict):
    session_id: str
    event_id: str
    deleted: bool


class CallResource(TypedDict):
    call_id: str
    kind: str
    status: str
    waiting: bool
    awaiting_external_result: bool
    request: dict[str, Json]
    start: dict[str, Json] | None
    result: dict[str, Json] | None
    attempt_failure: dict[str, Json] | None
    retry: dict[str, Json] | None


class InputReceipt(TypedDict):
    session_id: str
    created: bool
    event_id: str


class CancelSessionResult(TypedDict):
    session_id: str
    cancelled: bool
    execution_state: SessionExecutionState
    event_id: str | None


class SessionIdentity(TypedDict):
    session_id: str


class SessionSummary(TypedDict):
    session_id: str
    model: str | None
    metadata: dict[str, Json]
    execution_state: SessionExecutionState
    waiting_call_count: int
    pending_input_count: int
    last_wake_source: str | None
    needs_attention: bool
    can_resume: bool
    created_at: str
    updated_at: str


class SessionUsageMetrics(TypedDict):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latest_input_tokens: int | None
    context_window_tokens: int | None
    model_call_count: int
    tool_call_count: int
    compaction_count: int
    tool_durations_ms: dict[str, int]


class SessionResource(TypedDict):
    session_id: str
    version: int
    config: SessionConfiguration
    metadata: dict[str, Json]
    pending_inputs: list[InputReference]
    calls: list[CallResource]
    usage: NotRequired[SessionUsageMetrics]


class HistoryItem(TypedDict):
    index: int
    recorded_at: str
    event: dict[str, Json]


class EphemeralUpdateItem(TypedDict):
    session_id: str
    call_id: str
    kind: EphemeralKind
    text: str | None
    data: Json
    timestamp: str


class RuntimeObservationItem(TypedDict):
    kind: RuntimeObservationKind
    session_id: str
    summary: SessionSummary
    timestamp: str


class CreateTriggerInput(TypedDict):
    session_id: str
    kind: TriggerKind
    name: str
    trigger_id: NotRequired[str | None]
    namespace: NotRequired[str | None]
    event_name: NotRequired[str | None]
    payload: NotRequired[Json]
    cron: NotRequired[str | None]
    timezone: NotRequired[str]
    interval_seconds: NotRequired[float | None]
    run_at: NotRequired[str | None]
    misfire_policy: NotRequired[MisfirePolicy]
    webhook_secret: NotRequired[str | None]
    signature_header: NotRequired[str]


class TriggerResource(TypedDict):
    trigger_id: str
    namespace: str
    session_id: str
    kind: TriggerKind
    name: str
    status: TriggerStatus
    event_name: str
    payload: Json
    timezone: str
    misfire_policy: MisfirePolicy
    has_webhook_secret: bool
    signature_header: str
    fire_count: int
    created_at: str
    updated_at: str
    cron: str | None
    interval_seconds: float | None
    run_at: str | None
    next_fire_at: str | None
    last_fired_at: str | None


class DeleteTriggerResult(TypedDict):
    trigger_id: str
    deleted: bool


class WebhookDeliveryResult(TypedDict):
    trigger_id: str
    namespace: str
    session_id: str
    event_id: str
    idempotency_key: str
    created: bool
    deduplicated: bool
    source: str
    timestamp: str


class ExtensionActionResource(TypedDict):
    name: str
    description: str
    input_schema: dict[str, Json]


class ExtensionCapabilities(TypedDict, total=False):
    tools: list[str]
    providers: list[str]
    interceptors: list[str]
    actions: list[ExtensionActionResource]


class ExtensionResource(TypedDict):
    id: str
    version: str | None
    status: ExtensionStatus
    enabled: bool
    warning: NotRequired[str | None]
    config_schema: dict[str, Json]
    defaults: dict[str, Json]
    config: dict[str, Json]
    reload_policy: ExtensionReloadPolicy
    pending_restart: NotRequired[bool]
    capabilities: NotRequired[ExtensionCapabilities]


class UpdateExtensionInput(TypedDict, total=False):
    enabled: bool
    config: dict[str, Json]


class UpdateExtensionResult(TypedDict):
    extension: ExtensionResource | None
    removed: bool
    restart_required: bool


class InvokeExtensionActionResult(TypedDict):
    extension_id: str
    action: str
    result: Json
