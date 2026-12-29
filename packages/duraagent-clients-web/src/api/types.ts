export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export type JsonObject = { [key: string]: JsonValue };

export type EphemeralKind = "model_delta" | "tool_progress";
export type SessionExecutionState = "running" | "waiting" | "idle";
export type InboxDisposition = "queued" | "pending";
export type RuntimeObservationKind =
  | "session_created"
  | "session_metadata_updated"
  | "session_config_updated"
  | "session_state_changed";

export type StatusState =
  | "disconnected"
  | "loading"
  | "ready"
  | "empty"
  | "unauthorized"
  | "unavailable"
  | "invalid-response"
  | "error";

export type StreamState =
  | "stopped"
  | "connecting"
  | "reconnecting"
  | "live"
  | "error";

export type AttemptState = "pending" | "accepted" | "rejected" | "unknown";

export interface ModelResource {
  name: string;
  provider_id: string;
  provider_type: string;
  vendor: string;
  model_id: string;
  display_name?: string;
  reasoning_efforts?: string[];
  max_context_window_tokens?: number;
  max_output_tokens?: number;
}

export interface ModelConfiguration {
  name: string;
  reasoning_effort: string | null;
  context_window_tokens: number | null;
}

export interface SessionConfiguration {
  system_prompt: string;
  model: ModelConfiguration;
  max_operations_per_run: number;
  tools: string[] | null;
  extension_config: Record<string, JsonObject>;
}

export interface InputReference {
  event_id: string;
  type: string;
  disposition: InboxDisposition;
}

export interface CallResource {
  call_id: string;
  kind: string;
  status: "before" | "executing" | "completed";
  waiting: boolean;
  awaiting_external_result: boolean;
  request: JsonObject;
  start: JsonObject | null;
  result: JsonObject | null;
  attempt_failure: JsonObject | null;
  retry: JsonObject | null;
}

export interface SessionSummary {
  session_id: string;
  model?: string | null;
  metadata?: JsonObject;
  execution_state?: SessionExecutionState;
  waiting_call_count?: number;
  pending_input_count?: number;
  last_wake_source?: string | null;
  needs_attention?: boolean;
  can_resume?: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface SessionUsageMetrics {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  latest_input_tokens: number | null;
  context_window_tokens: number | null;
  model_call_count: number;
  tool_call_count: number;
  compaction_count: number;
  tool_durations_ms: Record<string, number>;
}

export interface SessionResource {
  session_id: string;
  version: number;
  config: SessionConfiguration;
  metadata: JsonObject;
  pending_inputs: InputReference[];
  calls: CallResource[];
  usage?: SessionUsageMetrics;
}

export interface HistoryItem {
  index: number;
  recorded_at: string;
  event: JsonObject;
}

export interface EphemeralUpdateItem {
  session_id: string;
  call_id: string;
  kind: EphemeralKind;
  text: string | null;
  data: JsonValue;
  timestamp: string;
}

export interface EphemeralDisplayEntry {
  call_id: string;
  kind: EphemeralKind;
  text: string;
  reasoning: string;
  data: JsonValue;
  timestamp: string;
}

export interface ContentBlockInput {
  type: "text" | "image" | "file";
  text?: string | null;
  media_type?: string | null;
  data?: string | null;
  name?: string | null;
}

export interface DraftAttachment {
  id: string;
  block: ContentBlockInput;
  sizeBytes: number;
}

export interface RuntimeObservationItem {
  kind: RuntimeObservationKind;
  session_id: string;
  summary: SessionSummary;
  timestamp: string;
}

export type ExtensionStatus = "active" | "disabled" | "missing";
export type ExtensionReloadPolicy = "immediate" | "restart_required";

export interface JsonSchemaProperty {
  type?: string | string[];
  anyOf?: JsonSchemaProperty[];
  title?: string;
  description?: string;
  default?: JsonValue;
  enum?: JsonValue[];
  items?: JsonSchemaProperty;
  properties?: Record<string, JsonSchemaProperty>;
  required?: string[];
  additionalProperties?: boolean | JsonSchemaProperty;
  minimum?: number;
  maximum?: number;
  "x-secret"?: boolean;
  "x-widget"?: string;
  "x-scope"?: string;
}

export interface ExtensionActionResource {
  name: string;
  description: string;
  input_schema: JsonSchemaProperty;
}

export interface ExtensionCapabilities {
  tools?: string[];
  providers?: string[];
  interceptors?: string[];
  actions?: ExtensionActionResource[];
}

export interface ExtensionResource {
  id: string;
  version: string | null;
  status: ExtensionStatus;
  enabled: boolean;
  warning?: string | null;
  config_schema: JsonSchemaProperty;
  defaults: JsonObject;
  config: JsonObject;
  reload_policy: ExtensionReloadPolicy;
  pending_restart?: boolean;
  capabilities?: ExtensionCapabilities;
}

export interface ExtensionListResponse {
  extensions: ExtensionResource[];
}

export interface UpdateExtensionResult {
  extension: ExtensionResource | null;
  removed: boolean;
  restart_required: boolean;
}

export interface InvokeExtensionActionResult {
  extension_id: string;
  action: string;
  result: JsonValue;
}

export type WriteOperation =
  | "create"
  | "send"
  | "resume"
  | "cancel"
  | "answer"
  | "rename"
  | "archive"
  | "unarchive"
  | "fork"
  | "update_config"
  | "update_binding"
  | "update_extension"
  | "invoke_extension_action"
  | "update_pending_input"
  | "delete_pending_input";

export interface WriteRequestDescriptor {
  readonly operation: WriteOperation;
  readonly parameters: Readonly<Record<string, string>>;
  readonly body: string;
}

export interface WriteAttempt {
  readonly serviceUrl: string;
  readonly request: WriteRequestDescriptor;
  state: AttemptState;
  uncertain: boolean;
  message: string;
  serial: number;
  controller: AbortController | null;
}

export interface CreationDraftState {
  session_id: string;
  title: string;
  prompt: string;
  attachments: DraftAttachment[];
  model: string | null;
  reasoning_effort: string | null;
  context_window_tokens: number | null;
  models: string[];
  modelResources: ModelResource[];
  modelMessage: string;
  attempt: WriteAttempt | null;
}

export interface InputDraftState {
  draft: string;
  attachments: DraftAttachment[];
  attempt: WriteAttempt | null;
  warning: boolean;
}

export interface InquiryOrigin {
  call_id: string;
  point: string;
  key: string;
  status: "before" | "executing" | "completed";
}

export interface InquiryFact {
  prompt: string;
  origin: InquiryOrigin | null;
}

export interface InquiryEntry {
  readonly parameters: Readonly<{ session: string; call: string }>;
  readonly fact: InquiryFact;
  readonly request: JsonObject;
  readonly start: JsonObject | null;
  available: boolean;
  draft: string;
  mode: "text" | "json";
  attempt: WriteAttempt | null;
  error: string;
}

export interface InquiryGroupState {
  entries: Map<string, InquiryEntry>;
  closed: Set<string>;
  version: number;
  notice: string;
}
