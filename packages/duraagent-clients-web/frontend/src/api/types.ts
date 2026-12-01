export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export type JsonObject = { [key: string]: JsonValue };

export type Outcome = "succeeded" | "failed";
export type EphemeralKind = "model_delta" | "tool_progress";
export type SessionExecutionState = "running" | "waiting" | "idle";
export type RuntimeObservationKind =
  | "session_created"
  | "session_metadata_updated"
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

export interface RuntimeList {
  runtimes: string[];
}

export interface ModelResource {
  name: string;
  provider_id: string;
  provider_type: string;
  vendor: string;
  model_id: string;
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
}

export interface CallResource {
  call_id: string;
  kind: string;
  status: "before" | "executing" | "completed";
  waiting: boolean;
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
  created_at?: string;
  updated_at?: string;
}

export interface SessionResource {
  session_id: string;
  version: number;
  config: SessionConfiguration;
  metadata: JsonObject;
  pending_inputs: InputReference[];
  calls: CallResource[];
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
  data: JsonValue;
  timestamp: string;
}

export interface RuntimeObservationItem {
  kind: RuntimeObservationKind;
  session_id: string;
  summary: SessionSummary;
  timestamp: string;
}

export interface InputReceipt {
  session_id: string;
  created: boolean;
  event_id: string;
}

export interface ServiceErrorPayload {
  error: {
    code: string;
    message: string;
  };
}

export type WriteOperation = "create" | "send" | "resume" | "answer" | "external-event" | "metadata";

export interface WriteRequestDescriptor {
  readonly operation: WriteOperation;
  readonly parameters: Readonly<Record<string, string>>;
  readonly body: string;
}

export interface WriteAttempt {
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
  mode: "foreground" | "background";
  model: string | null;
  system_prompt: string | null;
  reasoning_effort: string | null;
  configuration: string;
  models: string[];
  modelMessage: string;
  attempt: WriteAttempt | null;
  warning: boolean;
}

export interface InputDraftState {
  draft: string;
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
  readonly parameters: Readonly<{ runtime: string; session: string; call: string }>;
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
