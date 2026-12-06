import {
  getContextWindowOptions,
  getDefaultContextWindow,
  getDefaultReasoningEffort,
} from "../api/modelFormat";
import {
  buildWebSocketUrl,
  DEFAULT_SERVICE_URL,
  makeWriteDescriptor,
  normalizeServiceUrl,
  ReadError,
  readResource,
  sendWriteRequest,
} from "../api/client";
import {
  fetchExtensionsList,
  invokeExtensionActionRequest,
  updateExtensionConfig,
} from "./extensions";
import {
  deriveSessionTitle,
  findOwningForegroundSessionId,
  getDescendantBackgroundSessionIds,
  getSessionTitle,
  getSubagentMeta,
  isArchivedSession,
  isBackgroundSession,
  matchesSessionQuery,
} from "./sessionTree";
import {
  getNotificationPermission,
  type NotificationPermissionState,
  notifySessionTransition,
  requestNotificationPermission,
} from "./notifications";
import { extractModelDeltaChannels } from "./reasoning";
import type {
  CreationDraftState,
  DraftAttachment,
  EphemeralDisplayEntry,
  HistoryItem,
  InquiryEntry,
  InquiryGroupState,
  InputDraftState,
  JsonObject,
  SessionResource,
  SessionSummary,
  StatusState,
  StreamState,
  WriteAttempt,
  WriteOperation,
} from "../api/types";
import {
  eventFields,
  extractInquiryFact,
  isNonBlank,
  isObject,
  isString,
  sameJSON,
  validateEphemeralItem,
  validateFiniteExactJson,
  validateHistory,
  validateHistoryItem,
  validateModels,
  validateRuntimeObservationItem,
  validateSessionResource,
  validateSessions,
} from "../api/validators";

interface ObservationState {
  session: string | null;
  stopped: boolean;
  events: HistoryItem[];
}

interface ActiveSubscription {
  socket: WebSocket;
  controller: AbortController;
  deadline: ReturnType<typeof setTimeout> | null;
  resourceTimer: ReturnType<typeof setTimeout> | null;
  resourceBusy: boolean;
  resourceDirty: boolean;
  scheduleResource?: () => void;
  initial: number | null;
  cursor: number | null;
  checkpoint: number | null;
  events: HistoryItem[] | null;
  buffer: HistoryItem[];
  bufferBytes: number;
  batchCount: number;
  batchBytes: number;
}

interface ReadRequest {
  generation: number;
  signal: AbortSignal;
  manualSnapshot: boolean;
}

export interface BubbledInquiryItem {
  sessionId: string;
  sessionTitle: string | null;
  subagentName: string | null;
  callId: string;
  entry: InquiryEntry;
  available: boolean;
}

export interface WebClientViewState {
  version: number;
  connected: boolean;
  serviceUrl: string;
  statusState: StatusState;
  statusMessage: string;
  streamState: StreamState;
  streamMessage: string;
  runtimeStreamState: StreamState;
  canReconnect: boolean;
  canStopStream: boolean;
  sessions: SessionSummary[];
  sessionsPlaceholder: string;
  searchQuery: string;
  includeArchived: boolean;
  lifecyclePendingIds: string[];
  sessionId: string | null;
  selectedLabel: string;
  emptyMessage: string;
  hasResource: boolean;
  snapshot: SessionResource | null;
  snapshotText: string;
  history: HistoryItem[];
  ephemeral: EphemeralDisplayEntry[];
  creation: CreationDraftState | null;
  createValidationError: string;
  input: InputDraftState | null;
  cancelling: boolean;
  configUpdating: boolean;
  configError: string;
  inquiryGroup: InquiryGroupState | null;
  inquiryActive: boolean;
  inquiryRefreshing: boolean;
  bubbledInquiries: BubbledInquiryItem[];
  notificationsEnabled: boolean;
  notificationPermission: NotificationPermissionState;
}

export class WebClientStore {
  private listeners = new Set<() => void>();
  private version = 0;

  // In-memory only; never written to localStorage, sessionStorage, or cookies.
  private connected = false;
  private connectionId = 0;
  private token = "";
  private serviceUrl = DEFAULT_SERVICE_URL;
  private generation = 0;
  private controller: AbortController | null = null;
  private modelController: AbortController | null = null;
  private modelGeneration = 0;
  private sessionId: string | null = null;
  private selectionVersion = 0;

  private subscription: ActiveSubscription | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private runtimeSocket: WebSocket | null = null;
  private runtimeReconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private runtimeStreamState: StreamState = "stopped";
  private observation: ObservationState | null = null;
  private bubbledGeneration = 0;
  private bubbledControllers = new Map<string, AbortController>();
  private bubbledSessions = new Set<string>();
  private cancellingSessionId: string | null = null;
  private bubbledSignatures = new Map<string, string>();

  private sessions: SessionSummary[] = [];
  private sessionsPlaceholder = "Select a Session";
  private searchQuery = "";
  private includeArchived = false;
  private lifecyclePending = new Set<string>();
  private searchTimer: ReturnType<typeof setTimeout> | null = null;
  private sessionsFilterController: AbortController | null = null;
  private sessionsFilterGeneration = 0;

  private statusState: StatusState = "disconnected";
  private statusMessage = "Disconnected. Enter a Service token.";
  private streamState: StreamState = "stopped";
  private streamMessage = "Select a Session to observe new facts.";

  private selectedLabel = "No Session selected";
  private emptyMessage = "Connect to browse saved work.";
  private hasResource = false;
  private snapshot: SessionResource | null = null;
  private snapshotText = "";
  private history: HistoryItem[] = [];

  private creations = new Map<string, CreationDraftState>();
  private createValidationErrors = new Map<string, string>();
  private pendingFirstMessages = new WeakMap<
    WriteAttempt,
    { prompt: string; attachments: DraftAttachment[] }
  >();
  private pendingAutoTitles = new Map<string, string>();
  private inputs = new Map<string, InputDraftState>();
  private inquiries = new Map<string, InquiryGroupState>();
  private ephemeral = new Map<string, EphemeralDisplayEntry>();
  private activeInquiryGroup: InquiryGroupState | null = null;
  private refreshingInquiryGroup: InquiryGroupState | null = null;
  private configUpdating = false;
  private configError = "";
  private notificationsEnabled = false;
  private notificationPermission: NotificationPermissionState = getNotificationPermission();

  private cachedSnapshot: WebClientViewState | null = null;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private emit(): void {
    this.version += 1;
    this.cachedSnapshot = null;
    for (const listener of this.listeners) {
      listener();
    }
  }

  getSnapshot = (): WebClientViewState => {
    if (this.cachedSnapshot) return this.cachedSnapshot;
    const connected = this.connected;
    const creation = connected ? this.creationState() : null;
    const input =
      connected && this.sessionId !== null ? this.inputState(this.sessionId) : null;
    const group = this.currentInquiryGroup();
    this.cachedSnapshot = {
      version: this.version,
      connected,
      serviceUrl: this.serviceUrl,
      statusState: this.statusState,
      statusMessage: this.statusMessage,
      streamState: this.streamState,
      streamMessage: this.streamMessage,
      runtimeStreamState: this.runtimeStreamState,
      canReconnect: connected && this.sessionId !== null,
      canStopStream: Boolean(this.subscription || this.reconnectTimer),
      sessions: [...this.sessions],
      sessionsPlaceholder: this.sessionsPlaceholder,
      searchQuery: this.searchQuery,
      includeArchived: this.includeArchived,
      lifecyclePendingIds: Array.from(this.lifecyclePending),
      sessionId: this.sessionId,
      selectedLabel: this.selectedLabel,
      emptyMessage: this.emptyMessage,
      hasResource: this.hasResource,
      snapshot: this.snapshot,
      snapshotText: this.snapshotText,
      history: [...this.history],
      ephemeral: Array.from(this.ephemeral.values()),
      creation: creation
        ? {
            ...creation,
            attachments: [...creation.attachments],
            models: [...creation.models],
            modelResources: [...creation.modelResources],
          }
        : null,
      createValidationError: connected
        ? (this.createValidationErrors.get(this.serviceKey()) ?? "")
        : "",
      input: input ? { ...input, attachments: [...input.attachments] } : null,
      cancelling: this.sessionId !== null && this.cancellingSessionId === this.sessionId,
      configUpdating: this.configUpdating,
      configError: this.configError,
      inquiryGroup: group,
      inquiryActive: Boolean(group && this.activeInquiryGroup === group),
      inquiryRefreshing: Boolean(group && this.refreshingInquiryGroup === group),
      bubbledInquiries: this.collectBubbledInquiries(),
      notificationsEnabled: this.notificationsEnabled,
      notificationPermission: this.notificationPermission,
    };
    return this.cachedSnapshot;
  };

  private serviceKey(): string {
    return this.serviceUrl;
  }

  private sessionKey(session: string): string {
    return JSON.stringify([this.serviceUrl, session]);
  }

  private creationState(): CreationDraftState {
    const key = this.serviceKey();
    let state = this.creations.get(key);
    if (!state) {
      state = {
        session_id: "",
        title: "",
        prompt: "",
        attachments: [],
        model: null,
        reasoning_effort: null,
        context_window_tokens: null,
        models: [],
        modelResources: [],
        modelMessage: "Connect to discover models.",
        attempt: null,
      };
      this.creations.set(key, state);
    }
    return state;
  }

  private inputState(session: string): InputDraftState {
    const key = this.sessionKey(session);
    let state = this.inputs.get(key);
    if (!state) {
      state = { draft: "", attachments: [], attempt: null, warning: false };
      this.inputs.set(key, state);
    }
    return state;
  }

  private inquiryGroupFor(sessionId?: string | null): InquiryGroupState | null {
    const targetSession = sessionId ?? this.sessionId;
    if (!this.connected || targetSession === null) return null;
    const key = this.sessionKey(targetSession);
    let group = this.inquiries.get(key);
    if (!group) {
      group = { entries: new Map(), closed: new Set(), version: -1, notice: "" };
      this.inquiries.set(key, group);
    }
    return group;
  }

  private currentInquiryGroup(): InquiryGroupState | null {
    return this.inquiryGroupFor(this.sessionId);
  }

  private collectBubbledInquiries(): BubbledInquiryItem[] {
    if (!this.connected || this.bubbledSessions.size === 0) return [];
    const items: BubbledInquiryItem[] = [];
    for (const summary of this.sessions) {
      const sid = summary.session_id;
      if (!this.bubbledSessions.has(sid)) continue;
      const group = this.inquiries.get(this.sessionKey(sid));
      if (!group) continue;
      const sessionTitle = getSessionTitle(summary.metadata);
      const subagentName = getSubagentMeta(summary.metadata)?.name ?? null;
      for (const entry of group.entries.values()) {
        const available = entry.available && !group.closed.has(entry.parameters.call);
        if (!available && (!entry.attempt || entry.attempt.state === "accepted")) continue;
        items.push({
          sessionId: sid,
          sessionTitle,
          subagentName,
          callId: entry.parameters.call,
          entry,
          available,
        });
      }
    }
    return items;
  }

  private clearBubbledInquiries(): void {
    this.bubbledGeneration += 1;
    for (const controller of this.bubbledControllers.values()) {
      controller.abort();
    }
    this.bubbledControllers.clear();
    this.bubbledSessions.clear();
    this.bubbledSignatures.clear();
  }

  private syncBubbledInquiries(): void {
    if (!this.connected || this.sessionId === null) {
      if (this.bubbledSessions.size > 0 || this.bubbledControllers.size > 0) {
        this.clearBubbledInquiries();
      }
      return;
    }
    const activeSummary = this.sessions.find((item) => item.session_id === this.sessionId);
    const effectiveMeta =
      this.snapshot?.session_id === this.sessionId ? this.snapshot.metadata : activeSummary?.metadata;
    if (
      activeSummary &&
      isBackgroundSession({ ...activeSummary, metadata: effectiveMeta ?? activeSummary.metadata })
    ) {
      if (this.bubbledSessions.size > 0 || this.bubbledControllers.size > 0) {
        this.clearBubbledInquiries();
      }
      return;
    }

    const descendantIds = getDescendantBackgroundSessionIds(this.sessionId, this.sessions);
    const waitingIds = new Set<string>();
    const signatures = new Map<string, string>();
    for (const sid of descendantIds) {
      const summary = this.sessions.find((item) => item.session_id === sid);
      if (!summary) continue;
      if (summary.needs_attention === true || (summary.waiting_call_count ?? 0) > 0) {
        waitingIds.add(sid);
        signatures.set(
          sid,
          `${summary.execution_state ?? ""}|${summary.waiting_call_count ?? 0}|${Boolean(summary.needs_attention)}|${summary.updated_at ?? ""}`,
        );
      }
    }

    for (const [sid, controller] of this.bubbledControllers.entries()) {
      if (!waitingIds.has(sid)) {
        controller.abort();
        this.bubbledControllers.delete(sid);
      }
    }
    for (const sid of Array.from(this.bubbledSessions)) {
      if (!waitingIds.has(sid)) {
        const group = this.inquiries.get(this.sessionKey(sid));
        if (group) {
          for (const entry of group.entries.values()) {
            entry.available = false;
          }
        }
        const hasPendingRetry = group
          ? Array.from(group.entries.values()).some(
              (entry) => entry.attempt !== null && entry.attempt.state !== "accepted",
            )
          : false;
        if (!hasPendingRetry) {
          this.bubbledSessions.delete(sid);
        }
        this.bubbledSignatures.delete(sid);
      }
    }

    for (const sid of waitingIds) {
      this.bubbledSessions.add(sid);
      const sig = signatures.get(sid) ?? "";
      if (this.bubbledSignatures.get(sid) !== sig) {
        this.bubbledSignatures.set(sid, sig);
        void this.fetchBubbledSession(sid);
      }
    }
  }

  private async fetchBubbledSession(sessionId: string): Promise<void> {
    if (!this.connected) return;
    const gen = this.bubbledGeneration;
    const connectionId = this.connectionId;
    const token = this.token;
    this.bubbledControllers.get(sessionId)?.abort();
    const controller = new AbortController();
    this.bubbledControllers.set(sessionId, controller);
    try {
      const snapshot = await readResource(
        this.serviceUrl,
        "session",
        { session: sessionId },
        token,
        validateSessionResource,
        controller.signal,
      );
      if (
        gen !== this.bubbledGeneration ||
        this.connectionId !== connectionId ||
        this.bubbledControllers.get(sessionId) !== controller
      ) {
        return;
      }
      this.bubbledControllers.delete(sessionId);
      if (snapshot.session_id !== sessionId) return;
      this.syncInquiryGroupFromSnapshot(sessionId, snapshot);
      this.emit();
    } catch (error) {
      const isCurrent = this.bubbledControllers.get(sessionId) === controller;
      if (isCurrent) {
        this.bubbledControllers.delete(sessionId);
      }
      if (
        !isCurrent ||
        gen !== this.bubbledGeneration ||
        this.connectionId !== connectionId ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        return;
      }
      this.bubbledSignatures.delete(sessionId);
      if (error instanceof ReadError && error.state === "unauthorized") {
        this.disconnect(error.message, "unauthorized");
      }
    }
  }

  private observationState(): ObservationState {
    if (!this.observation || this.observation.session !== this.sessionId) {
      this.observation = {
        session: this.sessionId,
        stopped: false,
        events: [],
      };
    }
    return this.observation;
  }

  private setStatus(state: StatusState, message: string): void {
    this.statusState = state;
    this.statusMessage = message;
    this.emit();
  }

  private setStreamStatus(state: StreamState, message: string): void {
    this.streamState = state;
    this.streamMessage = message;
    this.emit();
  }

  private clearContent(
    message = "Select a Session to inspect its resource and history.",
    preserveInquiryDrafts = false,
  ): void {
    const group = this.currentInquiryGroup();
    this.refreshingInquiryGroup =
      preserveInquiryDrafts &&
      group &&
      (this.activeInquiryGroup === group || this.refreshingInquiryGroup === group)
        ? group
        : null;
    this.activeInquiryGroup = null;
    this.selectedLabel = "No Session selected";
    this.emptyMessage = message;
    this.hasResource = false;
    this.snapshot = null;
    this.snapshotText = "";
    this.history = [];
    this.emit();
  }

  private stopRuntimeStream(): void {
    if (this.runtimeReconnectTimer !== null) {
      clearTimeout(this.runtimeReconnectTimer);
      this.runtimeReconnectTimer = null;
    }
    const old = this.runtimeSocket;
    this.runtimeSocket = null;
    if (old) {
      old.onopen = old.onmessage = old.onerror = old.onclose = null;
      old.close();
    }
    if (this.runtimeStreamState !== "stopped") {
      this.runtimeStreamState = "stopped";
      this.emit();
    }
  }

  private startRuntimeStream(retries = 0): void {
    this.stopRuntimeStream();
    if (!this.connected) return;
    const connectionId = this.connectionId;
    const token = this.token;
    const url = buildWebSocketUrl(this.serviceUrl, "runtime-events", {});
    const socket = new WebSocket(url);
    this.runtimeSocket = socket;
    let wasReady = false;
    this.runtimeStreamState = retries > 0 ? "reconnecting" : "connecting";
    this.emit();

    const isActive = () =>
      this.runtimeSocket === socket && this.connected && this.connectionId === connectionId;

    const scheduleReconnect = () => {
      if (!isActive()) return;
      this.runtimeSocket = null;
      socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null;
      socket.close();
      if (retries < 5) {
        this.runtimeStreamState = "reconnecting";
        this.emit();
        this.runtimeReconnectTimer = setTimeout(() => {
          this.runtimeReconnectTimer = null;
          if (this.connected && this.connectionId === connectionId) {
            this.startRuntimeStream(retries + 1);
          }
        }, 500 * 2 ** retries);
      } else {
        this.runtimeStreamState = "error";
        this.emit();
      }
    };

    socket.onopen = () => {
      if (isActive()) {
        socket.send(JSON.stringify({ type: "authenticate", token }));
      }
    };
    socket.onmessage = (event) => {
      if (!isActive() || !isString(event.data)) return;
      try {
        const frame: unknown = JSON.parse(event.data);
        if (!isObject(frame)) {
          this.stopRuntimeStream();
          return;
        }
        if (frame.type === "ready") {
          wasReady = true;
          retries = 0;
          this.runtimeStreamState = "live";
          this.emit();
          return;
        }
        if (frame.type === "observation" && validateRuntimeObservationItem(frame.item)) {
          const summary = frame.item.summary;
          const idx = this.sessions.findIndex((s) => s.session_id === summary.session_id);
          const previous = idx >= 0 ? this.sessions[idx] : undefined;
          const visible = this.isSessionVisibleInList(summary);
          if (visible) {
            if (idx >= 0) {
              const next = [...this.sessions];
              next[idx] = summary;
              this.sessions = next;
            } else {
              this.sessions = [...this.sessions, summary];
            }
          } else if (idx >= 0) {
            this.sessions = this.sessions.filter((s) => s.session_id !== summary.session_id);
          }
          if (
            this.snapshot &&
            this.snapshot.session_id === summary.session_id &&
            summary.metadata
          ) {
            this.snapshot = { ...this.snapshot, metadata: summary.metadata };
            this.snapshotText = JSON.stringify(this.snapshot, null, 2);
          }
          if (
            summary.session_id === this.sessionId &&
            (previous?.pending_input_count !== summary.pending_input_count ||
              previous?.execution_state !== summary.execution_state)
          ) {
            this.subscription?.scheduleResource?.();
          }
          this.syncBubbledInquiries();
          notifySessionTransition(previous, summary, {
            enabled: this.notificationsEnabled,
            onFocusSession: (targetId) => {
              const target = this.sessions.find((item) => item.session_id === targetId);
              const owner =
                target && isBackgroundSession(target)
                  ? findOwningForegroundSessionId(targetId, this.sessions)
                  : null;
              this.selectSession(owner ?? targetId);
            },
          });
          this.emit();
          return;
        }
        if (frame.type === "error" && isObject(frame.error) && isString(frame.error.code)) {
          const code = frame.error.code;
          if (code === "unauthorized") {
            const msg = isString(frame.error.message)
              ? frame.error.message
              : "WebSocket authentication required";
            this.disconnect(`Unauthorized: ${msg}`, "unauthorized");
            return;
          }
          if ((code === "unavailable" || code === "internal_error") && (wasReady || retries > 0)) {
            scheduleReconnect();
            return;
          }
        }
        // Any unexpected frame (e.g. mock non-runtime endpoint): quietly stop without looping.
        this.stopRuntimeStream();
      } catch {
        this.stopRuntimeStream();
      }
    };
    socket.onerror = () => {
      if (!isActive()) return;
      if (wasReady || retries > 0) {
        scheduleReconnect();
      } else {
        this.stopRuntimeStream();
      }
    };
    socket.onclose = () => {
      if (!isActive()) return;
      if (wasReady || retries > 0) {
        scheduleReconnect();
      } else {
        this.runtimeSocket = null;
        this.runtimeStreamState = "stopped";
        this.emit();
      }
    };
  }

  private stopStream(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    const old = this.subscription;
    this.subscription = null;
    if (old) {
      old.controller.abort();
      if (old.deadline !== null) clearTimeout(old.deadline);
      if (old.resourceTimer !== null) clearTimeout(old.resourceTimer);
      old.socket.onopen = old.socket.onmessage = old.socket.onerror = old.socket.onclose = null;
      old.socket.close();
    }
    this.ephemeral.clear();
    this.setStreamStatus("stopped", "Observation stopped. This does not stop Service execution.");
  }

  private invalidate(): ReadRequest {
    this.stopStream();
    this.generation += 1;
    this.controller?.abort();
    this.controller = new AbortController();
    return { generation: this.generation, signal: this.controller.signal, manualSnapshot: false };
  }

  private invalidateModels(): { generation: number; signal: AbortSignal } {
    this.modelGeneration += 1;
    this.modelController?.abort();
    this.modelController = new AbortController();
    return { generation: this.modelGeneration, signal: this.modelController.signal };
  }

  connect(inputToken: string, inputServiceUrl?: string): void {
    let normalizedUrl: string;
    try {
      normalizedUrl = normalizeServiceUrl(inputServiceUrl ?? this.serviceUrl);
    } catch (error) {
      this.setStatus(
        "error",
        error instanceof Error ? error.message : "Invalid Service URL.",
      );
      return;
    }
    this.stopRuntimeStream();
    this.serviceUrl = normalizedUrl;
    this.connected = true;
    this.connectionId += 1;
    this.token = inputToken;
    this.emit();
    void this.run((req) => this.loadRuntime(req));
  }

  disconnect(
    message = "Disconnected. Token and displayed data cleared.",
    state: StatusState = "disconnected",
  ): void {
    this.invalidate();
    this.invalidateModels();
    this.stopRuntimeStream();
    this.selectionVersion += 1;

    const allEntries: { attempt: WriteAttempt | null }[] = [
      ...this.creations.values(),
      ...this.inputs.values(),
      ...Array.from(this.inquiries.values()).flatMap((group) => [...group.entries.values()]),
    ];
    for (const entry of allEntries) {
      const attempt = entry.attempt;
      if (attempt?.state === "pending") {
        attempt.serial += 1;
        attempt.controller?.abort();
        attempt.state = "unknown";
        attempt.uncertain = true;
        attempt.message =
          "Result unknown after disconnect; the Service may have accepted it. Reconnect to the original target and retry the original request.";
      }
    }

    this.connected = false;
    this.connectionId += 1;
    this.token = "";
    this.sessionId = null;
    this.cancellingSessionId = null;
    this.configUpdating = false;
    this.configError = "";
    this.observation = null;
    this.sessions = [];
    this.sessionsPlaceholder = "Select a Session";
    if (this.searchTimer !== null) {
      clearTimeout(this.searchTimer);
      this.searchTimer = null;
    }
    this.sessionsFilterGeneration += 1;
    this.sessionsFilterController?.abort();
    this.sessionsFilterController = null;
    this.searchQuery = "";
    this.includeArchived = false;
    this.lifecyclePending.clear();
    this.pendingAutoTitles.clear();
    this.clearBubbledInquiries();
    this.clearContent("Connect to browse saved work.");
    this.setStatus(state, message);
  }

  selectSession(nextSession: string): void {
    this.selectionVersion += 1;
    if (this.sessionId !== nextSession) {
      this.observation = null;
      this.configError = "";
      this.clearBubbledInquiries();
    }
    this.sessionId = nextSession;
    this.syncBubbledInquiries();
    this.emit();
    void this.run((req) => {
      this.loadDetails(req);
      return Promise.resolve();
    });
  }

  refresh(): void {
    if (this.observation) this.observation.stopped = false;
    this.invalidateModels();
    this.clearBubbledInquiries();
    this.sessions = [];
    this.sessionsPlaceholder = "Refreshing Sessions";
    this.emit();
    void this.run((req) => this.loadRuntime(req), { manualSnapshot: true });
  }

  stopObservation(): void {
    this.observationState().stopped = true;
    this.stopStream();
    if (!this.hasResource) {
      this.clearContent(
        "Observation stopped before a snapshot loaded. Reconnect or Refresh to read.",
      );
    }
    this.setStatus(
      "ready",
      "Observation stopped. Displayed facts are not being updated; reconnect or Refresh to catch up.",
    );
  }

  reconnectObservation(): void {
    if (this.observation) this.observation.stopped = false;
    void this.run((req) => this.loadRuntime(req));
  }

  setCreationField(
    field: "session_id" | "title" | "prompt" | "reasoning_effort",
    value: string,
  ): void {
    if (!this.connected) return;
    const state = this.creationState();
    state[field] = value;
    this.createValidationErrors.delete(this.serviceKey());
    this.emit();
  }

  setCreationReasoning(value: string | null): void {
    if (!this.connected) return;
    const state = this.creationState();
    state.reasoning_effort = value;
    this.createValidationErrors.delete(this.serviceKey());
    this.emit();
  }

  setCreationContextWindow(tokens: number | null): void {
    if (!this.connected) return;
    const state = this.creationState();
    state.context_window_tokens = tokens;
    this.createValidationErrors.delete(this.serviceKey());
    this.emit();
  }

  startNewSession(): void {
    if (!this.connected) return;
    this.selectionVersion += 1;
    this.stopStream();
    this.observation = null;
    this.clearBubbledInquiries();
    this.ephemeral.clear();
    this.sessionId = null;
    this.hasResource = false;
    this.snapshot = null;
    this.snapshotText = "";
    this.history = [];
    this.selectedLabel = "New Session";
    this.emptyMessage = "";
    const creation = this.creationState();
    if (creation.attempt?.state === "accepted") {
      creation.attempt = null;
    }
    this.emit();
  }

  generateCreationSessionId(): void {
    if (!this.connected) return;
    const state = this.creationState();
    if (state.attempt && state.attempt.state !== "accepted") return;
    state.session_id = crypto.randomUUID();
    this.createValidationErrors.delete(this.serviceKey());
    this.emit();
  }

  private reconcileCreationReasoning(state: CreationDraftState): void {
    const selected = state.modelResources.find((item) => item.name === state.model);
    if (!selected) {
      state.reasoning_effort = null;
      state.context_window_tokens = null;
      return;
    }
    if (selected.reasoning_efforts !== undefined && selected.reasoning_efforts.length > 0) {
      if (
        state.reasoning_effort === null ||
        state.reasoning_effort === "null" ||
        !selected.reasoning_efforts.includes(state.reasoning_effort)
      ) {
        state.reasoning_effort = getDefaultReasoningEffort(selected.reasoning_efforts);
      }
    } else {
      state.reasoning_effort = null;
    }
    if (selected.max_context_window_tokens !== undefined) {
      const options = getContextWindowOptions(selected.max_context_window_tokens);
      if (
        state.context_window_tokens === null ||
        !options.includes(state.context_window_tokens)
      ) {
        state.context_window_tokens = getDefaultContextWindow(
          selected.max_context_window_tokens,
        );
      }
    } else {
      state.context_window_tokens = null;
    }
  }

  setCreationModel(modelName: string): void {
    if (!this.connected) return;
    const state = this.creationState();
    state.model = modelName;
    this.reconcileCreationReasoning(state);
    this.createValidationErrors.delete(this.serviceKey());
    this.emit();
  }

  private buildCreationBody(
    state: CreationDraftState,
    options: { allowAutoSessionId: boolean },
  ): string | null {
    if (!this.connected) return null;
    if (
      (state.attempt && state.attempt.state !== "accepted") ||
      !state.model ||
      !state.models.includes(state.model)
    ) {
      return null;
    }
    const sessionId =
      options.allowAutoSessionId && !state.session_id.trim()
        ? crypto.randomUUID()
        : state.session_id;
    if (!sessionId.trim()) {
      this.createValidationErrors.set(this.serviceKey(), "Session ID must be nonblank.");
      this.emit();
      return null;
    }
    const payload: Record<string, unknown> = {
      session_id: sessionId,
      model: state.model,
    };
    if (state.title.trim()) {
      payload.metadata = { title: state.title.trim() };
    }
    if (state.reasoning_effort !== null) {
      payload.reasoning_effort =
        state.reasoning_effort === "null" ? null : state.reasoning_effort;
    }
    if (state.context_window_tokens !== null) {
      payload.context_window_tokens = state.context_window_tokens;
    }
    return JSON.stringify(payload);
  }

  submitCreation(): void {
    if (!this.connected) return;
    const state = this.creationState();
    const body = this.buildCreationBody(state, { allowAutoSessionId: false });
    if (body === null) return;
    this.createValidationErrors.delete(this.serviceKey());
    state.attempt = this.createAttempt("create", {}, body);
    void this.submit(state, state.attempt);
  }

  submitCreationWithPrompt(): void {
    if (!this.connected) return;
    const state = this.creationState();
    const prompt = state.prompt;
    const attachments = [...state.attachments];
    if (!prompt.trim() && attachments.length === 0) return;
    const body = this.buildCreationBody(state, { allowAutoSessionId: true });
    if (body === null) return;
    this.createValidationErrors.delete(this.serviceKey());
    const attempt = this.createAttempt("create", {}, body);
    this.pendingFirstMessages.set(attempt, { prompt, attachments });
    state.attempt = attempt;
    void this.submit(state, attempt);
  }

  addCreationAttachments(items: DraftAttachment[]): void {
    if (!this.connected || items.length === 0) return;
    const state = this.creationState();
    state.attachments = [...state.attachments, ...items];
    this.emit();
  }

  removeCreationAttachment(id: string): void {
    if (!this.connected) return;
    const state = this.creationState();
    state.attachments = state.attachments.filter((item) => item.id !== id);
    this.emit();
  }

  setInputDraft(value: string): void {
    if (!this.connected || this.sessionId === null) return;
    this.inputState(this.sessionId).draft = value;
    this.emit();
  }

  addInputAttachments(items: DraftAttachment[]): void {
    if (!this.connected || this.sessionId === null || items.length === 0) return;
    const state = this.inputState(this.sessionId);
    state.attachments = [...state.attachments, ...items];
    this.emit();
  }

  removeInputAttachment(id: string): void {
    if (!this.connected || this.sessionId === null) return;
    const state = this.inputState(this.sessionId);
    state.attachments = state.attachments.filter((item) => item.id !== id);
    this.emit();
  }

  async toggleNotifications(): Promise<void> {
    if (this.notificationsEnabled) {
      this.notificationsEnabled = false;
      this.notificationPermission = getNotificationPermission();
      this.emit();
      return;
    }
    const permission = await requestNotificationPermission();
    this.notificationPermission = permission;
    this.notificationsEnabled = permission === "granted";
    this.emit();
  }

  submitNewInput(operation: "send" | "resume"): void {
    if (!this.connected || this.sessionId === null) return;
    const state = this.inputState(this.sessionId);
    if (state.attempt && state.attempt.state !== "accepted") return;
    const payload: Record<string, unknown> = { input_id: crypto.randomUUID() };
    if (operation === "send") {
      payload.content = state.draft;
      if (state.attachments.length > 0) {
        payload.content_blocks = state.attachments.map((item) => item.block);
      }
    }
    state.attempt = this.createAttempt(
      operation,
      { session: this.sessionId },
      JSON.stringify(payload),
    );
    state.warning = false;
    void this.submit(state, state.attempt);
  }

  private draftForWritePrefix(prefix: "create" | "input"): CreationDraftState | InputDraftState | null {
    if (!this.connected) return null;
    if (prefix === "create") return this.creationState();
    return this.sessionId !== null ? this.inputState(this.sessionId) : null;
  }

  retryWrite(prefix: "create" | "input"): void {
    if (!this.connected) return;
    const state = this.draftForWritePrefix(prefix);
    if (state?.attempt && (state.attempt.state === "unknown" || state.attempt.state === "rejected")) {
      void this.submit(state, state.attempt);
    }
  }

  cancelActiveSession(reason?: string): void {
    if (!this.connected || this.sessionId === null) return;
    const targetSessionId = this.sessionId;
    if (this.cancellingSessionId === targetSessionId) return;
    const serviceUrl = this.serviceUrl;
    const token = this.token;
    const connectionId = this.connectionId;
    this.cancellingSessionId = targetSessionId;
    this.emit();

    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 20000);
    const descriptor = makeWriteDescriptor(
      "cancel",
      { session: targetSessionId },
      JSON.stringify(reason ? { reason } : {}),
    );
    void (async () => {
      try {
        const response = await sendWriteRequest(serviceUrl, descriptor, token, controller.signal);
        await response.json().catch(() => null);
        if (this.connectionId !== connectionId) return;
        if (response.status === 401) {
          this.disconnect("Unauthorized: check your service token.", "unauthorized");
          return;
        }
        if (this.sessionId === targetSessionId) {
          this.ephemeral.clear();
        }
      } catch {
        // Keep UI responsive; live stream / refresh reconciles final state.
      } finally {
        clearTimeout(deadline);
        if (this.cancellingSessionId === targetSessionId) {
          this.cancellingSessionId = null;
          this.emit();
        }
      }
    })();
  }

  editWrite(prefix: "create" | "input"): void {
    const state = this.draftForWritePrefix(prefix);
    if (!state?.attempt || (state.attempt.state !== "unknown" && state.attempt.state !== "rejected")) {
      return;
    }
    if (
      state.attempt.uncertain &&
      !window.confirm(
        "The original request may already be accepted. Editing discards its retry identity; a new request can duplicate work. Continue?",
      )
    ) {
      return;
    }
    if ("warning" in state) {
      state.warning = state.attempt.uncertain;
    }
    state.attempt = null;
    this.emit();
  }

  setInquiryDraft(callId: string, draft: string, targetSessionId?: string): void {
    const entry = this.inquiryGroupFor(targetSessionId)?.entries.get(callId);
    if (!entry) return;
    entry.draft = draft;
    entry.error = "";
    this.emit();
  }

  setInquiryMode(callId: string, mode: "text" | "json", targetSessionId?: string): void {
    const entry = this.inquiryGroupFor(targetSessionId)?.entries.get(callId);
    if (!entry) return;
    entry.mode = mode;
    entry.error = "";
    this.emit();
  }

  setInquiryBoolean(callId: string, value: boolean, targetSessionId?: string): void {
    const entry = this.inquiryGroupFor(targetSessionId)?.entries.get(callId);
    if (!entry) return;
    entry.mode = "json";
    entry.draft = String(value);
    entry.error = "";
    this.emit();
  }

  submitInquiryBoolean(callId: string, value: boolean, targetSessionId?: string): void {
    this.setInquiryBoolean(callId, value, targetSessionId);
    this.submitInquiryAnswer(callId, targetSessionId);
  }

  submitInquiryValue(callId: string, value: unknown, targetSessionId?: string): void {
    const entry = this.inquiryGroupFor(targetSessionId)?.entries.get(callId);
    if (!entry) return;
    entry.mode = "json";
    entry.draft = JSON.stringify(value);
    entry.error = "";
    this.emit();
    this.submitInquiryAnswer(callId, targetSessionId);
  }

  submitInquiryAnswer(callId: string, targetSessionId?: string): void {
    const isBubbled = targetSessionId !== undefined && targetSessionId !== this.sessionId;
    const group = this.inquiryGroupFor(targetSessionId);
    const entry = group?.entries.get(callId);
    if (
      !group ||
      !entry ||
      (!isBubbled && this.activeInquiryGroup !== group) ||
      (isBubbled && !this.bubbledSessions.has(targetSessionId)) ||
      !entry.available ||
      group.closed.has(callId) ||
      entry.attempt
    ) {
      return;
    }
    try {
      const value: unknown = entry.mode === "text" ? entry.draft : JSON.parse(entry.draft);
      validateFiniteExactJson(value);
      entry.attempt = this.createAttempt(
        "answer",
        { ...entry.parameters },
        JSON.stringify({ outcome: "succeeded", result: { answer: value } }),
      );
      entry.error = "";
      void this.submit(entry, entry.attempt);
    } catch (error) {
      entry.error = `Invalid JSON answer: ${error instanceof Error ? error.message : String(error)}`;
      this.emit();
    }
  }

  retryInquiryAnswer(callId: string, targetSessionId?: string): void {
    const entry = this.inquiryGroupFor(targetSessionId)?.entries.get(callId);
    if (
      this.connected &&
      entry?.attempt &&
      (entry.attempt.state === "unknown" || entry.attempt.state === "rejected")
    ) {
      void this.submit(entry, entry.attempt);
    }
  }

  editInquiryAnswer(callId: string, targetSessionId?: string): void {
    const group = this.inquiryGroupFor(targetSessionId);
    const entry = group?.entries.get(callId);
    if (
      !group ||
      !entry ||
      entry.attempt?.state !== "rejected" ||
      entry.attempt.uncertain ||
      !entry.available ||
      group.closed.has(callId)
    ) {
      return;
    }
    entry.attempt = null;
    this.emit();
  }

  private createAttempt(
    operation: WriteOperation,
    parameters: Record<string, string>,
    body: string,
  ): WriteAttempt {
    return {
      serviceUrl: this.serviceUrl,
      request: makeWriteDescriptor(operation, parameters, body),
      state: "pending",
      uncertain: false,
      message: "",
      serial: 0,
      controller: null,
    };
  }

  private async submit(
    entry: { attempt: WriteAttempt | null; draft?: string },
    pending: WriteAttempt,
  ): Promise<void> {
    if (!this.connected || pending.serviceUrl !== this.serviceUrl) {
      return;
    }
    const serial = ++pending.serial;
    const selectedAtStart = this.selectionVersion;
    const { operation, parameters, body } = pending.request;
    const payload = JSON.parse(body) as JsonObject;
    pending.state = "pending";
    pending.message =
      (pending.uncertain ? "Result unknown from an earlier attempt. Retrying…" : "Submitting…") +
      " Switching or disconnecting does not cancel Service admission.";
    pending.controller = new AbortController();
    const deadline = setTimeout(() => pending.controller?.abort(), 20000);
    this.emit();

    let createdResource: SessionResource | null = null;
    try {
      const response = await sendWriteRequest(
        pending.serviceUrl,
        pending.request,
        this.token,
        pending.controller.signal,
      );
      const value: unknown = await response.json();
      if (serial !== pending.serial) return;
      if (!response.ok) {
        const errObj = isObject(value) && isObject(value.error) ? value.error : null;
        const structured = Boolean(errObj && isString(errObj.code) && isString(errObj.message));
        if (response.status >= 400 && response.status < 500 && structured && errObj) {
          pending.state = "rejected";
          const code = errObj.code as string;
          const msg = errObj.message as string;
          pending.message = pending.uncertain
            ? `Result unknown from an earlier attempt. Latest attempt rejected (${code}): ${msg}. Original admission remains uncertain; retry the original request or confirm duplication risk before editing.`
            : `Rejected (${code}): ${msg}. Original request retained; no success assumed.`;
        } else {
          throw new Error(
            structured && errObj
              ? `${errObj.code as string}: ${errObj.message as string}`
              : `HTTP ${response.status}`,
          );
        }
      } else {
        const valid =
          operation === "create"
            ? validateSessionResource(value) && value.session_id === payload.session_id
            : isObject(value) &&
              value.session_id === parameters.session &&
              (operation === "answer"
                ? isNonBlank(value.event_id)
                : value.event_id === payload.input_id) &&
              typeof value.created === "boolean";
        if (!valid) {
          throw new Error("Invalid response: receipt or Session identity does not match the request");
        }
        pending.state = "accepted";
        pending.uncertain = false;
        if (operation === "create") {
          pending.message = "Session created.";
          createdResource = value as SessionResource;
          if ("prompt" in entry && typeof entry.prompt === "string") {
            entry.prompt = "";
          }
        } else {
          const receipt = value as { created: boolean; event_id: string };
          pending.message = `${operation === "answer" ? "Answer" : "Input"} accepted (${
            receipt.created ? "new admission" : "already admitted"
          }). This is not ${
            operation === "answer" ? "approval permission or " : ""
          }execution completion. Event ID: ${receipt.event_id}`;
        }
        if (operation === "send" && "draft" in entry) {
          entry.draft = "";
          if ("attachments" in entry && Array.isArray(entry.attachments)) {
            entry.attachments = [];
          }
        }
        if (operation === "create" && "prompt" in entry) {
          entry.prompt = "";
          if ("attachments" in entry && Array.isArray(entry.attachments)) {
            entry.attachments = [];
          }
        }
      }
    } catch (error) {
      if (serial !== pending.serial) return;
      pending.state = "unknown";
      pending.uncertain = true;
      const reason =
        error instanceof DOMException && error.name === "AbortError"
          ? "Request timed out."
          : error instanceof Error
            ? error.message
            : String(error);
      pending.message = `Result unknown; the Service may have accepted this request. ${reason} Retry the original request, not a new identity.`;
    } finally {
      clearTimeout(deadline);
      this.emit();
    }

    // Reads and writes have separate lifetimes. Never select or refresh a newer target.
    if (
      pending.state !== "accepted" ||
      selectedAtStart !== this.selectionVersion ||
      !this.connected
    ) {
      return;
    }
    if (operation === "answer" && parameters.session && parameters.session !== this.sessionId) {
      if (this.bubbledSessions.has(parameters.session)) {
        void this.fetchBubbledSession(parameters.session);
      }
      return;
    }
    if (operation !== "create" && this.sessionId !== parameters.session) {
      return;
    }
    if (operation === "create") {
      const createdId = payload.session_id as string;
      const firstMessage = this.pendingFirstMessages.get(pending);
      this.pendingFirstMessages.delete(pending);
      this.sessionId = createdId;
      this.selectionVersion += 1;
      if (createdResource) {
        this.snapshot = createdResource;
        this.snapshotText = JSON.stringify(createdResource, null, 2);
        this.hasResource = true;
        this.history = [];
        this.selectedLabel = createdId;
        this.emptyMessage = "";
      }
      if (!this.sessions.some((item) => item.session_id === createdId)) {
        this.sessions = [
          {
            session_id: createdId,
            model: createdResource?.config.model.name ?? (payload.model as string | undefined),
            metadata: createdResource?.metadata,
          },
          ...this.sessions,
        ];
      }
      this.emit();
      if (firstMessage) {
        if (!getSessionTitle(createdResource?.metadata) && firstMessage.prompt.trim()) {
          const derived = deriveSessionTitle(firstMessage.prompt);
          if (derived) {
            this.pendingAutoTitles.set(createdId, derived);
          }
        }
        const targetInput = this.inputState(createdId);
        targetInput.draft = firstMessage.prompt;
        targetInput.attachments = [...firstMessage.attachments];
        this.submitNewInput("send");
      }
    }
    if (operation === "send" && parameters.session) {
      const pendingTitle = this.pendingAutoTitles.get(parameters.session);
      if (pendingTitle) {
        this.pendingAutoTitles.delete(parameters.session);
        const currentSummary = this.sessions.find((s) => s.session_id === parameters.session);
        const alreadyTitled = Boolean(
          getSessionTitle(
            this.snapshot?.session_id === parameters.session
              ? this.snapshot.metadata
              : currentSummary?.metadata,
          ),
        );
        if (!alreadyTitled) {
          await this.renameSession(parameters.session, pendingTitle);
        }
      }
    }
    await this.run((req) => this.loadRuntime(req), {
      preserveInquiryDrafts: operation !== "create",
    });
  }

  private async run(
    load: (request: ReadRequest) => Promise<void>,
    { manualSnapshot = false, preserveInquiryDrafts = false } = {},
  ): Promise<void> {
    const request = this.invalidate();
    request.manualSnapshot = manualSnapshot;
    this.clearContent("Loading…", preserveInquiryDrafts);
    this.setStatus("loading", "Loading…");
    try {
      await load(request);
    } catch (error) {
      if (
        request.generation !== this.generation ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        return;
      }
      this.controller?.abort();
      if (error instanceof ReadError && error.state === "unauthorized") {
        this.disconnect(error.message, "unauthorized");
      } else {
        this.clearContent("No data displayed. Refresh to retry.");
        this.setStatus(
          error instanceof ReadError ? error.state : "error",
          error instanceof Error ? error.message : String(error),
        );
      }
    }
  }

  private async loadRuntime(request: ReadRequest): Promise<void> {
    if (
      this.connected &&
      this.runtimeSocket === null &&
      this.runtimeReconnectTimer === null
    ) {
      this.startRuntimeStream();
    }
    await Promise.all([this.loadSessions(request), this.loadModels()]);
  }

  private async loadModels(): Promise<void> {
    if (!this.connected) return;
    const request = this.invalidateModels();
    const state = this.creationState();
    state.models = [];
    state.modelResources = [];
    state.modelMessage = "Loading models…";
    this.emit();
    try {
      const values = await readResource(
        this.serviceUrl,
        "models",
        {},
        this.token,
        validateModels,
        request.signal,
      );
      if (request.generation !== this.modelGeneration) return;
      state.modelResources = values;
      state.models = values.map((item) => item.name);
      if (state.model === null || !state.models.includes(state.model)) {
        state.model = state.models[0] ?? null;
      }
      this.reconcileCreationReasoning(state);
      state.modelMessage = values.length
        ? "Select an advertised model."
        : "No models available. Session creation is unavailable.";
    } catch (error) {
      if (
        request.generation !== this.modelGeneration ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        return;
      }
      const msg = error instanceof Error ? error.message : String(error);
      state.modelMessage = `Model discovery failed: ${msg}`;
      if (error instanceof ReadError && error.state === "unauthorized") {
        this.disconnect(msg, "unauthorized");
        return;
      }
    }
    this.emit();
  }

  private isSessionVisibleInList(summary: SessionSummary): boolean {
    if (!this.includeArchived && isArchivedSession(summary)) {
      return false;
    }
    if (this.searchQuery.trim() && !matchesSessionQuery(summary, this.searchQuery)) {
      return false;
    }
    return true;
  }

  private sessionQueryParams(): Record<string, string> {
    const params: Record<string, string> = {};
    if (this.includeArchived) {
      params.include_archived = "true";
    }
    if (this.searchQuery.trim()) {
      params.query = this.searchQuery.trim();
    }
    return params;
  }

  setSearchQuery(query: string): void {
    if (!this.connected) return;
    if (this.searchQuery === query) return;
    this.searchQuery = query;
    this.emit();
    if (this.searchTimer !== null) {
      clearTimeout(this.searchTimer);
    }
    this.searchTimer = setTimeout(() => {
      this.searchTimer = null;
      void this.reloadSessionsList();
    }, 120);
  }

  setIncludeArchived(include: boolean): void {
    if (!this.connected) return;
    if (this.includeArchived === include) return;
    this.includeArchived = include;
    this.emit();
    if (this.searchTimer !== null) {
      clearTimeout(this.searchTimer);
      this.searchTimer = null;
    }
    void this.reloadSessionsList();
  }

  private async reloadSessionsList(): Promise<void> {
    if (!this.connected) return;
    this.sessionsFilterGeneration += 1;
    const gen = this.sessionsFilterGeneration;
    const connectionId = this.connectionId;
    this.sessionsFilterController?.abort();
    const controller = new AbortController();
    this.sessionsFilterController = controller;
    try {
      const values = await readResource(
        this.serviceUrl,
        "sessions",
        this.sessionQueryParams(),
        this.token,
        validateSessions,
        controller.signal,
      );
      if (
        !this.connected ||
        this.connectionId !== connectionId ||
        gen !== this.sessionsFilterGeneration
      ) {
        return;
      }
      this.sessions = values;
      this.syncBubbledInquiries();
      this.emit();
    } catch (error) {
      if (
        !this.connected ||
        this.connectionId !== connectionId ||
        gen !== this.sessionsFilterGeneration ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        return;
      }
      if (error instanceof ReadError && error.state === "unauthorized") {
        this.disconnect(error.message, "unauthorized");
      }
    } finally {
      if (this.sessionsFilterController === controller) {
        this.sessionsFilterController = null;
      }
    }
  }

  async renameSession(sessionId: string, title: string): Promise<boolean> {
    const trimmed = title.trim();
    if (!trimmed) return false;
    return this.mutateSessionLifecycle(
      sessionId,
      "rename",
      JSON.stringify({ title: trimmed }),
    );
  }

  async archiveSession(sessionId: string): Promise<boolean> {
    return this.mutateSessionLifecycle(sessionId, "archive", JSON.stringify({}));
  }

  async unarchiveSession(sessionId: string): Promise<boolean> {
    return this.mutateSessionLifecycle(sessionId, "unarchive", JSON.stringify({}));
  }

  async updatePendingInput(
    sessionId: string,
    eventId: string,
    content: string,
  ): Promise<{ ok: boolean; error?: string }> {
    const trimmed = content.trim();
    if (!trimmed) return { ok: false, error: "Message content cannot be empty." };
    return this.mutatePendingInput(
      sessionId,
      eventId,
      "update_pending_input",
      JSON.stringify({ content: trimmed }),
    );
  }

  async deletePendingInput(
    sessionId: string,
    eventId: string,
  ): Promise<{ ok: boolean; error?: string }> {
    return this.mutatePendingInput(sessionId, eventId, "delete_pending_input", "");
  }

  async updateSessionBinding(
    sessionId: string,
    extensionConfig: Record<string, JsonObject>,
  ): Promise<{ ok: boolean; error?: string }> {
    if (!this.connected) return { ok: false, error: "Not connected to a Runtime." };
    const connectionId = this.connectionId;
    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 15000);
    const descriptor = makeWriteDescriptor(
      "update_binding",
      { session: sessionId },
      JSON.stringify({ extension_config: extensionConfig, event_id: crypto.randomUUID() }),
    );
    try {
      const response = await sendWriteRequest(
        this.serviceUrl,
        descriptor,
        this.token,
        controller.signal,
      );
      const value: unknown = await response.json().catch(() => null);
      if (this.connectionId !== connectionId || !this.connected) {
        return { ok: false, error: "Connection changed." };
      }
      if (response.status === 401) {
        this.disconnect("Unauthorized: check your service token.", "unauthorized");
        return { ok: false, error: "Unauthorized." };
      }
      if (response.ok) {
        void this.run((req) => this.loadRuntime(req));
        return { ok: true };
      }
      if (
        isObject(value) &&
        isObject(value.error) &&
        typeof value.error.message === "string"
      ) {
        return { ok: false, error: value.error.message };
      }
      return { ok: false, error: `Request failed (HTTP ${response.status}).` };
    } catch (error) {
      return { ok: false, error: error instanceof Error ? error.message : String(error) };
    } finally {
      clearTimeout(deadline);
    }
  }

  private async mutatePendingInput(
    sessionId: string,
    eventId: string,
    operation: "update_pending_input" | "delete_pending_input",
    body: string,
  ): Promise<{ ok: boolean; error?: string }> {
    if (!this.connected) return { ok: false, error: "Not connected to a Runtime." };
    const connectionId = this.connectionId;
    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 15000);
    const descriptor = makeWriteDescriptor(
      operation,
      { session: sessionId, event: eventId },
      body,
    );
    try {
      const response = await sendWriteRequest(
        this.serviceUrl,
        descriptor,
        this.token,
        controller.signal,
      );
      const value: unknown = await response.json().catch(() => null);
      if (this.connectionId !== connectionId || !this.connected) {
        return { ok: false, error: "Connection changed." };
      }
      if (response.status === 401) {
        this.disconnect("Unauthorized: check your service token.", "unauthorized");
        return { ok: false, error: "Unauthorized." };
      }
      if (response.ok) {
        void this.run((req) => this.loadRuntime(req));
        return { ok: true };
      }
      void this.run((req) => this.loadRuntime(req));
      if (
        isObject(value) &&
        isObject(value.error) &&
        typeof value.error.message === "string"
      ) {
        return { ok: false, error: value.error.message };
      }
      return { ok: false, error: `Request failed (HTTP ${response.status}).` };
    } catch (error) {
      return { ok: false, error: error instanceof Error ? error.message : String(error) };
    } finally {
      clearTimeout(deadline);
    }
  }

  async listExtensions(signal: AbortSignal) {
    if (!this.connected) return [];
    return fetchExtensionsList(this.serviceUrl, this.token, signal);
  }

  async updateExtension(
    extensionId: string,
    payload: { enabled?: boolean; config?: import("../api/types").JsonObject },
    signal: AbortSignal,
  ) {
    if (!this.connected) {
      throw new Error("Not connected to a Runtime.");
    }
    return updateExtensionConfig(this.serviceUrl, this.token, extensionId, payload, signal);
  }

  async invokeExtensionAction(
    extensionId: string,
    action: string,
    args: import("../api/types").JsonObject,
    signal: AbortSignal,
  ) {
    if (!this.connected) {
      throw new Error("Not connected to a Runtime.");
    }
    return invokeExtensionActionRequest(
      this.serviceUrl,
      this.token,
      extensionId,
      action,
      args,
      signal,
    );
  }

  async updateSessionConfig(
    sessionId: string,
    patch: {
      model?: string;
      reasoning_effort?: string | null;
      context_window_tokens?: number | null;
      max_operations_per_run?: number;
    },
  ): Promise<boolean> {
    if (!this.connected || this.configUpdating) return false;
    const serviceUrl = this.serviceUrl;
    const token = this.token;
    const connectionId = this.connectionId;
    this.configUpdating = true;
    this.configError = "";
    this.emit();

    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 20000);
    const descriptor = makeWriteDescriptor(
      "update_config",
      { session: sessionId },
      JSON.stringify(patch),
    );
    try {
      const response = await sendWriteRequest(serviceUrl, descriptor, token, controller.signal);
      const value: unknown = await response.json().catch(() => null);
      if (this.connectionId !== connectionId || !this.connected) return false;
      if (response.status === 401) {
        this.disconnect("Unauthorized: check your service token.", "unauthorized");
        return false;
      }
      if (!response.ok || !validateSessionResource(value) || value.session_id !== sessionId) {
        const errObj = isObject(value) && isObject(value.error) ? value.error : null;
        this.configError =
          errObj && typeof errObj.message === "string"
            ? errObj.message
            : `Config update failed (HTTP ${response.status})`;
        return false;
      }
      if (this.sessionId === sessionId) {
        this.snapshot = value;
        this.snapshotText = JSON.stringify(value, null, 2);
      }
      this.sessions = this.sessions.map((item) =>
        item.session_id === sessionId ? { ...item, model: value.config.model.name } : item,
      );
      return true;
    } catch (error) {
      if (this.connectionId === connectionId && this.connected) {
        this.configError =
          error instanceof Error ? error.message : "Config update failed due to network error";
      }
      return false;
    } finally {
      clearTimeout(deadline);
      this.configUpdating = false;
      this.emit();
    }
  }

  async forkSession(
    sessionId: string,
    options?: { upToSequence?: number; title?: string },
  ): Promise<string | null> {
    if (!this.connected || this.lifecyclePending.has(sessionId)) return null;
    const serviceUrl = this.serviceUrl;
    const token = this.token;
    const connectionId = this.connectionId;
    this.lifecyclePending.add(sessionId);
    this.emit();

    const payload: Record<string, unknown> = {
      request_id: crypto.randomUUID(),
    };
    if (options?.upToSequence !== undefined) {
      payload.up_to_sequence = options.upToSequence;
    }
    if (options?.title?.trim()) {
      payload.metadata = { title: options.title.trim() };
    }

    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 20000);
    const descriptor = makeWriteDescriptor(
      "fork",
      { session: sessionId },
      JSON.stringify(payload),
    );
    try {
      const response = await sendWriteRequest(serviceUrl, descriptor, token, controller.signal);
      const value: unknown = await response.json().catch(() => null);
      if (this.connectionId !== connectionId || !this.connected) return null;
      if (response.status === 401) {
        this.disconnect("Unauthorized: check your service token.", "unauthorized");
        return null;
      }
      if (!response.ok || !isObject(value) || typeof value.session_id !== "string") {
        const errObj = isObject(value) && isObject(value.error) ? value.error : null;
        const msg =
          errObj && typeof errObj.message === "string"
            ? errObj.message
            : `Fork failed (HTTP ${response.status})`;
        this.setStatus("error", msg);
        return null;
      }
      const forkedId = value.session_id;
      await this.reloadSessionsList();
      if (this.connectionId === connectionId && this.connected) {
        this.selectSession(forkedId);
      }
      return forkedId;
    } catch {
      return null;
    } finally {
      clearTimeout(deadline);
      this.lifecyclePending.delete(sessionId);
      this.emit();
    }
  }

  private async mutateSessionLifecycle(
    sessionId: string,
    operation: "rename" | "archive" | "unarchive",
    body: string,
  ): Promise<boolean> {
    if (!this.connected || this.lifecyclePending.has(sessionId)) return false;
    const serviceUrl = this.serviceUrl;
    const token = this.token;
    const connectionId = this.connectionId;
    this.lifecyclePending.add(sessionId);
    this.emit();

    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 20000);
    const descriptor = makeWriteDescriptor(operation, { session: sessionId }, body);
    try {
      const response = await sendWriteRequest(serviceUrl, descriptor, token, controller.signal);
      const value: unknown = await response.json().catch(() => null);
      if (this.connectionId !== connectionId || !this.connected) return false;
      if (response.status === 401) {
        this.disconnect("Unauthorized: check your service token.", "unauthorized");
        return false;
      }
      if (!response.ok || !isObject(value) || value.session_id !== sessionId) {
        return false;
      }
      const summary = value as unknown as SessionSummary;
      if (this.snapshot && this.snapshot.session_id === sessionId && summary.metadata) {
        this.snapshot = { ...this.snapshot, metadata: summary.metadata };
        this.snapshotText = JSON.stringify(this.snapshot, null, 2);
      }
      const idx = this.sessions.findIndex((item) => item.session_id === sessionId);
      if (this.isSessionVisibleInList(summary)) {
        if (idx >= 0) {
          const next = [...this.sessions];
          next[idx] = summary;
          this.sessions = next;
        } else {
          this.sessions = [summary, ...this.sessions];
        }
      } else if (idx >= 0) {
        this.sessions = this.sessions.filter((item) => item.session_id !== sessionId);
      }
      this.syncBubbledInquiries();
      this.emit();
      return true;
    } catch {
      return false;
    } finally {
      clearTimeout(deadline);
      this.lifecyclePending.delete(sessionId);
      this.emit();
    }
  }

  private async loadSessions(request: ReadRequest): Promise<void> {
    if (!this.connected) return;
    const values = await readResource(
      this.serviceUrl,
      "sessions",
      this.sessionQueryParams(),
      this.token,
      validateSessions,
      request.signal,
    );
    if (request.generation !== this.generation) return;
    const ids = values.map((item) => item.session_id);
    if (
      this.sessionId !== null &&
      !ids.includes(this.sessionId) &&
      !this.searchQuery.trim() &&
      !this.includeArchived
    ) {
      this.sessionId = null;
      this.observation = null;
    }
    this.sessions = values;
    this.sessionsPlaceholder = "Select a Session";
    this.syncBubbledInquiries();
    this.emit();
    if (this.sessionId !== null) {
      this.loadDetails(request);
    } else {
      this.clearContent(
        ids.length
          ? "Select a Session to inspect its resource and history."
          : "No saved Sessions in this Runtime.",
      );
      this.setStatus(
        ids.length ? "ready" : "empty",
        ids.length
          ? `${ids.length} saved Sessions. Select one to inspect.`
          : "No saved Sessions in this Runtime.",
      );
    }
  }

  private updateHistoryAndSideEffects(events: HistoryItem[]): void {
    const group = this.currentInquiryGroup();
    for (const item of events) {
      const toolFields = eventFields(item.event, "ToolResultEvent");
      if (toolFields?.session_id === this.sessionId && isNonBlank(toolFields.call_id)) {
        if (group && (toolFields.outcome === "succeeded" || toolFields.outcome === "failed")) {
          group.closed.add(toolFields.call_id);
        }
        this.ephemeral.delete(toolFields.call_id);
      }
      const modelFields = eventFields(item.event, "ModelResultEvent");
      if (modelFields?.session_id === this.sessionId && isNonBlank(modelFields.call_id)) {
        this.ephemeral.delete(modelFields.call_id);
      }
      const cancelFields = eventFields(item.event, "TurnCancelledEvent");
      if (cancelFields?.session_id === this.sessionId) {
        this.ephemeral.clear();
      }
    }
    this.history = [...events];
    this.emit();
  }

  private syncInquiryGroupFromSnapshot(
    sessionId: string,
    snapshot: SessionResource,
  ): InquiryGroupState | null {
    const group = this.inquiryGroupFor(sessionId);
    if (!group || snapshot.session_id !== sessionId) return null;
    if (snapshot.version < group.version) {
      return group;
    }
    group.version = snapshot.version;
    for (const entry of group.entries.values()) entry.available = false;
    let unsupported = 0;
    const callsById = new Map(snapshot.calls.map((c) => [c.call_id, c]));
    const seen = new Set<string>();
    const duplicates = new Set<string>();
    for (const value of snapshot.calls) {
      if (seen.has(value.call_id)) duplicates.add(value.call_id);
      seen.add(value.call_id);
    }
    for (const value of snapshot.calls) {
      let fact = null;
      try {
        fact = duplicates.has(value.call_id) ? null : extractInquiryFact(value, sessionId);
        if (fact?.origin) {
          const parent = callsById.get(fact.origin.call_id);
          const source = parent
            ? eventFields(
                parent.request,
                parent.kind === "model" ? "ModelCallRequestEvent" : "ToolCallRequestEvent",
              )
            : null;
          if (
            !parent ||
            duplicates.has(parent.call_id) ||
            (parent.kind !== "model" && parent.kind !== "tool") ||
            source?.session_id !== sessionId ||
            source.call_id !== parent.call_id
          ) {
            fact = null;
          }
        }
      } catch {
        fact = null;
      }
      if (!fact) {
        const rec = isObject(value.request.record) ? value.request.record : null;
        const fields = rec && isObject(rec.fields) ? rec.fields : null;
        if (fields?.name === "inquire") unsupported += 1;
        continue;
      }
      let entry = group.entries.get(value.call_id);
      if (!entry) {
        entry = {
          parameters: Object.freeze({
            session: sessionId,
            call: value.call_id,
          }),
          fact,
          request: value.request,
          start: value.start,
          available: true,
          draft: "",
          mode: "text",
          attempt: null,
          error: "",
        };
        group.entries.set(value.call_id, entry);
      }
      if (!sameJSON(entry.request, value.request) || !sameJSON(entry.start, value.start)) {
        unsupported += 1;
        continue;
      }
      entry.available = true;
    }
    group.notice = unsupported
      ? `${unsupported} inquiry fact(s) are completed, unsupported or inconsistent; no new answer form is inferred. Inspect the original Session resource and history.`
      : "Only recognized, started inquiry Calls can receive a new answer.";
    return group;
  }

  private updateInquiries(snapshot: SessionResource): void {
    if (snapshot.session_id !== this.sessionId) return;
    const group = this.syncInquiryGroupFromSnapshot(this.sessionId, snapshot);
    if (!group) return;
    this.activeInquiryGroup = group;
    this.refreshingInquiryGroup = null;
    this.emit();
  }

  private renderDetails(snapshot: SessionResource, events: HistoryItem[], identity: string): void {
    this.selectedLabel = identity;
    this.emptyMessage = "";
    this.snapshot = snapshot;
    this.snapshotText = JSON.stringify(snapshot, null, 2);
    this.hasResource = true;
    this.syncBubbledInquiries();
    this.updateInquiries(snapshot);
    this.updateHistoryAndSideEffects(events);
  }

  private retainHistory(state: ObservationState, events: HistoryItem[]): void {
    if (
      events.length < state.events.length ||
      state.events.some((item, index) => !sameJSON(item, events[index]))
    ) {
      throw new ReadError("invalid-response", "History conflicts with previously observed facts.");
    }
    state.events = events;
  }

  private async loadSnapshot(
    request: ReadRequest,
    state: ObservationState,
    streamError: ReadError | null = null,
  ): Promise<void> {
    if (state.session === null) return;
    const parameters = { session: state.session };
    try {
      const [snapshot, events] = await Promise.all([
        readResource(
          this.serviceUrl,
          "session",
          parameters,
          this.token,
          validateSessionResource,
          request.signal,
        ),
        readResource(
          this.serviceUrl,
          "history",
          parameters,
          this.token,
          validateHistory,
          request.signal,
        ),
      ]);
      if (request.generation !== this.generation || this.observation !== state) return;
      if (snapshot.session_id !== state.session) {
        throw new ReadError("invalid-response", "Invalid response: Session identity mismatch.");
      }
      this.retainHistory(state, events);
      this.renderDetails(snapshot, events, state.session);
      if (streamError) {
        this.setStatus(
          streamError.state || "unavailable",
          `${streamError.message} Manual snapshot loaded without live coverage; displayed facts may be stale.`,
        );
      } else {
        this.setStreamStatus(
          "stopped",
          "Observation remains stopped. This is a one-shot snapshot, not live coverage.",
        );
        this.setStatus("ready", "Session snapshot loaded. Observation remains stopped.");
      }
    } catch (error) {
      if (
        request.generation !== this.generation ||
        this.observation !== state ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        return;
      }
      if (error instanceof ReadError && error.state === "unauthorized") {
        this.disconnect(error.message, "unauthorized");
      } else {
        const msg = error instanceof Error ? error.message : String(error);
        this.setStatus(error instanceof ReadError ? error.state : "error", `Snapshot failed: ${msg}`);
        this.setStreamStatus("error", `Snapshot failed: ${msg}`);
      }
    }
  }

  private loadDetails(request: ReadRequest, retries = 0): void {
    if (this.sessionId === null || request.generation !== this.generation) {
      return;
    }
    this.stopStream();
    const state = this.observationState();
    if (state.stopped) {
      void this.loadSnapshot(request, state);
      return;
    }
    const parameters = { session: this.sessionId };
    const url = buildWebSocketUrl(this.serviceUrl, "events", parameters);
    const current: ActiveSubscription = {
      socket: new WebSocket(url),
      controller: new AbortController(),
      deadline: null,
      resourceTimer: null,
      resourceBusy: false,
      resourceDirty: false,
      initial: null,
      cursor: null,
      checkpoint: null,
      events: null,
      buffer: [],
      bufferBytes: 0,
      batchCount: 0,
      batchBytes: 0,
    };
    this.subscription = current;
    const active = () => this.subscription === current && request.generation === this.generation;
    const signal = current.controller.signal;
    this.setStreamStatus(
      retries ? "reconnecting" : "connecting",
      "Waiting for subscription checkpoint and history catch-up.",
    );

    const failure = (error: ReadError, retryable = false) => {
      if (!active()) return;
      this.stopStream();
      if (error.state === "unauthorized") {
        this.disconnect(error.message, "unauthorized");
        this.setStreamStatus("error", error.message);
        return;
      }
      this.setStatus(error.state || "unavailable", `${error.message} Displayed facts may be stale.`);
      if (retryable && request.manualSnapshot && current.events === null) {
        request.manualSnapshot = false;
        this.setStreamStatus(
          "error",
          `${error.message} Reading a manual snapshot only; observation is stopped.`,
        );
        void this.loadSnapshot(request, state, error);
        return;
      }
      if (retryable && retries < 5) {
        this.reconnectTimer = setTimeout(() => {
          this.reconnectTimer = null;
          if (request.generation === this.generation && this.connected) {
            this.loadDetails(request, retries + 1);
          }
        }, 500 * 2 ** retries);
        this.setStreamStatus(
          "reconnecting",
          `${error.message} Read-only retry ${retries + 1}/5 scheduled.`,
        );
      } else {
        this.setStreamStatus("error", `${error.message} Use Reconnect observation or Refresh to retry.`);
      }
    };

    const invalid = (message: string) => new ReadError("invalid-response", `Invalid stream: ${message}`);

    const merge = (events: HistoryItem[], item: HistoryItem) => {
      if (item.index < events.length) {
        if (!sameJSON(events[item.index], item)) throw invalid("conflicting history overlap");
      } else if (item.index === events.length) {
        events.push(item);
      } else {
        throw invalid("history gap");
      }
    };

    const scheduleResource = () => {
      current.resourceDirty = true;
      if (!current.resourceBusy && current.resourceTimer === null) {
        current.resourceTimer = setTimeout(() => void refreshResource(), 100);
      }
    };
    current.scheduleResource = scheduleResource;

    const refreshResource = async () => {
      current.resourceTimer = null;
      if (!active() || current.resourceBusy || !current.events) return;
      current.resourceBusy = true;
      current.resourceDirty = false;
      try {
        const snapshot = await readResource(
          this.serviceUrl,
          "session",
          parameters,
          this.token,
          validateSessionResource,
          signal,
        );
        if (!active()) return;
        if (snapshot.session_id !== parameters.session) {
          throw invalid("Session identity mismatch");
        }
        this.snapshot = snapshot;
        this.snapshotText = JSON.stringify(snapshot, null, 2);
        this.updateInquiries(snapshot);
      } catch (error) {
        if (active()) {
          const readErr =
            error instanceof ReadError
              ? error
              : new ReadError("error", error instanceof Error ? error.message : String(error));
          failure(readErr, readErr.state === "unavailable");
        }
      } finally {
        current.resourceBusy = false;
        if (active() && current.resourceDirty) scheduleResource();
      }
    };

    const catchUp = async () => {
      try {
        const [snapshot, events] = await Promise.all([
          readResource(
            this.serviceUrl,
            "session",
            parameters,
            this.token,
            validateSessionResource,
            signal,
          ),
          readResource(
            this.serviceUrl,
            "history",
            parameters,
            this.token,
            validateHistory,
            signal,
          ),
        ]);
        if (!active()) return;
        if (snapshot.session_id !== parameters.session) {
          throw invalid("Session identity mismatch");
        }
        if (current.initial !== null && events.length <= current.initial) {
          throw invalid("history is behind the initial checkpoint");
        }
        for (const item of current.buffer) merge(events, item);
        this.retainHistory(state, events);
        current.buffer = [];
        current.events = events;
        this.ephemeral.clear();
        this.renderDetails(snapshot, events, parameters.session);
        this.setStatus(events.length ? "ready" : "empty", "Loaded Session resource and history.");
        this.setStreamStatus("live", "History caught up; receiving updates.");
        if (current.resourceDirty) scheduleResource();
      } catch (error) {
        if (active()) {
          const readErr =
            error instanceof ReadError
              ? error
              : new ReadError("error", error instanceof Error ? error.message : String(error));
          failure(readErr, readErr.state === "unavailable");
        }
      }
    };

    current.deadline = setTimeout(
      () => failure(new ReadError("unavailable", "Subscription checkpoint timed out."), true),
      10000,
    );
    current.socket.onopen = () => {
      if (active()) {
        current.socket.send(JSON.stringify({ type: "authenticate", token: this.token }));
      }
    };
    current.socket.onmessage = (message) => {
      if (!active()) return;
      try {
        const bytes = isString(message.data) ? new Blob([message.data]).size : null;
        if (bytes === null || bytes > 1024 * 1024) {
          throw invalid("frame exceeds 1 MiB or is not text");
        }
        const frame: unknown = JSON.parse(message.data as string);
        if (!isObject(frame)) throw invalid("expected envelope");
        const keys = Object.keys(frame).sort().join(",");
        if (
          frame.type === "error" &&
          keys === "error,type" &&
          isObject(frame.error) &&
          Object.keys(frame.error).sort().join(",") === "code,message" &&
          isString(frame.error.code) &&
          isString(frame.error.message)
        ) {
          const errState: StatusState =
            frame.error.code === "unauthorized"
              ? "unauthorized"
              : frame.error.code === "invalid_response"
                ? "invalid-response"
                : "error";
          failure(
            new ReadError(errState, `${frame.error.code}: ${frame.error.message}`),
            frame.error.code === "unavailable" || frame.error.code === "internal_error",
          );
        } else if (
          frame.type === "checkpoint" &&
          keys === "cursor,type" &&
          typeof frame.cursor === "number" &&
          Number.isSafeInteger(frame.cursor) &&
          frame.cursor >= -1
        ) {
          if (current.initial === null) {
            if (frame.cursor < state.events.length - 1) {
              throw invalid("initial checkpoint regressed after reconnect");
            }
            current.initial = current.cursor = current.checkpoint = frame.cursor;
            if (current.deadline !== null) clearTimeout(current.deadline);
            current.deadline = null;
            void catchUp();
          } else {
            if (
              frame.cursor !== current.cursor ||
              current.checkpoint === null ||
              frame.cursor <= current.checkpoint
            ) {
              throw invalid("checkpoint does not match a new contiguous batch");
            }
            current.checkpoint = frame.cursor;
            current.batchCount = current.batchBytes = 0;
            if (current.deadline !== null) clearTimeout(current.deadline);
            current.deadline = null;
            if (current.events) this.updateHistoryAndSideEffects(current.events);
            scheduleResource();
          }
        } else if (frame.type === "event" && keys === "item,type" && validateHistoryItem(frame.item)) {
          if (current.initial === null || current.cursor === null || frame.item.index !== current.cursor + 1) {
            throw invalid("event is not contiguous after checkpoint");
          }
          current.cursor = frame.item.index;
          current.batchCount += 1;
          current.batchBytes += bytes;
          if (current.batchCount > 4096 || current.batchBytes > 8 * 1024 * 1024) {
            throw invalid("batch buffer limit exceeded");
          }
          if (current.events) {
            merge(current.events, frame.item);
          } else {
            current.buffer.push(frame.item);
            current.bufferBytes += bytes;
            if (current.buffer.length > 4096 || current.bufferBytes > 8 * 1024 * 1024) {
              throw invalid("catch-up buffer limit exceeded");
            }
          }
          if (current.deadline === null) {
            current.deadline = setTimeout(
              () => failure(invalid("batch checkpoint timed out")),
              10000,
            );
          }
        } else if (
          frame.type === "ephemeral" &&
          keys === "item,type" &&
          validateEphemeralItem(frame.item)
        ) {
          const ephemeralItem = frame.item;
          if (current.initial === null || ephemeralItem.session_id !== parameters.session) {
            throw invalid("ephemeral update before checkpoint or for another Session");
          }
          if (current.events) {
            const committed = current.events.some((ev) => {
              const fields =
                eventFields(ev.event, "ModelResultEvent") ||
                eventFields(ev.event, "ToolResultEvent");
              return (
                fields?.session_id === parameters.session &&
                fields.call_id === ephemeralItem.call_id
              );
            });
            if (!committed) {
              const existing = this.ephemeral.get(ephemeralItem.call_id);
              if (ephemeralItem.kind === "model_delta") {
                const prevText = existing && existing.kind === "model_delta" ? existing.text : "";
                const prevReasoning =
                  existing && existing.kind === "model_delta" ? existing.reasoning : "";
                const channels = extractModelDeltaChannels(
                  ephemeralItem.text,
                  ephemeralItem.data,
                );
                this.ephemeral.set(ephemeralItem.call_id, {
                  call_id: ephemeralItem.call_id,
                  kind: "model_delta",
                  text: prevText + channels.contentDelta,
                  reasoning: prevReasoning + channels.reasoningDelta,
                  data: ephemeralItem.data,
                  timestamp: ephemeralItem.timestamp,
                });
              } else {
                this.ephemeral.set(ephemeralItem.call_id, {
                  call_id: ephemeralItem.call_id,
                  kind: "tool_progress",
                  text: ephemeralItem.text ?? "",
                  reasoning: "",
                  data: ephemeralItem.data,
                  timestamp: ephemeralItem.timestamp,
                });
              }
              this.emit();
            }
          }
        } else {
          throw invalid("unknown envelope or invalid shape");
        }
      } catch (error) {
        failure(error instanceof ReadError ? error : invalid("invalid JSON"));
      }
    };
    current.socket.onerror = () =>
      failure(new ReadError("unavailable", "Subscription transport failed."), true);
    current.socket.onclose = () =>
      failure(new ReadError("unavailable", "Subscription closed unexpectedly."), true);
  }
}

export const webClientStore = new WebClientStore();
