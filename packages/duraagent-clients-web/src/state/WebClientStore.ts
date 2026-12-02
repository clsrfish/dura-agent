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
  getDescendantBackgroundSessionIds,
  getSessionTitle,
  getSubagentMeta,
  isBackgroundSession,
} from "./sessionTree";
import type {
  CreationDraftState,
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
  parseCreationOverrides,
  sameJSON,
  validateEphemeralItem,
  validateFiniteExactJson,
  validateHistory,
  validateHistoryItem,
  validateModels,
  validateRuntimeObservationItem,
  validateRuntimes,
  validateSessionResource,
  validateSessions,
} from "../api/validators";

interface ObservationState {
  runtime: string | null;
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
  runtimes: string[];
  runtimesPlaceholder: string;
  runtimeId: string | null;
  sessions: SessionSummary[];
  sessionsPlaceholder: string;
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
  inquiryGroup: InquiryGroupState | null;
  inquiryActive: boolean;
  inquiryRefreshing: boolean;
  bubbledInquiries: BubbledInquiryItem[];
}

export class WebClientStore {
  private listeners = new Set<() => void>();
  private version = 0;

  // In-memory only; never written to localStorage, sessionStorage, or cookies.
  private token = "";
  private serviceUrl = DEFAULT_SERVICE_URL;
  private generation = 0;
  private controller: AbortController | null = null;
  private modelController: AbortController | null = null;
  private modelGeneration = 0;
  private runtimeId: string | null = null;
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
  private bubbledSignatures = new Map<string, string>();

  private runtimes: string[] = [];
  private runtimesPlaceholder = "Select a Runtime";
  private sessions: SessionSummary[] = [];
  private sessionsPlaceholder = "Select a Session";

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
  private inputs = new Map<string, InputDraftState>();
  private inquiries = new Map<string, InquiryGroupState>();
  private ephemeral = new Map<string, EphemeralDisplayEntry>();
  private activeInquiryGroup: InquiryGroupState | null = null;
  private refreshingInquiryGroup: InquiryGroupState | null = null;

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
    const connected = this.token !== "";
    const creation =
      connected && this.runtimeId !== null ? this.creationState(this.runtimeId) : null;
    const input =
      connected && this.runtimeId !== null && this.sessionId !== null
        ? this.inputState(this.runtimeId, this.sessionId)
        : null;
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
      runtimes: [...this.runtimes],
      runtimesPlaceholder: this.runtimesPlaceholder,
      runtimeId: this.runtimeId,
      sessions: [...this.sessions],
      sessionsPlaceholder: this.sessionsPlaceholder,
      sessionId: this.sessionId,
      selectedLabel: this.selectedLabel,
      emptyMessage: this.emptyMessage,
      hasResource: this.hasResource,
      snapshot: this.snapshot,
      snapshotText: this.snapshotText,
      history: [...this.history],
      ephemeral: Array.from(this.ephemeral.values()),
      creation: creation ? { ...creation, models: [...creation.models] } : null,
      createValidationError:
        this.runtimeId !== null
          ? (this.createValidationErrors.get(this.runtimeKey(this.runtimeId)) ?? "")
          : "",
      input: input ? { ...input } : null,
      inquiryGroup: group,
      inquiryActive: Boolean(group && this.activeInquiryGroup === group),
      inquiryRefreshing: Boolean(group && this.refreshingInquiryGroup === group),
      bubbledInquiries: this.collectBubbledInquiries(),
    };
    return this.cachedSnapshot;
  };

  private runtimeKey(runtime: string): string {
    return JSON.stringify([this.serviceUrl, runtime]);
  }

  private sessionKey(runtime: string, session: string): string {
    return JSON.stringify([this.serviceUrl, runtime, session]);
  }

  private creationState(runtime: string): CreationDraftState {
    const key = this.runtimeKey(runtime);
    let state = this.creations.get(key);
    if (!state) {
      state = {
        session_id: "",
        title: "",
        mode: "foreground",
        model: null,
        system_prompt: null,
        reasoning_effort: null,
        configuration: "",
        models: [],
        modelMessage: "Select a Runtime to discover models.",
        attempt: null,
      };
      this.creations.set(key, state);
    }
    return state;
  }

  private inputState(runtime: string, session: string): InputDraftState {
    const key = this.sessionKey(runtime, session);
    let state = this.inputs.get(key);
    if (!state) {
      state = { draft: "", attempt: null, warning: false };
      this.inputs.set(key, state);
    }
    return state;
  }

  private inquiryGroupFor(sessionId?: string | null): InquiryGroupState | null {
    const targetSession = sessionId ?? this.sessionId;
    if (!this.token || this.runtimeId === null || targetSession === null) return null;
    const key = this.sessionKey(this.runtimeId, targetSession);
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
    if (!this.token || this.runtimeId === null || this.bubbledSessions.size === 0) return [];
    const items: BubbledInquiryItem[] = [];
    for (const summary of this.sessions) {
      const sid = summary.session_id;
      if (!this.bubbledSessions.has(sid)) continue;
      const group = this.inquiries.get(this.sessionKey(this.runtimeId, sid));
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
    if (!this.token || this.runtimeId === null || this.sessionId === null) {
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
        const group = this.inquiries.get(this.sessionKey(this.runtimeId, sid));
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
    if (!this.token || this.runtimeId === null) return;
    const gen = this.bubbledGeneration;
    const runtime = this.runtimeId;
    const token = this.token;
    this.bubbledControllers.get(sessionId)?.abort();
    const controller = new AbortController();
    this.bubbledControllers.set(sessionId, controller);
    try {
      const snapshot = await readResource(
        this.serviceUrl,
        "session",
        { runtime, session: sessionId },
        token,
        validateSessionResource,
        controller.signal,
      );
      if (
        gen !== this.bubbledGeneration ||
        this.token !== token ||
        this.runtimeId !== runtime ||
        this.bubbledControllers.get(sessionId) !== controller
      ) {
        return;
      }
      this.bubbledControllers.delete(sessionId);
      if (snapshot.session_id !== sessionId) return;
      this.syncInquiryGroupFromSnapshot(runtime, sessionId, snapshot);
      this.emit();
    } catch (error) {
      const isCurrent = this.bubbledControllers.get(sessionId) === controller;
      if (isCurrent) {
        this.bubbledControllers.delete(sessionId);
      }
      if (
        !isCurrent ||
        gen !== this.bubbledGeneration ||
        this.token !== token ||
        this.runtimeId !== runtime ||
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
    if (
      !this.observation ||
      this.observation.runtime !== this.runtimeId ||
      this.observation.session !== this.sessionId
    ) {
      this.observation = {
        runtime: this.runtimeId,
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

  private startRuntimeStream(runtime: string, retries = 0): void {
    this.stopRuntimeStream();
    if (!this.token || this.runtimeId !== runtime) return;
    const token = this.token;
    const url = buildWebSocketUrl(this.serviceUrl, "runtime-events", { runtime });
    const socket = new WebSocket(url);
    this.runtimeSocket = socket;
    let wasReady = false;
    this.runtimeStreamState = retries > 0 ? "reconnecting" : "connecting";
    this.emit();

    const isActive = () =>
      this.runtimeSocket === socket && this.token === token && this.runtimeId === runtime;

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
          if (this.token === token && this.runtimeId === runtime) {
            this.startRuntimeStream(runtime, retries + 1);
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
          if (idx >= 0) {
            const next = [...this.sessions];
            next[idx] = summary;
            this.sessions = next;
          } else {
            this.sessions = [...this.sessions, summary];
          }
          if (
            this.snapshot &&
            this.snapshot.session_id === summary.session_id &&
            summary.metadata
          ) {
            this.snapshot = { ...this.snapshot, metadata: summary.metadata };
            this.snapshotText = JSON.stringify(this.snapshot, null, 2);
          }
          this.syncBubbledInquiries();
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
    this.token = inputToken;
    this.emit();
    void this.run((req) => this.loadRuntimes(req));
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

    this.token = "";
    this.runtimeId = null;
    this.sessionId = null;
    this.observation = null;
    this.runtimes = [];
    this.runtimesPlaceholder = "Select a Runtime";
    this.sessions = [];
    this.sessionsPlaceholder = "Select a Session";
    this.clearBubbledInquiries();
    this.clearContent("Connect to browse saved work.");
    this.setStatus(state, message);
  }

  selectRuntime(nextRuntime: string): void {
    this.selectionVersion += 1;
    this.invalidateModels();
    this.clearBubbledInquiries();
    this.runtimeId = nextRuntime;
    this.sessionId = null;
    this.observation = null;
    this.sessions = [];
    this.sessionsPlaceholder = "Select a Session";
    this.emit();
    this.startRuntimeStream(nextRuntime);
    void this.run((req) => this.loadRuntime(req));
  }

  selectSession(nextSession: string): void {
    this.selectionVersion += 1;
    if (this.sessionId !== nextSession) {
      this.observation = null;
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
    this.runtimes = [];
    this.runtimesPlaceholder = "Refreshing Runtimes";
    this.sessions = [];
    this.sessionsPlaceholder = "Refreshing Sessions";
    this.emit();
    void this.run((req) => this.loadRuntimes(req), { manualSnapshot: true });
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
    void this.run((req) => this.loadRuntimes(req));
  }

  setCreationField(
    field: "session_id" | "title" | "system_prompt" | "reasoning_effort" | "configuration",
    value: string,
  ): void {
    if (this.runtimeId === null) return;
    const state = this.creationState(this.runtimeId);
    state[field] = value;
    this.createValidationErrors.delete(this.runtimeKey(this.runtimeId));
    this.emit();
  }

  generateCreationSessionId(): void {
    if (this.runtimeId === null) return;
    const state = this.creationState(this.runtimeId);
    if (state.attempt && state.attempt.state !== "accepted") return;
    state.session_id = crypto.randomUUID();
    this.createValidationErrors.delete(this.runtimeKey(this.runtimeId));
    this.emit();
  }

  quickCreateSession(): void {
    if (!this.token || this.runtimeId === null) return;
    const state = this.creationState(this.runtimeId);
    if (state.attempt && state.attempt.state !== "accepted") return;
    const model =
      state.model && state.models.includes(state.model) ? state.model : (state.models[0] ?? null);
    if (!model) return;
    const sessionId = crypto.randomUUID();
    const body = JSON.stringify({ session_id: sessionId, model });
    this.createValidationErrors.delete(this.runtimeKey(this.runtimeId));
    state.attempt = this.createAttempt("create", { runtime: this.runtimeId }, body);
    void this.submit(state, state.attempt);
  }

  setCreationModel(modelName: string): void {
    if (this.runtimeId === null) return;
    const state = this.creationState(this.runtimeId);
    state.model = modelName;
    this.createValidationErrors.delete(this.runtimeKey(this.runtimeId));
    this.emit();
  }

  setCreationMode(mode: "foreground" | "background"): void {
    if (this.runtimeId === null) return;
    const state = this.creationState(this.runtimeId);
    state.mode = mode;
    this.createValidationErrors.delete(this.runtimeKey(this.runtimeId));
    this.emit();
  }

  submitCreation(): void {
    if (!this.token || this.runtimeId === null) return;
    const state = this.creationState(this.runtimeId);
    if ((state.attempt && state.attempt.state !== "accepted") || !state.model || !state.models.includes(state.model)) {
      return;
    }
    if (!state.session_id.trim()) {
      this.createValidationErrors.set(
        this.runtimeKey(this.runtimeId),
        "Session ID must be nonblank.",
      );
      this.emit();
      return;
    }
    let body: string;
    try {
      const overrides = parseCreationOverrides(state.configuration);
      const payload: Record<string, unknown> = {
        session_id: state.session_id,
        model: state.model,
      };
      if (state.title.trim() || state.mode === "background") {
        if (Object.hasOwn(overrides.value, "metadata")) {
          throw new Error("Set metadata/title/mode in only one input");
        }
        const meta: Record<string, string> = {};
        if (state.title.trim()) meta.title = state.title.trim();
        if (state.mode === "background") meta.mode = "background";
        payload.metadata = meta;
      }
      for (const field of ["system_prompt", "reasoning_effort"] as const) {
        if (state[field] === null) continue;
        if (Object.hasOwn(overrides.value, field)) {
          throw new Error(`Set ${field} in only one input`);
        }
        payload[field] =
          field === "reasoning_effort" && state[field] === "null" ? null : state[field];
      }
      const fields = JSON.stringify(payload);
      // Preserve validated numeric tokens such as 1.0 instead of serializing JS numbers.
      body = Object.keys(overrides.value).length
        ? `${fields.slice(0, -1)},${overrides.source.slice(1)}`
        : fields;
    } catch (error) {
      this.createValidationErrors.set(
        this.runtimeKey(this.runtimeId),
        error instanceof Error ? error.message : String(error),
      );
      this.emit();
      return;
    }
    this.createValidationErrors.delete(this.runtimeKey(this.runtimeId));
    state.attempt = this.createAttempt("create", { runtime: this.runtimeId }, body);
    void this.submit(state, state.attempt);
  }

  setInputDraft(value: string): void {
    if (this.runtimeId === null || this.sessionId === null) return;
    this.inputState(this.runtimeId, this.sessionId).draft = value;
    this.emit();
  }

  submitNewInput(operation: "send" | "resume"): void {
    if (!this.token || this.runtimeId === null || this.sessionId === null) return;
    const state = this.inputState(this.runtimeId, this.sessionId);
    if (state.attempt && state.attempt.state !== "accepted") return;
    const payload: Record<string, unknown> = { input_id: crypto.randomUUID() };
    if (operation === "send") payload.content = state.draft;
    state.attempt = this.createAttempt(
      operation,
      { runtime: this.runtimeId, session: this.sessionId },
      JSON.stringify(payload),
    );
    state.warning = false;
    void this.submit(state, state.attempt);
  }

  private draftForWritePrefix(prefix: "create" | "input"): CreationDraftState | InputDraftState | null {
    if (this.runtimeId === null) return null;
    if (prefix === "create") return this.creationState(this.runtimeId);
    return this.sessionId !== null ? this.inputState(this.runtimeId, this.sessionId) : null;
  }

  retryWrite(prefix: "create" | "input"): void {
    if (!this.token) return;
    const state = this.draftForWritePrefix(prefix);
    if (state?.attempt && (state.attempt.state === "unknown" || state.attempt.state === "rejected")) {
      void this.submit(state, state.attempt);
    }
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
      this.token &&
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
    if (!this.token || pending.serviceUrl !== this.serviceUrl) {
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
      !this.token ||
      this.runtimeId !== parameters.runtime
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
      this.sessionId = createdId;
      this.selectionVersion += 1;
      if (!this.sessions.some((item) => item.session_id === createdId)) {
        this.sessions = [...this.sessions, { session_id: createdId }];
      }
      this.emit();
    }
    await this.run((req) => this.loadRuntimes(req), {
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

  private async loadRuntimes(request: ReadRequest): Promise<void> {
    const value = await readResource(
      this.serviceUrl,
      "runtimes",
      {},
      this.token,
      validateRuntimes,
      request.signal,
    );
    if (request.generation !== this.generation) return;
    if (this.runtimeId !== null && !value.runtimes.includes(this.runtimeId)) {
      this.runtimeId = null;
      this.sessionId = null;
      this.observation = null;
      this.stopRuntimeStream();
    }
    this.runtimes = value.runtimes;
    this.runtimesPlaceholder = "Select a Runtime";
    this.emit();
    if (this.runtimeId !== null) {
      await this.loadRuntime(request);
    } else {
      this.clearContent(
        value.runtimes.length ? "Select a Runtime, then a saved Session." : "No Runtimes available.",
      );
      this.setStatus(
        value.runtimes.length ? "ready" : "empty",
        value.runtimes.length ? "Connected. Select a Runtime." : "Connected. No Runtimes available.",
      );
    }
  }

  private async loadRuntime(request: ReadRequest): Promise<void> {
    if (
      this.runtimeId !== null &&
      this.runtimeSocket === null &&
      this.runtimeReconnectTimer === null
    ) {
      this.startRuntimeStream(this.runtimeId);
    }
    await Promise.all([this.loadSessions(request), this.loadModels()]);
  }

  private async loadModels(): Promise<void> {
    const currentRuntime = this.runtimeId;
    if (currentRuntime === null) return;
    const request = this.invalidateModels();
    const state = this.creationState(currentRuntime);
    state.models = [];
    state.modelMessage = "Loading models…";
    this.emit();
    try {
      const values = await readResource(
        this.serviceUrl,
        "models",
        { runtime: currentRuntime },
        this.token,
        validateModels,
        request.signal,
      );
      if (request.generation !== this.modelGeneration) return;
      state.models = values.map((item) => item.name);
      if (state.model !== null && !state.models.includes(state.model)) {
        state.model = null;
      }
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

  private async loadSessions(request: ReadRequest): Promise<void> {
    if (this.runtimeId === null) return;
    const values = await readResource(
      this.serviceUrl,
      "sessions",
      { runtime: this.runtimeId },
      this.token,
      validateSessions,
      request.signal,
    );
    if (request.generation !== this.generation) return;
    const ids = values.map((item) => item.session_id);
    if (this.sessionId !== null && !ids.includes(this.sessionId)) {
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
    }
    this.history = [...events];
    this.emit();
  }

  private syncInquiryGroupFromSnapshot(
    runtime: string,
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
            runtime,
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
    if (snapshot.session_id !== this.sessionId || this.runtimeId === null) return;
    const group = this.syncInquiryGroupFromSnapshot(this.runtimeId, this.sessionId, snapshot);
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
    if (state.runtime === null || state.session === null) return;
    const parameters = { runtime: state.runtime, session: state.session };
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
    if (this.runtimeId === null || this.sessionId === null || request.generation !== this.generation) {
      return;
    }
    this.stopStream();
    const state = this.observationState();
    if (state.stopped) {
      void this.loadSnapshot(request, state);
      return;
    }
    const parameters = { runtime: this.runtimeId, session: this.sessionId };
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
          if (request.generation === this.generation && this.token) {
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
                const prev = existing && existing.kind === "model_delta" ? existing.text : "";
                this.ephemeral.set(ephemeralItem.call_id, {
                  call_id: ephemeralItem.call_id,
                  kind: "model_delta",
                  text: prev + (ephemeralItem.text ?? ""),
                  data: ephemeralItem.data,
                  timestamp: ephemeralItem.timestamp,
                });
              } else {
                this.ephemeral.set(ephemeralItem.call_id, {
                  call_id: ephemeralItem.call_id,
                  kind: "tool_progress",
                  text: ephemeralItem.text ?? "",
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
