import type {
  DraftAttachment,
  ExtensionResource,
  InvokeExtensionActionResult,
  JsonObject,
  UpdateExtensionResult,
} from "../api/types";
import type { ConnectionManager } from "./ConnectionManager";

export interface SessionConfigPatch {
  model?: string;
  reasoning_effort?: string | null;
  context_window_tokens?: number | null;
}

export interface InquiryActions {
  submitAnswer: (callId: string, targetSessionId?: string) => void;
  submitBoolean: (callId: string, value: boolean, targetSessionId?: string) => void;
  submitValue: (callId: string, value: unknown, targetSessionId?: string) => void;
  setMode: (callId: string, mode: "text" | "json", targetSessionId?: string) => void;
  setBoolean: (callId: string, value: boolean, targetSessionId?: string) => void;
  setDraft: (callId: string, value: string, targetSessionId?: string) => void;
  retryAnswer: (callId: string, targetSessionId?: string) => void;
  editAnswer: (callId: string, targetSessionId?: string) => void;
}

export interface InspectorActions {
  reconnectObservation: () => void;
  stopObservation: () => void;
  updateSessionBinding: (
    sessionId: string,
    extensionConfig: Record<string, JsonObject>,
  ) => Promise<{ ok: boolean; error?: string }>;
}

export interface WorkspaceActions {
  connect: (token: string, serviceUrl: string, label?: string) => void;
  unarchiveSession: (sessionId: string) => void;
  forkSession: (sessionId: string, options?: { upToSequence?: number }) => void;
  updateSessionConfig: (sessionId: string, patch: SessionConfigPatch) => void;
  cancelActiveSession: () => void;
  updatePendingInput: (
    sessionId: string,
    eventId: string,
    content: string,
  ) => Promise<{ ok: boolean; error?: string }>;
  deletePendingInput: (
    sessionId: string,
    eventId: string,
  ) => Promise<{ ok: boolean; error?: string }>;
  submitCreationWithPrompt: () => void;
  submitInput: (kind: "send" | "resume") => void;
  retryWrite: (target: "create" | "input") => void;
  editWrite: (target: "create" | "input") => void;
  setCreationPrompt: (value: string) => void;
  setInputDraft: (value: string) => void;
  addCreationAttachments: (items: DraftAttachment[]) => void;
  removeCreationAttachment: (id: string) => void;
  addInputAttachments: (items: DraftAttachment[]) => void;
  removeInputAttachment: (id: string) => void;
  setCreationModel: (modelName: string) => void;
  setCreationReasoning: (effort: string | null) => void;
  setCreationContextWindow: (tokens: number | null) => void;
  inquiry: InquiryActions;
}

export interface WebClientActions {
  connect: (token: string, serviceUrl: string, label?: string) => string | null;
  switchConnection: (id: string) => void;
  renameConnection: (id: string, label: string) => void;
  refreshConnection: (id?: string) => void;
  disconnectConnection: (id?: string) => void;
  jumpToAttention: (connectionId: string, sessionId: string) => void;
  openActiveAttentionSession: (sessionId: string) => void;
  startNewSession: () => void;
  selectSession: (sessionId: string) => void;
  setSearchQuery: (query: string) => void;
  setIncludeArchived: (include: boolean) => void;
  renameSession: (sessionId: string, title: string) => Promise<boolean>;
  archiveSession: (sessionId: string) => Promise<boolean>;
  unarchiveSession: (sessionId: string) => Promise<boolean>;
  listExtensions: (signal: AbortSignal) => Promise<ExtensionResource[]>;
  updateExtension: (
    extensionId: string,
    payload: { enabled?: boolean; config?: JsonObject },
    signal: AbortSignal,
  ) => Promise<UpdateExtensionResult>;
  invokeExtensionAction: (
    extensionId: string,
    action: string,
    args: JsonObject,
    signal: AbortSignal,
  ) => Promise<InvokeExtensionActionResult>;
  toggleNotifications: () => void;
  inspector: InspectorActions;
  workspace: WorkspaceActions;
}

export function createWebClientActions(manager: ConnectionManager): WebClientActions {
  const active = () => manager.getActiveStore();

  const inquiry: InquiryActions = {
    submitAnswer: (callId, targetSessionId) =>
      active().submitInquiryAnswer(callId, targetSessionId),
    submitBoolean: (callId, value, targetSessionId) =>
      active().submitInquiryBoolean(callId, value, targetSessionId),
    submitValue: (callId, value, targetSessionId) =>
      active().submitInquiryValue(callId, value, targetSessionId),
    setMode: (callId, mode, targetSessionId) =>
      active().setInquiryMode(callId, mode, targetSessionId),
    setBoolean: (callId, value, targetSessionId) =>
      active().setInquiryBoolean(callId, value, targetSessionId),
    setDraft: (callId, value, targetSessionId) =>
      active().setInquiryDraft(callId, value, targetSessionId),
    retryAnswer: (callId, targetSessionId) =>
      active().retryInquiryAnswer(callId, targetSessionId),
    editAnswer: (callId, targetSessionId) =>
      active().editInquiryAnswer(callId, targetSessionId),
  };

  const inspector: InspectorActions = {
    reconnectObservation: () => active().reconnectObservation(),
    stopObservation: () => active().stopObservation(),
    updateSessionBinding: (sessionId, extensionConfig) =>
      active().updateSessionBinding(sessionId, extensionConfig),
  };

  const workspace: WorkspaceActions = {
    connect: (token, serviceUrl, label) => {
      manager.connect(token, serviceUrl, label);
    },
    unarchiveSession: (sessionId) => {
      void active().unarchiveSession(sessionId);
    },
    forkSession: (sessionId, options) => {
      void active().forkSession(sessionId, options);
    },
    updateSessionConfig: (sessionId, patch) => {
      void active().updateSessionConfig(sessionId, patch);
    },
    cancelActiveSession: () => active().cancelActiveSession(),
    updatePendingInput: (sessionId, eventId, content) =>
      active().updatePendingInput(sessionId, eventId, content),
    deletePendingInput: (sessionId, eventId) =>
      active().deletePendingInput(sessionId, eventId),
    submitCreationWithPrompt: () => active().submitCreationWithPrompt(),
    submitInput: (kind) => active().submitNewInput(kind),
    retryWrite: (target) => active().retryWrite(target),
    editWrite: (target) => active().editWrite(target),
    setCreationPrompt: (value) => active().setCreationField("prompt", value),
    setInputDraft: (value) => active().setInputDraft(value),
    addCreationAttachments: (items) => active().addCreationAttachments(items),
    removeCreationAttachment: (id) => active().removeCreationAttachment(id),
    addInputAttachments: (items) => active().addInputAttachments(items),
    removeInputAttachment: (id) => active().removeInputAttachment(id),
    setCreationModel: (modelName) => active().setCreationModel(modelName),
    setCreationReasoning: (effort) => active().setCreationReasoning(effort),
    setCreationContextWindow: (tokens) => active().setCreationContextWindow(tokens),
    inquiry,
  };

  return {
    connect: (token, serviceUrl, label) => manager.connect(token, serviceUrl, label),
    switchConnection: (id) => manager.switchConnection(id),
    renameConnection: (id, label) => manager.renameConnection(id, label),
    refreshConnection: (id) => manager.refreshConnection(id),
    disconnectConnection: (id) => manager.disconnectConnection(id),
    jumpToAttention: (connectionId, sessionId) =>
      manager.jumpToAttention(connectionId, sessionId),
    openActiveAttentionSession: (sessionId) =>
      manager.openActiveAttentionSession(sessionId),
    startNewSession: () => active().startNewSession(),
    selectSession: (sessionId) => active().selectSession(sessionId),
    setSearchQuery: (query) => active().setSearchQuery(query),
    setIncludeArchived: (include) => active().setIncludeArchived(include),
    renameSession: (sessionId, title) => active().renameSession(sessionId, title),
    archiveSession: (sessionId) => active().archiveSession(sessionId),
    unarchiveSession: (sessionId) => active().unarchiveSession(sessionId),
    listExtensions: (signal) => active().listExtensions(signal),
    updateExtension: (extensionId, payload, signal) =>
      active().updateExtension(extensionId, payload, signal),
    invokeExtensionAction: (extensionId, action, args, signal) =>
      active().invokeExtensionAction(extensionId, action, args, signal),
    toggleNotifications: () => {
      void active().toggleNotifications();
    },
    inspector,
    workspace,
  };
}
