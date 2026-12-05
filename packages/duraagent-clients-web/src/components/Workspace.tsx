import {
  AlertTriangle,
  ArrowLeft,
  ArrowUp,
  Bell,
  Eye,
  GitBranch,
  Network,
  PanelRight,
  Paperclip,
  Pencil,
  Play,
  Sparkles,
  Square,
  Trash2,
  Wrench,
} from "lucide-react";
import {
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { formatRequestDescriptor } from "../api/client";
import { formatModelSelector, formatTokenCount, groupModelsByProvider } from "../api/modelFormat";
import type { EphemeralDisplayEntry } from "../api/types";
import { readFilesAsAttachments } from "../state/attachments";
import { buildConversationItems } from "../state/conversation";
import { splitReasoningContent } from "../state/reasoning";
import {
  findOwningForegroundSessionId,
  getForkSourceMeta,
  getSessionTitle,
  getSubagentMeta,
  isBackgroundSession,
  isSessionArchived,
} from "../state/sessionTree";
import type { WorkspaceActions } from "../state/actions";
import type { WebClientViewState } from "../state/WebClientStore";
import { AgentView } from "./AgentView";
import { ComposerAttachmentChips, MessageAttachments } from "./AttachmentList";
import { ConnectScreen } from "./ConnectScreen";
import { InquiryPanel } from "./InquiryPanel";
import { MarkdownContent } from "./MarkdownContent";
import { ModelPicker } from "./ModelPicker";
import { ReasoningBlock } from "./ReasoningBlock";
import { ToolCallRow } from "./ToolCallRow";

interface WorkspaceProps {
  state: WebClientViewState;
  actions: WorkspaceActions;
  agentViewOpen: boolean;
  onToggleAgentView: () => void;
  inspectorOpen: boolean;
  onOpenInspector: () => void;
  onToggleInspector: () => void;
  onSelectSession: (sessionId: string) => void;
}

export function Workspace({
  state,
  actions,
  agentViewOpen,
  onToggleAgentView,
  inspectorOpen,
  onOpenInspector,
  onToggleInspector,
  onSelectSession,
}: WorkspaceProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [attachmentError, setAttachmentError] = useState("");
  const [expandedReasoning, setExpandedReasoning] = useState<Record<string, boolean>>({});

  const toggleReasoning = useCallback((callId: string) => {
    setExpandedReasoning((prev) => ({ ...prev, [callId]: !prev[callId] }));
  }, []);

  const isNewSessionPage = state.connected && state.sessionId === null;
  const creation = state.creation;
  const createLocked = Boolean(creation?.attempt && creation.attempt.state !== "accepted");
  const createAttempt = creation?.attempt ?? null;
  const createAttemptState = createAttempt?.uncertain ? "unknown" : (createAttempt?.state ?? "");
  const showCreateRetry = Boolean(
    createAttempt && (createAttempt.state === "unknown" || createAttempt.state === "rejected"),
  );

  const modelResources = creation?.modelResources ?? [];
  const modelGroups = useMemo(
    () => groupModelsByProvider(modelResources),
    [modelResources],
  );
  const selectedModel = useMemo(
    () => modelResources.find((item) => item.name === creation?.model) ?? null,
    [modelResources, creation?.model],
  );
  const activeSessionModel = useMemo(
    () =>
      state.snapshot
        ? (modelResources.find((item) => item.name === state.snapshot?.config.model.name) ?? null)
        : null,
    [modelResources, state.snapshot],
  );

  const input = state.input;
  const inputLocked = Boolean(input?.attempt && input.attempt.state !== "accepted");
  const inputAttempt = input?.attempt ?? null;
  const showInputRetry = Boolean(
    inputAttempt && (inputAttempt.state === "unknown" || inputAttempt.state === "rejected"),
  );

  useEffect(() => {
    if (isNewSessionPage) {
      composerRef.current?.focus();
    }
  }, [isNewSessionPage]);

  const [editingInboxId, setEditingInboxId] = useState<string | null>(null);
  const [editingInboxDraft, setEditingInboxDraft] = useState("");
  const [inboxActionBusyId, setInboxActionBusyId] = useState<string | null>(null);
  const [inboxActionError, setInboxActionError] = useState<{
    eventId: string;
    message: string;
  } | null>(null);

  useEffect(() => {
    setEditingInboxId(null);
    setEditingInboxDraft("");
    setInboxActionError(null);
  }, [state.sessionId]);

  const conversationItems = useMemo(
    () => buildConversationItems(state.history, state.snapshot),
    [state.history, state.snapshot],
  );

  const toolProgressByCallId = useMemo(() => {
    const map = new Map<string, EphemeralDisplayEntry>();
    for (const entry of state.ephemeral) {
      if (entry.kind === "tool_progress") {
        map.set(entry.call_id, entry);
      }
    }
    return map;
  }, [state.ephemeral]);

  const sessionTitle = getSessionTitle(state.snapshot?.metadata);
  const activeIsArchived = isSessionArchived(state.snapshot?.metadata);
  const forkSource = getForkSourceMeta(state.snapshot?.metadata);
  const forkBusy = state.sessionId !== null && state.lifecyclePendingIds.includes(state.sessionId);

  const activeSummary = useMemo(() => {
    if (state.sessionId === null) return null;
    const found = state.sessions.find((item) => item.session_id === state.sessionId);
    if (found) {
      return state.snapshot?.metadata ? { ...found, metadata: state.snapshot.metadata } : found;
    }
    return state.snapshot
      ? { session_id: state.snapshot.session_id, metadata: state.snapshot.metadata }
      : null;
  }, [state.sessionId, state.sessions, state.snapshot]);

  const activeIsBg = activeSummary ? isBackgroundSession(activeSummary) : false;
  const isRunning = !isNewSessionPage && activeSummary?.execution_state === "running";
  const showStop = isRunning;
  const queuedCount = !isNewSessionPage
    ? (state.snapshot?.pending_inputs.filter((item) => item.disposition === "queued").length ?? 0)
    : 0;
  const showResume =
    !isNewSessionPage &&
    (activeSummary?.can_resume === true || inputAttempt?.request.operation === "resume");
  const backgroundTasks = useMemo(() => {
    if (state.sessionId === null || activeIsBg) return [];
    const byId = new Map(state.sessions.map((s) => [s.session_id, s]));
    const isDescendantOfActive = (sessionId: string): boolean => {
      const visited = new Set<string>([sessionId]);
      let current = byId.get(sessionId);
      while (current) {
        const sub = getSubagentMeta(current.metadata);
        if (!sub?.parentSessionId) return false;
        if (sub.parentSessionId === state.sessionId) return true;
        if (visited.has(sub.parentSessionId)) return false;
        visited.add(sub.parentSessionId);
        current = byId.get(sub.parentSessionId);
      }
      return false;
    };
    return state.sessions.filter(
      (item) => item.session_id !== state.sessionId && isDescendantOfActive(item.session_id),
    );
  }, [state.sessionId, state.sessions, activeIsBg]);
  const owningForegroundId = useMemo(() => {
    if (!activeIsBg || state.sessionId === null) return null;
    return findOwningForegroundSessionId(state.sessionId, state.sessions);
  }, [activeIsBg, state.sessionId, state.sessions]);
  const owningForegroundTitle = useMemo(() => {
    if (!owningForegroundId) return null;
    const owner = state.sessions.find((item) => item.session_id === owningForegroundId);
    return owner ? getSessionTitle(owner.metadata) : null;
  }, [owningForegroundId, state.sessions]);

  // Gently follow live streaming / new messages when already near the bottom.
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom < 140) {
      el.scrollTop = el.scrollHeight;
    }
  }, [conversationItems.length, state.ephemeral]);

  const draftAttachments = isNewSessionPage
    ? (creation?.attachments ?? [])
    : (input?.attachments ?? []);

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const files = event.target.files;
    if (!files || files.length === 0) return;
    setAttachmentError("");
    try {
      const { added, error } = await readFilesAsAttachments(files, draftAttachments);
      if (added.length > 0) {
        if (isNewSessionPage) {
          actions.addCreationAttachments(added);
        } else {
          actions.addInputAttachments(added);
        }
      }
      if (error) {
        setAttachmentError(error);
      }
    } catch (error) {
      setAttachmentError(error instanceof Error ? error.message : "Failed to attach file.");
    } finally {
      event.target.value = "";
    }
  };

  const handleMessageSubmit = (event: FormEvent) => {
    event.preventDefault();
    setAttachmentError("");
    if (isNewSessionPage) {
      actions.submitCreationWithPrompt();
    } else {
      actions.submitInput("send");
    }
  };

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // IME-safe guard: never submit while composing CJK or other IME input.
    if (event.nativeEvent.isComposing || event.keyCode === 229) return;
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.ctrlKey &&
      !event.metaKey &&
      !event.altKey
    ) {
      event.preventDefault();
      if (isNewSessionPage) {
        if (
          !createLocked &&
          creation &&
          creation.models.length > 0 &&
          (creation.prompt.trim().length > 0 || creation.attachments.length > 0)
        ) {
          setAttachmentError("");
          actions.submitCreationWithPrompt();
        }
      } else if (
        !inputLocked &&
        ((input?.draft ?? "").trim().length > 0 || (input?.attachments.length ?? 0) > 0)
      ) {
        setAttachmentError("");
        actions.submitInput("send");
      }
    }
  };

  if (!state.connected) {
    return (
      <ConnectScreen
        initialServiceUrl={state.serviceUrl}
        statusState={state.statusState}
        statusMessage={state.statusMessage}
        onConnect={actions.connect}
      />
    );
  }

  return (
    <section
      id="content"
      aria-label="Selected Session"
      aria-busy={state.statusState === "loading"}
      className="flex min-w-0 flex-1 flex-col overflow-hidden bg-[#fafaf9]"
    >
      {!isNewSessionPage && (
        <div className="shrink-0 border-b border-neutral-200/70 bg-white/80 px-4 py-2.5 backdrop-blur-xs">
          <div className="mx-auto flex max-w-3xl items-center justify-between gap-3">
            <div className="min-w-0">
              {state.hasResource && (
                <>
                  <div className="flex items-center gap-2">
                    <h2
                      id="selected"
                      data-session-id={state.sessionId ?? undefined}
                      className="truncate text-sm font-semibold tracking-tight text-neutral-900"
                    >
                      {sessionTitle ?? state.selectedLabel}
                    </h2>
                    {activeIsArchived && state.sessionId !== null && (
                      <>
                        <span className="shrink-0 rounded bg-neutral-200 px-1.5 py-0.5 text-[10px] font-medium uppercase text-neutral-700">
                          Archived
                        </span>
                        <button
                          id="restore-active-session"
                          type="button"
                          onClick={() => actions.unarchiveSession(state.sessionId!)}
                          className="shrink-0 rounded-md border border-neutral-300 bg-white px-2 py-0.5 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50 hover:text-neutral-900"
                        >
                          Restore
                        </button>
                      </>
                    )}
                  </div>
                  {state.snapshot && (
                    <div className="mt-0.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[11px] text-neutral-400">
                      <span className="truncate">
                        {formatModelSelector(state.snapshot.config.model.name, modelResources)}
                        {sessionTitle ? ` · ${state.selectedLabel}` : ""}
                      </span>
                      {state.snapshot.usage &&
                        (state.snapshot.usage.total_tokens > 0 ||
                          state.snapshot.usage.latest_input_tokens !== null) && (
                          <button
                            type="button"
                            data-session-usage-badge="true"
                            onClick={onOpenInspector}
                            className="font-mono-code inline-flex items-center gap-1 rounded bg-neutral-100 px-1.5 py-0.5 text-[10px] text-neutral-600 hover:bg-neutral-200/80 hover:text-neutral-900"
                            title={`Input: ${state.snapshot.usage.input_tokens}, Output: ${state.snapshot.usage.output_tokens}, Compactions: ${state.snapshot.usage.compaction_count}`}
                          >
                            {state.snapshot.usage.latest_input_tokens !== null &&
                            state.snapshot.usage.context_window_tokens !== null &&
                            state.snapshot.usage.context_window_tokens > 0
                              ? `${formatTokenCount(state.snapshot.usage.latest_input_tokens)}/${formatTokenCount(state.snapshot.usage.context_window_tokens)} ctx`
                              : `${formatTokenCount(state.snapshot.usage.total_tokens)} tok`}
                          </button>
                        )}
                      {forkSource && (
                        <button
                          type="button"
                          data-fork-lineage={forkSource.parentSessionId}
                          data-fork-sequence-meta={forkSource.forkSequence}
                          onClick={() => onSelectSession(forkSource.parentSessionId)}
                          className="inline-flex max-w-full items-center gap-1 truncate rounded bg-neutral-100 px-1.5 py-0.5 text-[10px] font-medium text-neutral-600 hover:bg-neutral-200/80 hover:text-neutral-900"
                          title={`Forked from ${forkSource.parentSessionId} at sequence #${forkSource.forkSequence}`}
                        >
                          <GitBranch className="h-2.5 w-2.5 shrink-0" />
                          <span className="truncate">
                            {`Forked from ${forkSource.parentSessionId} @ #${forkSource.forkSequence}`}
                          </span>
                        </button>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>

            <div className="flex shrink-0 items-center gap-2">
              {state.hasResource && state.sessionId !== null && !activeIsBg && !isRunning && (
                <button
                  id="fork-session"
                  type="button"
                  disabled={forkBusy}
                  onClick={() => actions.forkSession(state.sessionId!)}
                  aria-label="Fork session"
                  title="Fork this session from the latest checkpoint"
                  className="inline-flex h-7 items-center gap-1.5 rounded-md border border-neutral-200/80 bg-white px-2 text-xs font-medium text-neutral-600 transition-colors hover:bg-neutral-50 hover:text-neutral-900 disabled:opacity-40"
                >
                  <GitBranch className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Fork</span>
                </button>
              )}

              {(state.streamState === "error" || state.streamState === "reconnecting") && (
                <button
                  type="button"
                  onClick={onOpenInspector}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-1 text-[11px] font-medium text-amber-800 hover:bg-amber-100/80"
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-amber-500" aria-hidden="true" />
                  {state.streamState === "error" ? "Stream offline" : "Reconnecting…"}
                </button>
              )}

              <button
                id="view-agents"
                type="button"
                onClick={onToggleAgentView}
                aria-label="Agent View"
                aria-pressed={agentViewOpen}
                title="Agent tree for this session"
                className={`inline-flex h-7 items-center gap-1.5 rounded-md border px-2 text-xs font-medium transition-colors ${
                  agentViewOpen
                    ? "border-neutral-900 bg-neutral-900 text-white"
                    : "border-neutral-200/80 bg-white text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
                }`}
              >
                <Network className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Agent View</span>
              </button>

              <button
                type="button"
                onClick={onToggleInspector}
                aria-label="Toggle protocol inspector"
                aria-expanded={inspectorOpen}
                title="Debug sidebar (Ctrl/Cmd+I)"
                className={`inline-flex h-7 items-center gap-1.5 rounded-md border px-2 text-xs font-medium transition-colors ${
                  inspectorOpen
                    ? "border-neutral-900 bg-neutral-900 text-white"
                    : "border-neutral-200/80 bg-white text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
                }`}
              >
                <PanelRight className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Debug</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {!isNewSessionPage && agentViewOpen && state.sessionId !== null ? (
        <AgentView
          state={state}
          sessionId={state.sessionId}
          onOpenSession={onSelectSession}
        />
      ) : (
        <>
          <div
            ref={scrollRef}
            className={`min-h-0 flex-1 overflow-y-auto px-4 ${
              isNewSessionPage ? "flex flex-col" : "py-6"
            }`}
          >
        {isNewSessionPage ? (
          <div className="mx-auto flex w-full max-w-2xl flex-1 flex-col justify-end pb-4">
            <InquiryPanel state={state} actions={actions.inquiry} onInspectSession={onSelectSession} />
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {!state.hasResource && (
              <div className="py-16 text-center">
                <p id="empty" className="text-sm text-neutral-500 empty:hidden">
                  {state.emptyMessage || "Select a Session or start a new one from the sidebar."}
                </p>
              </div>
            )}

          {state.hasResource && activeIsBg && (
            <div
              data-background-readonly="true"
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-neutral-200 bg-neutral-100/80 px-3.5 py-2.5 text-xs text-neutral-700"
            >
              <div className="flex min-w-0 items-center gap-2">
                <Eye className="h-3.5 w-3.5 shrink-0 text-neutral-500" aria-hidden="true" />
                <span className="break-words">
                  Read-only inspection view — headless background worker sessions do not accept
                  interactive chat input.
                </span>
              </div>
              {owningForegroundId && (
                <button
                  type="button"
                  onClick={() => onSelectSession(owningForegroundId)}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-neutral-300 bg-white px-2.5 py-1 text-[11px] font-medium text-neutral-800 hover:bg-neutral-50"
                >
                  <ArrowLeft className="h-3 w-3" />
                  <span>
                    {owningForegroundTitle
                      ? `Open owning session (${owningForegroundTitle})`
                      : `Open owning session (${owningForegroundId})`}
                  </span>
                </button>
              )}
            </div>
          )}

          <div id="resource" hidden={!state.hasResource} className="space-y-6">
            {backgroundTasks.length > 0 && (
              <section
                data-background-tasks="true"
                aria-label="Background tasks"
                className="rounded-xl border border-neutral-200/80 bg-white px-3.5 py-2.5 shadow-2xs"
              >
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
                    Background tasks
                  </h3>
                  <span className="text-[11px] text-neutral-400">{backgroundTasks.length}</span>
                </div>
                <ul className="space-y-1.5">
                  {backgroundTasks.map((task) => {
                    const taskTitle = getSessionTitle(task.metadata);
                    const sub = getSubagentMeta(task.metadata);
                    return (
                      <li key={task.session_id}>
                        <button
                          type="button"
                          data-background-task={task.session_id}
                          onClick={() => onSelectSession(task.session_id)}
                          className="flex w-full items-center justify-between gap-2 rounded-lg border border-neutral-200/70 bg-neutral-50/70 px-2.5 py-1.5 text-left text-xs text-neutral-700 transition-colors hover:bg-neutral-100"
                        >
                          <div className="min-w-0 flex-1">
                            <span className="truncate font-medium text-neutral-900">
                              {taskTitle ?? sub?.name ?? task.session_id}
                            </span>
                            {(sub?.name && taskTitle) && (
                              <span className="ml-1.5 text-[11px] text-neutral-400">
                                {sub.name}
                              </span>
                            )}
                          </div>
                          {task.execution_state && (
                            <span className="shrink-0 rounded bg-neutral-200/70 px-1.5 py-0.5 text-[10px] font-medium text-neutral-700">
                              {task.execution_state}
                            </span>
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </section>
            )}

            <section
              id="conversation"
              aria-label="Conversation"
              className="space-y-3.5"
            >
              {conversationItems.length === 0 && state.ephemeral.length === 0 ? (
                <div className="rounded-xl border border-dashed border-neutral-200 bg-white/60 px-4 py-6 text-center text-xs text-neutral-500">
                  {activeIsBg
                    ? "No activity recorded yet for this background worker session."
                    : "No messages yet. Send a prompt below to start the conversation."}
                </div>
              ) : (
                conversationItems.map((item) => {
                  if (item.kind === "user") {
                    const isPending = item.disposition !== null;
                    const isEditing = isPending && editingInboxId === item.eventId;
                    const isBusy = inboxActionBusyId === item.eventId;
                    const itemError =
                      inboxActionError?.eventId === item.eventId
                        ? inboxActionError.message
                        : null;

                    const handleSaveEdit = async () => {
                      if (!state.sessionId || isBusy) return;
                      setInboxActionBusyId(item.eventId);
                      setInboxActionError(null);
                      const result = await actions.updatePendingInput(
                        state.sessionId,
                        item.eventId,
                        editingInboxDraft,
                      );
                      setInboxActionBusyId(null);
                      if (result.ok) {
                        setEditingInboxId(null);
                        setEditingInboxDraft("");
                      } else if (result.error) {
                        setInboxActionError({ eventId: item.eventId, message: result.error });
                      }
                    };

                    const handleDeletePending = async () => {
                      if (!state.sessionId || isBusy) return;
                      setInboxActionBusyId(item.eventId);
                      setInboxActionError(null);
                      const result = await actions.deletePendingInput(
                        state.sessionId,
                        item.eventId,
                      );
                      setInboxActionBusyId(null);
                      if (!result.ok && result.error) {
                        setInboxActionError({ eventId: item.eventId, message: result.error });
                      }
                    };

                    return (
                      <div key={item.id} className="flex flex-col items-end gap-1">
                        <div className="max-w-[85%] rounded-2xl border border-neutral-200/80 bg-neutral-100/90 px-4 py-2.5 shadow-2xs">
                          {isEditing ? (
                            <div className="w-[min(32rem,70vw)] space-y-2">
                              <textarea
                                value={editingInboxDraft}
                                disabled={isBusy}
                                rows={3}
                                autoFocus
                                aria-label="Edit queued message"
                                onChange={(e) => setEditingInboxDraft(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === "Escape") {
                                    e.preventDefault();
                                    setEditingInboxId(null);
                                  } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                                    e.preventDefault();
                                    void handleSaveEdit();
                                  }
                                }}
                                className="w-full rounded-lg border border-neutral-300 bg-white px-2.5 py-2 text-xs text-neutral-900 focus:border-neutral-500 focus:outline-none"
                              />
                              <div className="flex items-center justify-end gap-1.5">
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => setEditingInboxId(null)}
                                  className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-[11px] font-medium text-neutral-600 hover:bg-neutral-50"
                                >
                                  Cancel
                                </button>
                                <button
                                  type="button"
                                  disabled={isBusy || editingInboxDraft.trim() === ""}
                                  onClick={() => void handleSaveEdit()}
                                  className="rounded-md bg-neutral-900 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-neutral-800 disabled:opacity-50"
                                >
                                  {isBusy ? "Saving…" : "Save"}
                                </button>
                              </div>
                            </div>
                          ) : (
                            <>
                              {item.content.trim().length > 0 && (
                                <MarkdownContent content={item.content} />
                              )}
                              <MessageAttachments blocks={item.attachments} />
                            </>
                          )}
                        </div>
                        {isPending && (
                          <div className="flex items-center gap-1.5">
                            <span
                              data-inbox-disposition={item.disposition}
                              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                                item.disposition === "queued"
                                  ? "border-amber-200 bg-amber-50 text-amber-800"
                                  : "border-neutral-200 bg-neutral-50 text-neutral-600"
                              }`}
                            >
                              <span
                                className={`h-1.5 w-1.5 rounded-full ${
                                  item.disposition === "queued"
                                    ? "bg-amber-500"
                                    : "bg-neutral-400"
                                }`}
                                aria-hidden="true"
                              />
                              {item.disposition === "queued" ? "Queued for next step" : "Pending"}
                            </span>
                            {!isEditing && (
                              <>
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  aria-label="Edit queued message"
                                  title="Edit queued message"
                                  onClick={() => {
                                    setInboxActionError(null);
                                    setEditingInboxId(item.eventId);
                                    setEditingInboxDraft(item.content);
                                  }}
                                  className="inline-flex h-5 items-center gap-1 rounded border border-neutral-200 bg-white px-1.5 text-[11px] text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900 disabled:opacity-50"
                                >
                                  <Pencil className="h-2.5 w-2.5" />
                                  Edit
                                </button>
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  aria-label="Delete queued message"
                                  title="Delete queued message"
                                  onClick={() => void handleDeletePending()}
                                  className="inline-flex h-5 items-center gap-1 rounded border border-neutral-200 bg-white px-1.5 text-[11px] text-neutral-600 hover:border-red-200 hover:bg-red-50 hover:text-red-700 disabled:opacity-50"
                                >
                                  <Trash2 className="h-2.5 w-2.5" />
                                  Delete
                                </button>
                              </>
                            )}
                          </div>
                        )}
                        {itemError && (
                          <p role="alert" className="text-[11px] text-red-600">
                            {itemError}
                          </p>
                        )}
                      </div>
                    );
                  }

                  if (item.kind === "assistant") {
                    if (item.outcome === "failed") {
                      return (
                        <div
                          key={item.id}
                          className="rounded-xl border border-red-200 bg-red-50/70 px-4 py-3 text-xs text-red-800"
                        >
                          <div className="mb-1 flex items-center gap-1.5 font-semibold">
                            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                            Model call failed
                          </div>
                          <p className="whitespace-pre-wrap break-words">
                            {item.error ?? "Unknown model error"}
                          </p>
                        </div>
                      );
                    }
                    return (
                      <article
                        key={item.id}
                        className="assistant-message group rounded-2xl border border-neutral-200/70 bg-white px-4 py-3 shadow-2xs"
                      >
                        {item.reasoning.length > 0 && (
                          <ReasoningBlock
                            callId={item.callId}
                            reasoning={item.reasoning}
                            expanded={Boolean(expandedReasoning[item.callId])}
                            onToggle={toggleReasoning}
                          />
                        )}
                        {item.content.length > 0 && <MarkdownContent content={item.content} />}
                        {item.canForkHere && state.sessionId !== null && !activeIsBg && (
                          <div className="mt-2 flex items-center justify-end border-t border-neutral-100 pt-1.5">
                            <button
                              type="button"
                              disabled={forkBusy}
                              data-fork-from-sequence={item.historyIndex}
                              onClick={() =>
                                actions.forkSession(state.sessionId!, {
                                  upToSequence: item.historyIndex,
                                })
                              }
                              aria-label={`Fork from sequence ${item.historyIndex}`}
                              title={`Fork a new session from checkpoint #${item.historyIndex}`}
                              className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-neutral-500 transition-colors hover:bg-neutral-100 hover:text-neutral-900 disabled:opacity-40"
                            >
                              <GitBranch className="h-3 w-3" />
                              <span>Fork from here</span>
                            </button>
                          </div>
                        )}
                      </article>
                    );
                  }

                  if (item.kind === "tool") {
                    return (
                      <ToolCallRow
                        key={item.id}
                        item={item}
                        progress={toolProgressByCallId.get(item.callId)}
                        durationMs={state.snapshot?.usage?.tool_durations_ms[item.callId]}
                      />
                    );
                  }

                  if (item.kind === "turn_limit") {
                    return (
                      <div
                        key={item.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-900"
                      >
                        <div className="flex items-center gap-2">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                          <span>
                            {item.limit !== null
                              ? `Turn limit reached (${item.limit} operations). Click Resume or send a new message to continue.`
                              : "Turn limit reached. Click Resume or send a new message to continue."}
                          </span>
                        </div>
                        {!activeIsBg && (
                          <button
                            type="button"
                            disabled={inputLocked}
                            onClick={() => actions.submitInput("resume")}
                            className="inline-flex items-center gap-1 rounded-md border border-amber-300 bg-white px-2.5 py-1 text-[11px] font-medium text-amber-900 hover:bg-amber-50 disabled:opacity-40"
                          >
                            <Play className="h-3 w-3" />
                            Resume session
                          </button>
                        )}
                      </div>
                    );
                  }

                  if (item.kind === "cancelled") {
                    return (
                      <div
                        key={item.id}
                        data-turn-cancelled="true"
                        className="flex flex-wrap items-center gap-2 rounded-xl border border-neutral-200 bg-neutral-100/80 px-3.5 py-2 text-xs text-neutral-700"
                      >
                        <Square className="h-3 w-3 shrink-0 fill-neutral-500 text-neutral-500" />
                        <span className="font-medium text-neutral-800">Turn cancelled</span>
                        <span className="break-words text-neutral-600">{item.reason}</span>
                      </div>
                    );
                  }

                  if (item.kind === "config_updated") {
                    const parts: string[] = [];
                    if (item.modelName) parts.push(item.modelName);
                    if (item.reasoningEffort) parts.push(`reasoning: ${item.reasoningEffort}`);
                    if (item.contextWindowTokens !== null) {
                      parts.push(`context: ${item.contextWindowTokens.toLocaleString()}`);
                    }
                    if (item.maxOperationsPerRun !== null) {
                      parts.push(`max ops: ${item.maxOperationsPerRun}`);
                    }
                    return (
                      <div
                        key={item.id}
                        data-config-updated="true"
                        className="flex flex-wrap items-center gap-2 rounded-lg border border-neutral-200/80 bg-neutral-50 px-3 py-1.5 text-xs text-neutral-600"
                      >
                        <Sparkles className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
                        <span className="font-medium text-neutral-700">Config updated</span>
                        <span className="font-mono-code break-all text-[11px] text-neutral-500">
                          {parts.join(" · ") || "Updated"}
                        </span>
                      </div>
                    );
                  }

                  if (item.kind === "binding_updated") {
                    return (
                      <div
                        key={item.id}
                        data-binding-updated="true"
                        className="flex flex-wrap items-center gap-2 rounded-lg border border-neutral-200/80 bg-neutral-50 px-3 py-1.5 text-xs text-neutral-600"
                      >
                        <Wrench className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
                        <span className="font-medium text-neutral-700">Binding updated</span>
                        <span className="font-mono-code break-all text-[11px] text-neutral-500">
                          {item.extensionIds.length > 0
                            ? item.extensionIds.join(", ")
                            : "Cleared extension overrides"}
                        </span>
                      </div>
                    );
                  }

                  if (item.kind === "external") {
                    return (
                      <div
                        key={item.id}
                        className="flex items-center gap-2 rounded-lg border border-neutral-200/80 bg-neutral-50 px-3 py-1.5 text-xs text-neutral-600"
                      >
                        <Bell className="h-3.5 w-3.5 shrink-0 text-neutral-400" />
                        <span className="font-medium text-neutral-800">{item.source}</span>
                        <span className="font-mono-code text-[11px] text-neutral-500">
                          {item.name}
                        </span>
                      </div>
                    );
                  }

                  return (
                    <div
                      key={item.id}
                      className="flex items-center gap-2 rounded-lg border border-amber-200/70 bg-amber-50/50 px-3 py-1.5 text-xs text-amber-800"
                    >
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
                      <span className="break-words">{`Attempt failed (${item.callId}): ${item.reason}`}</span>
                    </div>
                  );
                })
              )}
            </section>

            <section
              id="ephemeral-panel"
              hidden={state.ephemeral.length === 0}
              aria-label="Live progress"
              className="space-y-2.5"
            >
              <ol id="ephemeral" className="space-y-2.5">
                {state.ephemeral.map((entry) => {
                  if (entry.kind === "model_delta") {
                    const split = splitReasoningContent(entry.text, entry.reasoning);
                    return (
                      <li
                        key={entry.call_id}
                        data-call-id={entry.call_id}
                        data-kind={entry.kind}
                        className="rounded-2xl border border-neutral-200/80 bg-white px-4 py-3 shadow-2xs"
                      >
                        <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-neutral-500">
                          <Sparkles className="h-3 w-3 animate-pulse text-amber-500" />
                          <span>Streaming…</span>
                        </div>
                        {split.reasoning.length > 0 && (
                          <ReasoningBlock
                            callId={entry.call_id}
                            reasoning={split.reasoning}
                            streaming={split.isStreamingReasoning || split.content.length === 0}
                            expanded={Boolean(expandedReasoning[entry.call_id])}
                            onToggle={toggleReasoning}
                          />
                        )}
                        <div className="ephemeral-text">
                          <MarkdownContent content={split.content} />
                        </div>
                      </li>
                    );
                  }

                  const parts: string[] = [];
                  if (entry.text) parts.push(entry.text);
                  if (entry.data !== null && entry.data !== undefined) {
                    parts.push(JSON.stringify(entry.data, null, 2));
                  }
                  return (
                    <li
                      key={entry.call_id}
                      data-call-id={entry.call_id}
                      data-kind={entry.kind}
                      className="space-y-1 rounded-lg border border-sky-200/80 bg-sky-50/40 px-3 py-2"
                    >
                      <span className="ephemeral-meta flex items-center gap-1.5 text-[11px] font-medium text-sky-800">
                        <Wrench className="h-3 w-3 animate-pulse" />
                        {`${entry.kind} · ${entry.call_id}`}
                      </span>
                      <pre className="ephemeral-text font-mono-code overflow-x-auto whitespace-pre-wrap break-words text-xs text-neutral-800">
                        {parts.join("\n")}
                      </pre>
                    </li>
                  );
                })}
              </ol>
            </section>
          </div>

          {/* Inline Inquiry & Tool-Approval Cards (mounted outside #resource to retain focus on refresh) */}
          <InquiryPanel state={state} actions={actions.inquiry} onInspectSession={onSelectSession} />
          </div>
        )}
      </div>

      {!activeIsBg && (isNewSessionPage || state.sessionId !== null) && (
        <section
          id="input-panel"
          data-mode={isNewSessionPage ? "new-session" : "conversation"}
          aria-label={isNewSessionPage ? "New Session composer" : "Session input"}
          className={`shrink-0 bg-[#fafaf9] px-4 transition-colors duration-300 ${
            isNewSessionPage ? "py-2" : "border-t border-neutral-200/70 py-3"
          }`}
        >
          <div
            className={`mx-auto w-full space-y-2.5 transition-[max-width] duration-300 ${
              isNewSessionPage ? "max-w-2xl" : "max-w-3xl"
            }`}
          >
            {!isNewSessionPage && state.configError && (
              <div
                role="alert"
                data-config-error="true"
                className="flex items-center gap-2 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800"
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-red-600" />
                <span className="break-words">{state.configError}</span>
              </div>
            )}
            <form
              id="message-form"
              onSubmit={handleMessageSubmit}
              className={`rounded-2xl border border-neutral-200 bg-white p-2.5 transition-all focus-within:border-neutral-400 ${
                isNewSessionPage ? "shadow-sm" : "shadow-xs"
              }`}
            >
              <ComposerAttachmentChips
                attachments={draftAttachments}
                disabled={isNewSessionPage ? createLocked || !creation : inputLocked}
                onRemove={(id) => {
                  setAttachmentError("");
                  if (isNewSessionPage) {
                    actions.removeCreationAttachment(id);
                  } else {
                    actions.removeInputAttachment(id);
                  }
                }}
              />
              {attachmentError && (
                <p
                  role="alert"
                  data-attachment-error="true"
                  className="mb-2 rounded-lg border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs text-red-800"
                >
                  {attachmentError}
                </p>
              )}
              <input
                ref={fileInputRef}
                id="attachment-input"
                type="file"
                multiple
                accept="image/png,image/jpeg,image/gif,image/webp,text/*,.md,.json,.py,.ts,.tsx,.js,.jsx,.css,.html,.yml,.yaml,.toml,.csv,.txt,.log,.diff,.patch"
                onChange={(event) => void handleFileChange(event)}
                className="sr-only"
              />
              <label htmlFor="message" className="sr-only">
                User message
              </label>
              <div
                className={`composer-grow max-h-44 ${
                  isNewSessionPage ? "min-h-[3.25rem]" : "min-h-[2.5rem]"
                }`}
                data-replicated-value={
                  isNewSessionPage ? (creation?.prompt ?? "") : (input?.draft ?? "")
                }
              >
                <textarea
                  ref={composerRef}
                  id="message"
                  rows={isNewSessionPage ? 2 : 1}
                  required={draftAttachments.length === 0}
                  disabled={isNewSessionPage ? createLocked || !creation : inputLocked}
                  value={isNewSessionPage ? (creation?.prompt ?? "") : (input?.draft ?? "")}
                  onChange={(e) => {
                    if (isNewSessionPage) {
                      actions.setCreationPrompt(e.target.value);
                    } else {
                      actions.setInputDraft(e.target.value);
                    }
                  }}
                  onKeyDown={handleComposerKeyDown}
                  placeholder={
                    isNewSessionPage
                      ? "What would you like to work on? (Enter to start, Shift+Enter for newline)"
                      : isRunning
                        ? "Send a follow-up to steer or queue… (Enter to send, Shift+Enter for newline)"
                        : "Message this Session… (Enter to send, Shift+Enter for newline)"
                  }
                  className={`max-h-44 w-full bg-transparent px-2 py-1 text-sm leading-relaxed text-neutral-900 placeholder:text-neutral-400 focus:outline-none disabled:cursor-not-allowed disabled:opacity-50 ${
                    isNewSessionPage ? "min-h-[3.25rem]" : "min-h-[2.5rem]"
                  }`}
                />
              </div>

              <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 px-1">
                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  {isNewSessionPage ? (
                    <ModelPicker
                      groups={modelGroups}
                      selectedModel={selectedModel}
                      reasoningEffort={creation?.reasoning_effort ?? null}
                      contextWindowTokens={creation?.context_window_tokens ?? null}
                      statusMessage={
                        creation && creation.models.length === 0 ? creation.modelMessage : ""
                      }
                      disabled={createLocked || !creation || creation.models.length === 0}
                      onSelectModel={actions.setCreationModel}
                      onSelectReasoning={actions.setCreationReasoning}
                      onSelectContextWindow={actions.setCreationContextWindow}
                    />
                  ) : (
                    state.snapshot !== null &&
                    state.sessionId !== null && (
                      <ModelPicker
                        groups={modelGroups}
                        selectedModel={activeSessionModel}
                        reasoningEffort={state.snapshot.config.model.reasoning_effort}
                        contextWindowTokens={state.snapshot.config.model.context_window_tokens}
                        statusMessage={
                          creation && creation.models.length === 0 ? creation.modelMessage : ""
                        }
                        disabled={state.configUpdating || modelResources.length === 0}
                        onSelectModel={(modelName) =>
                          actions.updateSessionConfig(state.sessionId!, { model: modelName })
                        }
                        onSelectReasoning={(effort) =>
                          actions.updateSessionConfig(state.sessionId!, {
                            reasoning_effort: effort,
                          })
                        }
                        onSelectContextWindow={(tokens) =>
                          actions.updateSessionConfig(state.sessionId!, {
                            context_window_tokens: tokens,
                          })
                        }
                      />
                    )
                  )}
                  {queuedCount > 0 && (
                    <span
                      data-queued-count={queuedCount}
                      className="inline-flex items-center gap-1.5 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-800"
                    >
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-500" aria-hidden="true" />
                      {queuedCount === 1
                        ? "1 follow-up queued"
                        : `${queuedCount} follow-ups queued`}
                    </span>
                  )}
                </div>

                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    id="attach-files"
                    type="button"
                    aria-label="Attach files"
                    title="Attach text, code, or image files"
                    disabled={isNewSessionPage ? createLocked || !creation : inputLocked}
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-neutral-200 bg-white text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Paperclip className="h-3.5 w-3.5" />
                  </button>
                  {showStop && (
                    <button
                      id="cancel"
                      type="button"
                      aria-label="Stop running turn"
                      disabled={state.cancelling}
                      onClick={actions.cancelActiveSession}
                      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 px-2.5 text-xs font-medium text-red-700 hover:bg-red-100 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      <Square className="h-3 w-3 fill-current" />
                      {state.cancelling ? "Stopping…" : "Stop"}
                    </button>
                  )}
                  {showResume && (
                    <button
                      id="resume"
                      type="button"
                      disabled={inputLocked}
                      onClick={() => actions.submitInput("resume")}
                      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      <Play className="h-3 w-3" />
                      Resume
                    </button>
                  )}
                  <button
                    id="send"
                    type="submit"
                    aria-label="Send message"
                    disabled={
                      isNewSessionPage
                        ? createLocked ||
                          !creation ||
                          !creation.model ||
                          !creation.models.includes(creation.model) ||
                          (creation.prompt.trim().length === 0 && creation.attachments.length === 0)
                        : inputLocked ||
                          ((input?.draft ?? "").trim().length === 0 &&
                            (input?.attachments.length ?? 0) === 0)
                    }
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <ArrowUp className="h-3.5 w-3.5" />
                    Send
                  </button>
                </div>
              </div>
            </form>

            <p
              id="create-status"
              aria-live="polite"
              data-state={createAttemptState}
              className={
                isNewSessionPage
                  ? "px-1 text-xs leading-relaxed break-words text-neutral-600 empty:hidden"
                  : "sr-only"
              }
            >
              {state.createValidationError || createAttempt?.message || ""}
            </p>

            {isNewSessionPage && showCreateRetry && (
              <div className="flex flex-wrap items-center gap-1.5 px-1">
                <button
                  id="retry-create"
                  type="button"
                  onClick={() => actions.retryWrite("create")}
                  className="rounded-lg bg-neutral-900 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-neutral-800"
                >
                  Retry original creation
                </button>
                <button
                  id="edit-create"
                  type="button"
                  onClick={() => actions.editWrite("create")}
                  className="rounded-lg border border-neutral-200 bg-white px-2.5 py-1.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                >
                  Edit creation
                </button>
              </div>
            )}

            {isNewSessionPage && createAttempt && (
              <pre
                id="create-payload"
                className="font-mono-code max-h-28 overflow-auto rounded-lg border border-neutral-200 bg-neutral-50 p-2 text-[10px] text-neutral-700"
              >
                {formatRequestDescriptor(createAttempt.request)}
              </pre>
            )}

            {!isNewSessionPage && showInputRetry && inputAttempt && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs text-amber-900">
                <span className="min-w-0 flex-1 break-words">{inputAttempt.message}</span>
                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    id="retry-input"
                    type="button"
                    onClick={() => actions.retryWrite("input")}
                    className="rounded-md bg-neutral-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-neutral-800"
                  >
                    Retry original input
                  </button>
                  <button
                    id="edit-input"
                    type="button"
                    onClick={() => actions.editWrite("input")}
                    className="rounded-md border border-neutral-200 bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                  >
                    Edit as new input
                  </button>
                </div>
              </div>
            )}

            {!isNewSessionPage && (
              <p
                id="new-input-warning"
                hidden={!input?.warning}
                className="px-1 text-xs text-amber-800"
              >
                A new input gets a new ID and may repeat work already accepted. Use Retry original
                input to keep the same ID.
              </p>
            )}
          </div>
        </section>
      )}

      <div
        aria-hidden="true"
        className={`composer-bottom-spacer ${isNewSessionPage ? "grow" : "grow-0"}`}
      />
        </>
      )}
    </section>
  );
}
