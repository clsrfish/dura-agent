import {
  AlertTriangle,
  ArrowUpRight,
  Check,
  Cpu,
  Globe,
  Play,
  Puzzle,
  RefreshCw,
  RotateCcw,
  Settings,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type {
  ExtensionActionResource,
  ExtensionResource,
  InvokeExtensionActionResult,
  JsonObject,
  UpdateExtensionResult,
} from "../api/types";
import { buildDefaultObjectFromSchema } from "../state/extensions";
import { SchemaForm } from "./SchemaForm";

export type SettingsSection = "connection" | "providers" | "tools" | "extensions";

export interface SettingsModalProps {
  open: boolean;
  connected: boolean;
  serviceUrl: string;
  statusLabel: string;
  initialSection?: SettingsSection;
  onClose: () => void;
  onRefreshConnection: () => void;
  onDisconnectConnection: () => void;
  onListExtensions: (signal: AbortSignal) => Promise<ExtensionResource[]>;
  onUpdateExtension: (
    extensionId: string,
    payload: { enabled?: boolean; config?: JsonObject },
    signal: AbortSignal,
  ) => Promise<UpdateExtensionResult>;
  onInvokeExtensionAction?: (
    extensionId: string,
    action: string,
    args: JsonObject,
    signal: AbortSignal,
  ) => Promise<InvokeExtensionActionResult>;
}

const STATUS_BADGE: Record<ExtensionResource["status"], string> = {
  active: "bg-emerald-50 text-emerald-700 border-emerald-200/80",
  disabled: "bg-neutral-100 text-neutral-600 border-neutral-200",
  missing: "bg-amber-50 text-amber-800 border-amber-200/80",
};

interface ExtensionConfigCardProps {
  extension: ExtensionResource;
  showHeader?: boolean;
  onJumpToExtension?: (extensionId: string) => void;
  onSave: (extensionId: string, payload: { enabled?: boolean; config?: JsonObject }) => Promise<void>;
}

function ExtensionConfigCard({
  extension,
  showHeader = true,
  onJumpToExtension,
  onSave,
}: ExtensionConfigCardProps) {
  const [draft, setDraft] = useState<JsonObject>(() => ({ ...extension.config }));
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setDraft({ ...extension.config });
  }, [extension.id, extension.config]);

  const dirty = JSON.stringify(draft) !== JSON.stringify(extension.config);

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave(extension.id, { config: draft });
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="rounded-lg border border-neutral-200 bg-white">
      {showHeader && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-100 px-4 py-3">
          <div className="flex items-center gap-2">
            <span className="font-mono-code text-xs font-semibold text-neutral-900">
              {extension.id}
            </span>
            {extension.version && (
              <span className="font-mono-code text-[11px] text-neutral-400">
                v{extension.version}
              </span>
            )}
            <span
              className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${STATUS_BADGE[extension.status]}`}
            >
              {extension.status}
            </span>
            {extension.pending_restart && (
              <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                Pending restart
              </span>
            )}
          </div>
          {onJumpToExtension && (
            <button
              type="button"
              onClick={() => onJumpToExtension(extension.id)}
              className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
            >
              <span>Manage extension</span>
              <ArrowUpRight className="h-3 w-3" />
            </button>
          )}
        </div>
      )}
      <div className="p-4">
        <SchemaForm
          schema={extension.config_schema}
          value={draft}
          disabled={saving || extension.status === "missing"}
          idPrefix={`cfg-${extension.id}`}
          onChange={setDraft}
        />
      </div>
      {extension.status !== "missing" && (
        <div className="flex items-center justify-end gap-2 border-t border-neutral-100 bg-neutral-50/50 px-4 py-2.5">
          <button
            type="button"
            disabled={saving}
            onClick={() => setDraft({ ...extension.defaults })}
            className="inline-flex h-7 items-center gap-1 rounded-md border border-neutral-200 bg-white px-2.5 text-[11px] font-medium text-neutral-600 hover:bg-neutral-50 disabled:opacity-50"
          >
            <RotateCcw className="h-3 w-3" />
            Defaults
          </button>
          <button
            type="button"
            disabled={saving || !dirty}
            onClick={() => void handleSave()}
            className="inline-flex h-7 items-center gap-1 rounded-md bg-neutral-900 px-3 text-[11px] font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
          >
            <Check className="h-3 w-3" />
            {saving ? "Saving…" : "Save"}
          </button>
        </div>
      )}
    </section>
  );
}

interface ExtensionActionRunnerProps {
  extensionId: string;
  action: ExtensionActionResource;
  onInvoke: (
    extensionId: string,
    action: string,
    args: JsonObject,
    signal: AbortSignal,
  ) => Promise<InvokeExtensionActionResult>;
}

function ExtensionActionRunner({ extensionId, action, onInvoke }: ExtensionActionRunnerProps) {
  const [args, setArgs] = useState<JsonObject>(() =>
    buildDefaultObjectFromSchema(action.input_schema),
  );
  const [running, setRunning] = useState(false);
  const [output, setOutput] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    const controller = new AbortController();
    try {
      const res = await onInvoke(extensionId, action.name, args, controller.signal);
      setOutput(JSON.stringify(res.result, null, 2));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="rounded-lg border border-neutral-200 bg-white p-3.5">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="font-mono-code text-xs font-semibold text-neutral-900">{action.name}</p>
          {action.description && (
            <p className="mt-0.5 text-[11px] text-neutral-500">{action.description}</p>
          )}
        </div>
        <button
          type="button"
          disabled={running}
          onClick={() => void handleRun()}
          className="inline-flex h-7 shrink-0 items-center gap-1 rounded-md bg-neutral-900 px-2.5 text-[11px] font-medium text-white hover:bg-neutral-800 disabled:opacity-50"
        >
          <Play className="h-3 w-3" />
          {running ? "Running…" : "Run"}
        </button>
      </div>
      {action.input_schema.properties && Object.keys(action.input_schema.properties).length > 0 && (
        <div className="mt-3 border-t border-neutral-100 pt-3">
          <SchemaForm
            schema={action.input_schema}
            value={args}
            disabled={running}
            idPrefix={`action-${extensionId}-${action.name}`}
            emptyText="No input arguments."
            onChange={setArgs}
          />
        </div>
      )}
      {error && (
        <p className="mt-2.5 rounded-md border border-red-200 bg-red-50 px-2.5 py-1.5 text-[11px] text-red-700">
          {error}
        </p>
      )}
      {output !== null && (
        <pre className="font-mono-code mt-2.5 max-h-48 overflow-auto rounded-md border border-neutral-200 bg-neutral-50 p-2.5 text-[11px] text-neutral-800">
          {output}
        </pre>
      )}
    </div>
  );
}

export function SettingsModal({
  open,
  connected,
  serviceUrl,
  statusLabel,
  initialSection = "providers",
  onClose,
  onRefreshConnection,
  onDisconnectConnection,
  onListExtensions,
  onUpdateExtension,
  onInvokeExtensionAction,
}: SettingsModalProps) {
  const [section, setSection] = useState<SettingsSection>(initialSection);
  const [extensions, setExtensions] = useState<ExtensionResource[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [draftConfig, setDraftConfig] = useState<JsonObject>({});
  const [saving, setSaving] = useState(false);

  const selected = useMemo(
    () => extensions.find((item) => item.id === selectedId) ?? null,
    [extensions, selectedId],
  );

  const providerExtensions = useMemo(
    () => extensions.filter((ext) => (ext.capabilities?.providers?.length ?? 0) > 0),
    [extensions],
  );

  const approvalExtensions = useMemo(
    () =>
      extensions.filter(
        (ext) =>
          ext.id === "builtin" ||
          (ext.capabilities?.interceptors ?? []).some((name) => name.includes("approval")),
      ),
    [extensions],
  );

  const aggregatedTools = useMemo(() => {
    const items: { tool: string; extensionId: string; status: ExtensionResource["status"] }[] = [];
    for (const ext of extensions) {
      for (const tool of ext.capabilities?.tools ?? []) {
        items.push({ tool, extensionId: ext.id, status: ext.status });
      }
    }
    return items;
  }, [extensions]);

  const loadExtensions = useCallback(
    async (signal: AbortSignal) => {
      if (!connected) return;
      setLoading(true);
      setError(null);
      try {
        const list = await onListExtensions(signal);
        setExtensions(list);
        setSelectedId((prev) => {
          if (prev && list.some((item) => item.id === prev)) return prev;
          return list[0]?.id ?? null;
        });
      } catch (err) {
        if (signal.aborted) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    },
    [connected, onListExtensions],
  );

  useEffect(() => {
    if (!open) return;
    setNotice(null);
    const controller = new AbortController();
    void loadExtensions(controller.signal);
    return () => controller.abort();
  }, [open, loadExtensions]);

  useEffect(() => {
    if (selected) {
      setDraftConfig({ ...selected.config });
    } else {
      setDraftConfig({});
    }
  }, [selected]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const applyUpdate = async (
    extensionId: string,
    payload: { enabled?: boolean; config?: JsonObject },
  ) => {
    setError(null);
    setNotice(null);
    const controller = new AbortController();
    try {
      const result = await onUpdateExtension(extensionId, payload, controller.signal);
      if (result.removed) {
        setExtensions((prev) => {
          const next = prev.filter((item) => item.id !== extensionId);
          setSelectedId((cur) => (cur === extensionId ? (next[0]?.id ?? null) : cur));
          return next;
        });
        setNotice(`Removed missing extension "${extensionId}".`);
      } else if (result.extension) {
        const updated = result.extension;
        setExtensions((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
        setNotice(
          result.restart_required
            ? `Saved "${updated.id}". Restart the Runtime service for changes to take effect.`
            : `Saved "${updated.id}".`,
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSaveSelected = async () => {
    if (!selected) return;
    setSaving(true);
    try {
      await applyUpdate(selected.id, { config: draftConfig });
    } finally {
      setSaving(false);
    }
  };

  const handleToggleEnabled = async (ext: ExtensionResource) => {
    setSaving(true);
    try {
      await applyUpdate(ext.id, { enabled: !ext.enabled });
    } finally {
      setSaving(false);
    }
  };

  const handleRemoveMissing = async (ext: ExtensionResource) => {
    setSaving(true);
    try {
      await applyUpdate(ext.id, { enabled: false });
    } finally {
      setSaving(false);
    }
  };

  const jumpToExtension = (extensionId: string) => {
    setSelectedId(extensionId);
    setSection("extensions");
  };

  const dirty = selected
    ? JSON.stringify(draftConfig) !== JSON.stringify(selected.config)
    : false;

  const navItemClass = (active: boolean) =>
    `flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left text-xs font-medium transition-colors ${
      active
        ? "bg-neutral-900 text-white"
        : "text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
    }`;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Settings"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4 backdrop-blur-[1px]"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex h-[min(86vh,720px)] w-full max-w-5xl flex-col overflow-hidden rounded-xl border border-neutral-200 bg-white shadow-2xl">
        <header className="flex h-12 shrink-0 items-center justify-between border-b border-neutral-200 px-4">
          <div className="flex items-center gap-2">
            <Settings className="h-4 w-4 text-neutral-700" />
            <h2 className="text-sm font-semibold text-neutral-900">Settings</h2>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-label="Refresh settings"
              disabled={loading}
              onClick={() => {
                const controller = new AbortController();
                void loadExtensions(controller.signal);
              }}
              className="inline-flex h-7 w-7 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900 disabled:opacity-40"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              aria-label="Close settings"
              onClick={onClose}
              className="inline-flex h-7 w-7 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </header>

        <div className="flex min-h-0 flex-1 overflow-hidden">
          <nav
            aria-label="Settings sections"
            className="flex w-52 shrink-0 flex-col gap-5 border-r border-neutral-200 bg-neutral-50/70 p-3"
          >
            <div className="space-y-1">
              <p className="px-2.5 pb-1 text-[10px] font-semibold tracking-wider text-neutral-400 uppercase">
                Capabilities
              </p>
              <button
                type="button"
                onClick={() => setSection("providers")}
                className={navItemClass(section === "providers")}
              >
                <span className="flex items-center gap-2">
                  <Cpu className="h-3.5 w-3.5" />
                  Providers
                </span>
                <span className="text-[10px] opacity-70">{providerExtensions.length}</span>
              </button>
              <button
                type="button"
                onClick={() => setSection("tools")}
                className={navItemClass(section === "tools")}
              >
                <span className="flex items-center gap-2">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Tools & Approval
                </span>
                <span className="text-[10px] opacity-70">{aggregatedTools.length}</span>
              </button>
              <button
                type="button"
                onClick={() => setSection("connection")}
                className={navItemClass(section === "connection")}
              >
                <span className="flex items-center gap-2">
                  <Globe className="h-3.5 w-3.5" />
                  Connection
                </span>
              </button>
            </div>

            <div className="space-y-1">
              <p className="px-2.5 pb-1 text-[10px] font-semibold tracking-wider text-neutral-400 uppercase">
                Manage
              </p>
              <button
                type="button"
                onClick={() => setSection("extensions")}
                className={navItemClass(section === "extensions")}
              >
                <span className="flex items-center gap-2">
                  <Puzzle className="h-3.5 w-3.5" />
                  Extensions
                </span>
                <span className="text-[10px] opacity-70">{extensions.length}</span>
              </button>
            </div>
          </nav>

          <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[#fafaf9]">
            {(error || notice) && (
              <div className="shrink-0 space-y-2 border-b border-neutral-200 bg-white px-5 py-3">
                {error && (
                  <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                    {error}
                  </div>
                )}
                {notice && (
                  <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
                    {notice}
                  </div>
                )}
              </div>
            )}

            {section === "connection" && (
              <div className="flex-1 overflow-y-auto p-5">
                <div className="mx-auto max-w-2xl space-y-4">
                  <div>
                    <h3 className="text-sm font-semibold text-neutral-900">Runtime Connection</h3>
                    <p className="mt-0.5 text-xs text-neutral-500">
                      Active DuraAgent Service endpoint and session status.
                    </p>
                  </div>
                  <div className="rounded-lg border border-neutral-200 bg-white p-4 space-y-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-neutral-500">Service URL</span>
                      <span className="font-mono-code text-neutral-900">{serviceUrl}</span>
                    </div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-neutral-500">Status</span>
                      <span className="font-medium text-neutral-900">{statusLabel}</span>
                    </div>
                    <div className="flex items-center justify-end gap-2 border-t border-neutral-100 pt-3">
                      <button
                        type="button"
                        onClick={onRefreshConnection}
                        className="inline-flex h-8 items-center gap-1.5 rounded-md border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                      >
                        <RefreshCw className="h-3.5 w-3.5" />
                        Refresh
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          onDisconnectConnection();
                          onClose();
                        }}
                        className="inline-flex h-8 items-center gap-1.5 rounded-md border border-red-200 bg-white px-3 text-xs font-medium text-red-700 hover:bg-red-50"
                      >
                        Disconnect
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {section === "providers" && (
              <div className="flex-1 overflow-y-auto p-5">
                <div className="mx-auto max-w-2xl space-y-4">
                  <div>
                    <h3 className="text-sm font-semibold text-neutral-900">Model Providers</h3>
                    <p className="mt-0.5 text-xs text-neutral-500">
                      Aggregated across all extensions contributing LLM providers.
                    </p>
                  </div>
                  {loading && providerExtensions.length === 0 ? (
                    <p className="text-xs text-neutral-400">Loading providers…</p>
                  ) : providerExtensions.length === 0 ? (
                    <p className="rounded-lg border border-dashed border-neutral-200 bg-white p-6 text-center text-xs text-neutral-500">
                      No provider extensions are currently active.
                    </p>
                  ) : (
                    providerExtensions.map((ext) => (
                      <ExtensionConfigCard
                        key={ext.id}
                        extension={ext}
                        onJumpToExtension={jumpToExtension}
                        onSave={applyUpdate}
                      />
                    ))
                  )}
                </div>
              </div>
            )}

            {section === "tools" && (
              <div className="flex-1 overflow-y-auto p-5">
                <div className="mx-auto max-w-2xl space-y-5">
                  <div>
                    <h3 className="text-sm font-semibold text-neutral-900">Tools & Approval</h3>
                    <p className="mt-0.5 text-xs text-neutral-500">
                      All tools exposed across active extensions alongside tool approval policies.
                    </p>
                  </div>

                  <section className="rounded-lg border border-neutral-200 bg-white p-4">
                    <div className="mb-2.5 flex items-center justify-between">
                      <h4 className="text-xs font-semibold text-neutral-800">Available Tools</h4>
                      <span className="text-[11px] text-neutral-400">
                        {aggregatedTools.length} total
                      </span>
                    </div>
                    {aggregatedTools.length === 0 ? (
                      <p className="text-xs text-neutral-400">No tools registered.</p>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {aggregatedTools.map(({ tool, extensionId }) => (
                          <button
                            key={`${extensionId}-${tool}`}
                            type="button"
                            onClick={() => jumpToExtension(extensionId)}
                            className="inline-flex items-center gap-1.5 rounded-md border border-neutral-200 bg-neutral-50 px-2 py-1 text-xs hover:border-neutral-300 hover:bg-neutral-100"
                          >
                            <span className="font-mono-code font-medium text-neutral-800">
                              {tool}
                            </span>
                            <span className="rounded bg-white px-1 py-0.5 text-[10px] text-neutral-500">
                              {extensionId}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </section>

                  {approvalExtensions.length > 0 && (
                    <div className="space-y-3">
                      <h4 className="text-xs font-semibold text-neutral-800">Approval Policy</h4>
                      {approvalExtensions.map((ext) => (
                        <ExtensionConfigCard
                          key={ext.id}
                          extension={ext}
                          onJumpToExtension={jumpToExtension}
                          onSave={applyUpdate}
                        />
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            {section === "extensions" && (
              <div className="flex min-h-0 flex-1 overflow-hidden">
                <aside className="flex w-60 shrink-0 flex-col border-r border-neutral-200 bg-white">
                  <div className="flex-1 overflow-y-auto p-2">
                    {loading && extensions.length === 0 ? (
                      <p className="px-2 py-6 text-center text-xs text-neutral-400">
                        Loading extensions…
                      </p>
                    ) : extensions.length === 0 ? (
                      <p className="px-2 py-6 text-center text-xs text-neutral-400">
                        No extensions installed.
                      </p>
                    ) : (
                      <ul className="space-y-1">
                        {extensions.map((ext) => {
                          const isSelected = ext.id === selectedId;
                          return (
                            <li key={ext.id}>
                              <button
                                type="button"
                                onClick={() => {
                                  setSelectedId(ext.id);
                                  setNotice(null);
                                  setError(null);
                                }}
                                className={`flex w-full flex-col gap-1 rounded-lg px-2.5 py-2 text-left transition-colors ${
                                  isSelected
                                    ? "bg-neutral-100 text-neutral-900"
                                    : "text-neutral-700 hover:bg-neutral-50"
                                }`}
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <span className="font-mono-code truncate text-xs font-medium">
                                    {ext.id}
                                  </span>
                                  <span
                                    className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-medium ${STATUS_BADGE[ext.status]}`}
                                  >
                                    {ext.status}
                                  </span>
                                </div>
                                <div className="flex items-center justify-between text-[10px] text-neutral-400">
                                  <span>{ext.version ? `v${ext.version}` : "uninstalled"}</span>
                                  {ext.pending_restart && (
                                    <span className="font-medium text-amber-600">
                                      restart required
                                    </span>
                                  )}
                                </div>
                              </button>
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </div>
                </aside>

                <section className="flex min-h-0 flex-1 flex-col overflow-hidden bg-white">
                  {!selected ? (
                    <div className="flex flex-1 items-center justify-center p-6 text-xs text-neutral-400">
                      Select an extension to view or configure its settings.
                    </div>
                  ) : (
                    <>
                      <div className="shrink-0 border-b border-neutral-100 px-5 py-4">
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <div>
                            <div className="flex items-center gap-2">
                              <h3 className="font-mono-code text-sm font-semibold text-neutral-900">
                                {selected.id}
                              </h3>
                              {selected.version && (
                                <span className="font-mono-code text-xs text-neutral-400">
                                  v{selected.version}
                                </span>
                              )}
                              <span
                                className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${STATUS_BADGE[selected.status]}`}
                              >
                                {selected.status}
                              </span>
                            </div>
                            {selected.capabilities && (
                              <div className="mt-2 flex flex-wrap gap-1.5">
                                {selected.capabilities.providers?.map((p) => (
                                  <span
                                    key={`prov-${p}`}
                                    className="font-mono-code rounded bg-blue-50 px-1.5 py-0.5 text-[10px] text-blue-700"
                                  >
                                    provider:{p}
                                  </span>
                                ))}
                                {selected.capabilities.tools?.map((t) => (
                                  <span
                                    key={`tool-${t}`}
                                    className="font-mono-code rounded bg-neutral-100 px-1.5 py-0.5 text-[10px] text-neutral-600"
                                  >
                                    tool:{t}
                                  </span>
                                ))}
                                {selected.capabilities.interceptors?.map((ic) => (
                                  <span
                                    key={`ic-${ic}`}
                                    className="font-mono-code rounded bg-purple-50 px-1.5 py-0.5 text-[10px] text-purple-700"
                                  >
                                    interceptor:{ic}
                                  </span>
                                ))}
                                {selected.capabilities.actions?.map((act) => (
                                  <span
                                    key={`act-${act.name}`}
                                    className="font-mono-code rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700"
                                  >
                                    action:{act.name}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>

                          <div className="flex items-center gap-2">
                            {selected.status === "missing" ? (
                              <button
                                type="button"
                                disabled={saving}
                                onClick={() => void handleRemoveMissing(selected)}
                                className="inline-flex h-8 items-center gap-1.5 rounded-md border border-red-200 bg-white px-2.5 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                                Remove entry
                              </button>
                            ) : (
                              <label className="inline-flex cursor-pointer items-center gap-2 rounded-md border border-neutral-200 bg-neutral-50 px-2.5 py-1.5 text-xs font-medium text-neutral-700">
                                <input
                                  type="checkbox"
                                  disabled={saving}
                                  checked={selected.enabled}
                                  onChange={() => void handleToggleEnabled(selected)}
                                  className="h-3.5 w-3.5 rounded border-neutral-300 text-neutral-900"
                                />
                                <span>{selected.enabled ? "Enabled" : "Disabled"}</span>
                              </label>
                            )}
                          </div>
                        </div>
                      </div>

                      <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4">
                        {selected.warning && (
                          <div className="flex items-start gap-2 rounded-md border border-amber-200 bg-amber-50/80 px-3 py-2.5 text-xs text-amber-900">
                            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                            <span>{selected.warning}</span>
                          </div>
                        )}

                        {selected.status !== "missing" && (
                          <SchemaForm
                            schema={selected.config_schema}
                            value={draftConfig}
                            disabled={saving}
                            idPrefix={`ext-${selected.id}`}
                            onChange={setDraftConfig}
                          />
                        )}

                        {selected.capabilities?.actions &&
                          selected.capabilities.actions.length > 0 &&
                          onInvokeExtensionAction && (
                            <div className="space-y-2.5 border-t border-neutral-100 pt-4">
                              <h4 className="text-xs font-semibold text-neutral-800">Actions</h4>
                              {selected.capabilities.actions.map((act) => (
                                <ExtensionActionRunner
                                  key={act.name}
                                  extensionId={selected.id}
                                  action={act}
                                  onInvoke={onInvokeExtensionAction}
                                />
                              ))}
                            </div>
                          )}
                      </div>

                      {selected.status !== "missing" && (
                        <footer className="flex shrink-0 items-center justify-between gap-2 border-t border-neutral-100 bg-neutral-50/60 px-5 py-3">
                          <span className="text-[11px] text-neutral-400">
                            {selected.reload_policy === "restart_required"
                              ? "Changes apply after Runtime restart."
                              : "Changes apply immediately."}
                          </span>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              disabled={saving}
                              onClick={() => setDraftConfig({ ...selected.defaults })}
                              className="inline-flex h-8 items-center gap-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-600 hover:bg-neutral-50 disabled:opacity-50"
                            >
                              <RotateCcw className="h-3.5 w-3.5" />
                              Reset defaults
                            </button>
                            <button
                              type="button"
                              disabled={saving || !dirty}
                              onClick={() => void handleSaveSelected()}
                              className="inline-flex h-8 items-center gap-1.5 rounded-md bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
                            >
                              <Check className="h-3.5 w-3.5" />
                              {saving ? "Saving…" : "Save changes"}
                            </button>
                          </div>
                        </footer>
                      )}
                    </>
                  )}
                </section>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
