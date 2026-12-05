import { AlertTriangle, Check, Puzzle, RefreshCw, RotateCcw, Trash2, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import type { ExtensionResource, JsonObject, UpdateExtensionResult } from "../api/types";
import { SchemaForm } from "./SchemaForm";

interface ExtensionsModalProps {
  open: boolean;
  connected: boolean;
  onClose: () => void;
  onListExtensions: (signal: AbortSignal) => Promise<ExtensionResource[]>;
  onUpdateExtension: (
    extensionId: string,
    payload: { enabled?: boolean; config?: JsonObject },
    signal: AbortSignal,
  ) => Promise<UpdateExtensionResult>;
}

const STATUS_BADGE: Record<ExtensionResource["status"], { label: string; className: string }> = {
  active: {
    label: "Active",
    className: "bg-emerald-50 text-emerald-700 border-emerald-200/80",
  },
  disabled: {
    label: "Disabled",
    className: "bg-neutral-100 text-neutral-600 border-neutral-200",
  },
  missing: {
    label: "Missing",
    className: "bg-amber-50 text-amber-800 border-amber-200/80",
  },
};

export function ExtensionsModal({
  open,
  connected,
  onClose,
  onListExtensions,
  onUpdateExtension,
}: ExtensionsModalProps) {
  const [extensions, setExtensions] = useState<ExtensionResource[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [draftConfig, setDraftConfig] = useState<JsonObject>({});
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const selected = extensions.find((item) => item.id === selectedId) ?? null;

  const load = useCallback(async () => {
    if (!connected) return;
    const controller = new AbortController();
    setLoading(true);
    setLoadError(null);
    try {
      const items = await onListExtensions(controller.signal);
      setExtensions(items);
      setSelectedId((prev) => {
        if (prev && items.some((item) => item.id === prev)) return prev;
        return items[0]?.id ?? null;
      });
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      setLoadError(error instanceof Error ? error.message : String(error));
    } finally {
      setLoading(false);
    }
  }, [connected, onListExtensions]);

  useEffect(() => {
    if (!open || !connected) return;
    setNotice(null);
    setSaveError(null);
    void load();
  }, [open, connected, load]);

  useEffect(() => {
    if (selected) {
      setDraftConfig({ ...selected.config });
      setSaveError(null);
      setNotice(null);
    }
  }, [selected?.id, selected?.config]);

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
    const controller = new AbortController();
    setSaving(true);
    setSaveError(null);
    setNotice(null);
    try {
      const result = await onUpdateExtension(extensionId, payload, controller.signal);
      if (result.removed) {
        setExtensions((prev) => {
          const remaining = prev.filter((item) => item.id !== extensionId);
          setSelectedId((curr) => (curr === extensionId ? (remaining[0]?.id ?? null) : curr));
          return remaining;
        });
        setNotice(`Removed missing extension entry '${extensionId}'.`);
      } else if (result.extension) {
        const updated = result.extension;
        setExtensions((prev) =>
          prev.map((item) => (item.id === updated.id ? updated : item)),
        );
        setDraftConfig({ ...updated.config });
        setNotice(
          result.restart_required
            ? "Saved. Restart the Runtime to apply changes."
            : "Saved and applied.",
        );
      }
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : String(error));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Extensions"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4 backdrop-blur-[1px]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex h-[min(82vh,680px)] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-neutral-200 bg-white shadow-xl">
        <header className="flex items-center justify-between border-b border-neutral-200/80 px-4 py-3">
          <div className="flex items-center gap-2">
            <Puzzle className="h-4 w-4 text-neutral-700" />
            <h2 className="text-sm font-semibold text-neutral-900">Extensions</h2>
            <span className="rounded-full bg-neutral-100 px-2 py-0.5 text-[11px] font-medium text-neutral-600">
              {extensions.length}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => void load()}
              disabled={loading}
              aria-label="Refresh extensions"
              className="inline-flex h-7 w-7 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close extensions"
              className="inline-flex h-7 w-7 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </header>

        {extensions.some((ext) => ext.pending_restart) && (
          <div
            role="status"
            data-pending-restart-banner="true"
            className="flex items-center gap-2 border-b border-amber-200/80 bg-amber-50 px-4 py-2 text-xs text-amber-900"
          >
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
            <span>
              Restart the Runtime to apply pending changes for:{" "}
              <span className="font-mono-code font-medium">
                {extensions
                  .filter((ext) => ext.pending_restart)
                  .map((ext) => ext.id)
                  .join(", ")}
              </span>
            </span>
          </div>
        )}

        <div className="flex min-h-0 flex-1 overflow-hidden">
          <aside className="w-64 shrink-0 overflow-y-auto border-r border-neutral-200/80 bg-neutral-50/50 p-2">
            {loadError && (
              <p role="alert" className="rounded-md bg-red-50 p-2 text-xs text-red-700">
                {loadError}
              </p>
            )}
            {!loading && !loadError && extensions.length === 0 && (
              <p className="px-2 py-4 text-xs text-neutral-500">
                No extensions registered on this Runtime.
              </p>
            )}
            <ul className="space-y-1">
              {extensions.map((ext) => {
                const badge = STATUS_BADGE[ext.status];
                const isSelected = ext.id === selectedId;
                return (
                  <li key={ext.id}>
                    <button
                      type="button"
                      onClick={() => setSelectedId(ext.id)}
                      className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition-colors ${
                        isSelected
                          ? "bg-neutral-900 text-white"
                          : "text-neutral-800 hover:bg-neutral-100"
                      }`}
                    >
                      <span className="min-w-0 flex-1">
                        <span className="font-mono-code block truncate text-xs font-medium">
                          {ext.id}
                        </span>
                        {ext.version && (
                          <span
                            className={`block text-[10px] ${
                              isSelected ? "text-neutral-300" : "text-neutral-400"
                            }`}
                          >
                            v{ext.version}
                          </span>
                        )}
                      </span>
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-medium ${
                          isSelected
                            ? "border-white/20 bg-white/15 text-white"
                            : badge.className
                        }`}
                      >
                        {ext.pending_restart ? "Restart needed" : badge.label}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </aside>

          <section className="flex min-w-0 flex-1 flex-col overflow-hidden">
            {selected ? (
              <>
                <div className="flex items-start justify-between gap-3 border-b border-neutral-200/70 px-5 py-4">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <h3 className="font-mono-code truncate text-sm font-semibold text-neutral-900">
                        {selected.id}
                      </h3>
                      {selected.version && (
                        <span className="text-xs text-neutral-400">v{selected.version}</span>
                      )}
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${STATUS_BADGE[selected.status].className}`}
                      >
                        {STATUS_BADGE[selected.status].label}
                      </span>
                      {selected.pending_restart && (
                        <span
                          data-extension-pending-restart="true"
                          className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800"
                        >
                          Pending restart
                        </span>
                      )}
                    </div>
                    {selected.capabilities && (
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {selected.capabilities.tools?.map((tool) => (
                          <span
                            key={`tool-${tool}`}
                            className="font-mono-code rounded bg-neutral-100 px-1.5 py-0.5 text-[10px] text-neutral-600"
                          >
                            tool:{tool}
                          </span>
                        ))}
                        {selected.capabilities.providers?.map((provider) => (
                          <span
                            key={`prov-${provider}`}
                            className="font-mono-code rounded bg-blue-50 px-1.5 py-0.5 text-[10px] text-blue-700"
                          >
                            provider:{provider}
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
                      </div>
                    )}
                  </div>

                  {selected.status !== "missing" && (
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() =>
                        void applyUpdate(selected.id, { enabled: !selected.enabled })
                      }
                      className={`inline-flex h-8 shrink-0 items-center rounded-md border px-3 text-xs font-medium transition-colors disabled:opacity-50 ${
                        selected.enabled
                          ? "border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-50"
                          : "border-neutral-900 bg-neutral-900 text-white hover:bg-neutral-800"
                      }`}
                    >
                      {selected.enabled ? "Disable" : "Enable"}
                    </button>
                  )}
                </div>

                <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4 space-y-4">
                  {selected.warning && (
                    <div className="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50/80 p-3 text-xs text-amber-900">
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                      <div className="space-y-2">
                        <p className="font-medium">{selected.warning}</p>
                        {selected.status === "missing" && (
                          <div className="space-y-2 text-[11px] text-amber-800">
                            <p>
                              Install this extension package in the Runtime environment to restore
                              it, or disable it to remove this configuration entry.
                            </p>
                            <button
                              type="button"
                              disabled={saving}
                              onClick={() =>
                                void applyUpdate(selected.id, { enabled: false })
                              }
                              className="inline-flex h-7 items-center gap-1.5 rounded-md border border-amber-300 bg-white px-2.5 text-xs font-medium text-amber-900 hover:bg-amber-100/60 disabled:opacity-50"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              Disable &amp; Remove Entry
                            </button>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {selected.status !== "missing" && (
                    <SchemaForm
                      schema={selected.config_schema}
                      value={draftConfig}
                      disabled={saving}
                      onChange={setDraftConfig}
                    />
                  )}

                  {saveError && (
                    <p
                      role="alert"
                      className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
                    >
                      {saveError}
                    </p>
                  )}

                  {notice && (
                    <p className="flex items-center gap-1.5 rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
                      <Check className="h-3.5 w-3.5 shrink-0" />
                      <span>{notice}</span>
                    </p>
                  )}
                </div>

                {selected.status !== "missing" && (
                  <footer className="flex items-center justify-between border-t border-neutral-200/80 bg-neutral-50/50 px-5 py-3">
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => setDraftConfig({ ...selected.defaults })}
                      className="inline-flex h-8 items-center gap-1.5 rounded-md border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-50"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Reset defaults
                    </button>
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() =>
                        void applyUpdate(selected.id, {
                          enabled: selected.enabled,
                          config: draftConfig,
                        })
                      }
                      className="inline-flex h-8 items-center rounded-md bg-neutral-900 px-3.5 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-50"
                    >
                      {saving ? "Saving…" : "Save configuration"}
                    </button>
                  </footer>
                )}
              </>
            ) : (
              <div className="flex flex-1 items-center justify-center p-6 text-xs text-neutral-500">
                Select an extension to view or edit its configuration.
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
