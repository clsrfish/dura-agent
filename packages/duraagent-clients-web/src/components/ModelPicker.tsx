import { Check, ChevronDown, ChevronRight, Search } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  formatModelLabel,
  formatTokenCount,
  getContextWindowOptions,
  getDefaultContextWindow,
  getDefaultReasoningEffort,
  type ModelProviderGroup,
} from "../api/modelFormat";
import type { ModelResource } from "../api/types";

interface ModelPickerProps {
  groups: readonly ModelProviderGroup[];
  selectedModel: ModelResource | null;
  reasoningEffort: string | null;
  contextWindowTokens: number | null;
  statusMessage?: string;
  disabled: boolean;
  onSelectModel: (modelName: string) => void;
  onSelectReasoning: (effort: string | null) => void;
  onSelectContextWindow: (tokens: number | null) => void;
}

type ActiveSubmenu = "model" | "effort" | "context" | null;

function formatEffortLabel(effort: string): string {
  return effort.charAt(0).toUpperCase() + effort.slice(1);
}

export function ModelPicker({
  groups,
  selectedModel,
  reasoningEffort,
  contextWindowTokens,
  statusMessage,
  disabled,
  onSelectModel,
  onSelectReasoning,
  onSelectContextWindow,
}: ModelPickerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const modelListRef = useRef<HTMLDivElement | null>(null);
  const [open, setOpen] = useState(false);
  const [activeSubmenu, setActiveSubmenu] = useState<ActiveSubmenu>(null);
  const [filterText, setFilterText] = useState("");
  const [activeProviderId, setActiveProviderId] = useState<string | null>(
    selectedModel?.provider_id ?? groups[0]?.providerId ?? null,
  );

  const hasMultipleProviders = groups.length > 1;
  const supportedReasoningEfforts = selectedModel?.reasoning_efforts;
  const reasoningSupported =
    supportedReasoningEfforts !== undefined && supportedReasoningEfforts.length > 0;
  const effectiveEffort = reasoningSupported
    ? (reasoningEffort && supportedReasoningEfforts.includes(reasoningEffort)
        ? reasoningEffort
        : getDefaultReasoningEffort(supportedReasoningEfforts))
    : null;
  const maxContextTokens = selectedModel?.max_context_window_tokens;
  const contextWindowOptions = useMemo(
    () => (maxContextTokens !== undefined ? getContextWindowOptions(maxContextTokens) : []),
    [maxContextTokens],
  );
  const defaultContextTokens =
    maxContextTokens !== undefined ? getDefaultContextWindow(maxContextTokens) : null;
  const effectiveContextTokens =
    maxContextTokens !== undefined
      ? (contextWindowTokens !== null && contextWindowOptions.includes(contextWindowTokens)
          ? contextWindowTokens
          : defaultContextTokens)
      : null;

  useEffect(() => {
    if (!open) {
      setActiveSubmenu(null);
      setFilterText("");
      return;
    }
    const preferred = selectedModel?.provider_id ?? groups[0]?.providerId ?? null;
    setActiveProviderId(preferred);
  }, [open, selectedModel?.provider_id, groups]);

  useLayoutEffect(() => {
    if (activeSubmenu !== "model") {
      setFilterText("");
      return;
    }
    const container = modelListRef.current;
    const target = container?.querySelector<HTMLElement>('[aria-checked="true"]');
    if (container && target) {
      const containerRect = container.getBoundingClientRect();
      const targetRect = target.getBoundingClientRect();
      const delta =
        targetRect.top -
        containerRect.top -
        (containerRect.height - targetRect.height) / 2;
      container.scrollTop = Math.max(0, container.scrollTop + delta);
    }
  }, [activeSubmenu, activeProviderId]);

  useEffect(() => {
    if (activeSubmenu === "effort" && !reasoningSupported) {
      setActiveSubmenu(null);
    } else if (activeSubmenu === "context" && maxContextTokens === undefined) {
      setActiveSubmenu(null);
    }
  }, [activeSubmenu, reasoningSupported, maxContextTokens]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (activeSubmenu !== null) {
          setActiveSubmenu(null);
        } else {
          setOpen(false);
        }
      }
    };
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [open, activeSubmenu]);

  const activeGroup =
    groups.find((group) => group.providerId === activeProviderId) ?? groups[0] ?? null;

  const normalizedFilter = filterText.trim().toLowerCase();
  const visibleModelItems = useMemo(() => {
    const source = normalizedFilter
      ? groups.flatMap((group) => group.items)
      : (activeGroup?.items ?? []);
    if (!normalizedFilter) return source;
    return source.filter(({ model }) => {
      const haystack = [
        model.display_name ?? "",
        model.model_id,
        model.vendor,
        model.provider_id,
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(normalizedFilter);
    });
  }, [groups, activeGroup, normalizedFilter]);

  const shortModelName = selectedModel
    ? (selectedModel.display_name ?? selectedModel.model_id)
    : "Select a model";

  const summaryParts: string[] = [shortModelName];
  if (effectiveEffort) {
    summaryParts.push(formatEffortLabel(effectiveEffort));
  }
  if (
    effectiveContextTokens !== null &&
    defaultContextTokens !== null &&
    effectiveContextTokens !== defaultContextTokens
  ) {
    summaryParts.push(formatTokenCount(effectiveContextTokens));
  }

  const showingStatus = groups.length === 0 && Boolean(statusMessage);

  return (
    <div ref={containerRef} className="relative">
      <button
        id="model"
        type="button"
        aria-label="Model"
        aria-haspopup="menu"
        aria-expanded={open}
        disabled={disabled}
        title={showingStatus ? statusMessage : undefined}
        onClick={() => setOpen((prev) => !prev)}
        className="inline-flex h-7 max-w-[340px] items-center gap-1.5 rounded-lg border border-neutral-200 bg-neutral-50 px-2.5 text-xs text-neutral-700 hover:bg-neutral-100 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:cursor-not-allowed disabled:opacity-50"
      >
        {showingStatus ? (
          <span id="model-status" aria-live="polite" className="truncate font-medium">
            {statusMessage}
          </span>
        ) : (
          <>
            <span className="truncate font-medium">{summaryParts.join(" · ")}</span>
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-neutral-400" aria-hidden="true" />
          </>
        )}
      </button>

      {open && !disabled && groups.length > 0 && (
        <div
          id="model-menu"
          role="menu"
          aria-label="Model options"
          className="absolute bottom-full left-0 z-50 mb-1.5 flex items-end gap-1.5"
        >
          {/* Root menu: Model / Effort / Context window */}
          <div className="w-64 shrink-0 overflow-hidden rounded-xl border border-neutral-200 bg-white p-1 shadow-lg">
            <button
              type="button"
              role="menuitem"
              aria-haspopup="menu"
              aria-expanded={activeSubmenu === "model"}
              data-model-submenu-trigger="model"
              onClick={() =>
                setActiveSubmenu((prev) => (prev === "model" ? null : "model"))
              }
              className={`flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                activeSubmenu === "model"
                  ? "bg-neutral-100 text-neutral-900"
                  : "text-neutral-700 hover:bg-neutral-50 hover:text-neutral-900"
              }`}
            >
              <span className="shrink-0 font-medium text-neutral-900">Model</span>
              <span className="flex min-w-0 items-center gap-1 text-neutral-500">
                <span className="truncate">{shortModelName}</span>
                <ChevronRight className="h-3.5 w-3.5 shrink-0 text-neutral-400" aria-hidden="true" />
              </span>
            </button>

            {selectedModel && reasoningSupported && effectiveEffort && (
              <button
                type="button"
                role="menuitem"
                aria-haspopup="menu"
                aria-expanded={activeSubmenu === "effort"}
                data-model-submenu-trigger="effort"
                onClick={() =>
                  setActiveSubmenu((prev) => (prev === "effort" ? null : "effort"))
                }
                className={`flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                  activeSubmenu === "effort"
                    ? "bg-neutral-100 text-neutral-900"
                    : "text-neutral-700 hover:bg-neutral-50 hover:text-neutral-900"
                }`}
              >
                <span className="shrink-0 font-medium text-neutral-900">Effort</span>
                <span className="flex min-w-0 items-center gap-1 text-neutral-500">
                  <span className="truncate">{formatEffortLabel(effectiveEffort)}</span>
                  <ChevronRight className="h-3.5 w-3.5 shrink-0 text-neutral-400" aria-hidden="true" />
                </span>
              </button>
            )}

            {selectedModel && maxContextTokens !== undefined && effectiveContextTokens !== null && (
              <button
                type="button"
                role="menuitem"
                aria-haspopup="menu"
                aria-expanded={activeSubmenu === "context"}
                data-model-submenu-trigger="context"
                data-context-tokens={maxContextTokens}
                onClick={() =>
                  setActiveSubmenu((prev) => (prev === "context" ? null : "context"))
                }
                className={`flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                  activeSubmenu === "context"
                    ? "bg-neutral-100 text-neutral-900"
                    : "text-neutral-700 hover:bg-neutral-50 hover:text-neutral-900"
                }`}
              >
                <span className="shrink-0 font-medium text-neutral-900">Context window</span>
                <span className="flex min-w-0 items-center gap-1 text-neutral-500">
                  <span className="truncate">{formatTokenCount(effectiveContextTokens)}</span>
                  <ChevronRight className="h-3.5 w-3.5 shrink-0 text-neutral-400" aria-hidden="true" />
                </span>
              </button>
            )}
          </div>

          {/* Submenu: Model catalog (filter + Provider -> Models) */}
          {activeSubmenu === "model" && (
            <div
              id="model-catalog-submenu"
              role="menu"
              aria-label="Model catalog"
              className={`flex max-h-80 flex-col overflow-hidden rounded-xl border border-neutral-200 bg-white shadow-lg ${
                hasMultipleProviders && !normalizedFilter ? "w-[min(60vw,400px)]" : "w-64"
              }`}
            >
              <div className="shrink-0 border-b border-neutral-100 p-1.5">
                <div className="relative flex items-center">
                  <Search
                    className="pointer-events-none absolute left-2 h-3.5 w-3.5 text-neutral-400"
                    aria-hidden="true"
                  />
                  <input
                    id="model-filter"
                    type="search"
                    aria-label="Filter models"
                    placeholder="Filter models…"
                    value={filterText}
                    onChange={(event) => setFilterText(event.target.value)}
                    className="h-7 w-full rounded-lg border border-neutral-200 bg-neutral-50 pl-7 pr-2 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none"
                  />
                </div>
              </div>

              <div className="flex min-h-0 flex-1">
                {hasMultipleProviders && !normalizedFilter && (
                  <div
                    role="group"
                    aria-label="Providers"
                    className="w-36 shrink-0 overflow-y-auto border-r border-neutral-100 bg-neutral-50/70 p-1"
                  >
                    <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
                      Providers
                    </div>
                    {groups.map((group) => {
                      const isActive = activeGroup?.providerId === group.providerId;
                      return (
                        <button
                          key={group.providerId}
                          type="button"
                          role="menuitem"
                          data-model-provider={group.providerId}
                          aria-current={isActive ? "true" : undefined}
                          onMouseEnter={() => setActiveProviderId(group.providerId)}
                          onFocus={() => setActiveProviderId(group.providerId)}
                          onClick={() => setActiveProviderId(group.providerId)}
                          className={`flex w-full items-center justify-between gap-1.5 rounded-lg px-2 py-1.5 text-left text-xs transition-colors ${
                            isActive
                              ? "bg-white font-medium text-neutral-900 shadow-2xs ring-1 ring-neutral-200/80"
                              : "text-neutral-600 hover:bg-neutral-100 hover:text-neutral-900"
                          }`}
                        >
                          <span className="truncate">{group.label}</span>
                          <span className="flex shrink-0 items-center gap-0.5 text-[10px] text-neutral-400">
                            <span>{group.items.length}</span>
                            <ChevronRight className="h-3 w-3" aria-hidden="true" />
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}

                <div
                  ref={modelListRef}
                  role="group"
                  aria-label={
                    normalizedFilter
                      ? "Matching models"
                      : activeGroup
                        ? `${activeGroup.label} models`
                        : "Models"
                  }
                  className="min-w-0 flex-1 overflow-y-auto p-1"
                >
                  {!normalizedFilter && activeGroup && (
                    <div
                      data-model-provider={hasMultipleProviders ? undefined : activeGroup.providerId}
                      className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-neutral-400"
                    >
                      {activeGroup.label}
                    </div>
                  )}
                  {visibleModelItems.length === 0 ? (
                    <div className="px-2.5 py-4 text-center text-xs text-neutral-400">
                      No matching models
                    </div>
                  ) : (
                    visibleModelItems.map(({ model }) => {
                      const isSelected = selectedModel?.name === model.name;
                      const label = formatModelLabel(model, hasMultipleProviders);
                      const hasOpts =
                        (model.reasoning_efforts !== undefined &&
                          model.reasoning_efforts.length > 0) ||
                        model.max_context_window_tokens !== undefined;
                      return (
                        <button
                          key={model.name}
                          type="button"
                          role="menuitemradio"
                          aria-checked={isSelected}
                          data-model-option={model.name}
                          data-model-label={label}
                          onClick={() => {
                            onSelectModel(model.name);
                            setActiveSubmenu(null);
                            if (!hasOpts) setOpen(false);
                          }}
                          className={`flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-xs transition-colors ${
                            isSelected
                              ? "bg-neutral-900 text-white"
                              : "text-neutral-700 hover:bg-neutral-100 hover:text-neutral-900"
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="truncate font-medium">
                              {model.display_name ?? model.model_id}
                            </div>
                            <div
                              className={`truncate text-[10px] ${
                                isSelected ? "text-neutral-300" : "text-neutral-400"
                              }`}
                            >
                              {normalizedFilter && hasMultipleProviders
                                ? `${model.vendor} · ${model.provider_id}`
                                : model.vendor}
                            </div>
                          </div>
                          <div className="flex shrink-0 items-center gap-1.5">
                            {model.max_context_window_tokens !== undefined && (
                              <span
                                className={`rounded px-1 py-0.5 text-[10px] font-medium ${
                                  isSelected
                                    ? "bg-neutral-800 text-neutral-200"
                                    : "bg-neutral-100 text-neutral-500"
                                }`}
                              >
                                {formatTokenCount(model.max_context_window_tokens)}
                              </span>
                            )}
                            {isSelected && (
                              <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                            )}
                          </div>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Submenu: Reasoning effort (no Auto; default medium) */}
          {activeSubmenu === "effort" && selectedModel && reasoningSupported && (
            <div
              id="reasoning-preset"
              role="menu"
              aria-label="Reasoning effort"
              className="w-44 shrink-0 overflow-hidden rounded-xl border border-neutral-200 bg-white p-1 shadow-lg"
            >
              {supportedReasoningEfforts.map((effort) => {
                const active = effectiveEffort === effort;
                return (
                  <button
                    key={effort}
                    type="button"
                    role="menuitemradio"
                    data-reasoning-option={effort}
                    aria-checked={active}
                    onClick={() => {
                      onSelectReasoning(effort);
                      setActiveSubmenu(null);
                    }}
                    className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors ${
                      active
                        ? "bg-neutral-900 font-medium text-white"
                        : "text-neutral-700 hover:bg-neutral-100 hover:text-neutral-900"
                    }`}
                  >
                    <span>{formatEffortLabel(effort)}</span>
                    {active && <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
                  </button>
                );
              })}
            </div>
          )}

          {/* Submenu: Context window (smallest tier default) */}
          {activeSubmenu === "context" && selectedModel && maxContextTokens !== undefined && (
            <div
              id="context-window-preset"
              role="menu"
              aria-label="Context window"
              data-context-tokens={maxContextTokens}
              className="max-h-72 w-44 shrink-0 overflow-y-auto rounded-xl border border-neutral-200 bg-white p-1 shadow-lg"
            >
              {contextWindowOptions.map((tokens) => {
                const active = effectiveContextTokens === tokens;
                return (
                  <button
                    key={tokens}
                    type="button"
                    role="menuitemradio"
                    data-context-option={String(tokens)}
                    aria-checked={active}
                    onClick={() => {
                      onSelectContextWindow(tokens);
                      setActiveSubmenu(null);
                    }}
                    className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors ${
                      active
                        ? "bg-neutral-900 font-medium text-white"
                        : "text-neutral-700 hover:bg-neutral-100 hover:text-neutral-900"
                    }`}
                  >
                    <span>{formatTokenCount(tokens)}</span>
                    {active && <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
