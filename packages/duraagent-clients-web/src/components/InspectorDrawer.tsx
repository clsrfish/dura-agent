import { X } from "lucide-react";
import type { WebClientViewState } from "../state/WebClientStore";

interface InspectorDrawerProps {
  state: WebClientViewState;
  open: boolean;
  onClose: () => void;
}

export function InspectorDrawer({ state, open, onClose }: InspectorDrawerProps) {
  const snapshot = state.snapshot;

  return (
    <>
      {open && (
        <div
          onClick={onClose}
          aria-hidden="true"
          className="fixed inset-0 z-30 bg-black/20 backdrop-blur-[1px]"
        />
      )}
      <aside
        aria-label="Protocol inspector"
        hidden={!open}
        className="fixed inset-y-0 right-0 z-40 flex w-[92vw] max-w-xl flex-col border-l border-neutral-200 bg-white shadow-xl"
      >
        <div className="flex items-center justify-between border-b border-neutral-200 px-4 py-3">
          <div>
            <h3 className="text-sm font-semibold text-neutral-900">Protocol Inspector</h3>
            <p className="text-xs text-neutral-500">
              Configuration, version, metadata, pending inputs and current Calls.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {snapshot && (
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-2.5">
                <div className="text-[11px] text-neutral-500">Version</div>
                <div className="font-mono-code font-medium text-neutral-900">
                  {snapshot.version}
                </div>
              </div>
              <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-2.5">
                <div className="text-[11px] text-neutral-500">Model</div>
                <div className="font-mono-code truncate font-medium text-neutral-900">
                  {snapshot.config.model.name}
                </div>
              </div>
              <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-2.5">
                <div className="text-[11px] text-neutral-500">Active Calls</div>
                <div className="font-mono-code font-medium text-neutral-900">
                  {snapshot.calls.length}
                </div>
              </div>
              <div className="rounded-lg border border-neutral-200 bg-neutral-50 p-2.5">
                <div className="text-[11px] text-neutral-500">Pending Inputs</div>
                <div className="font-mono-code font-medium text-neutral-900">
                  {snapshot.pending_inputs.length}
                </div>
              </div>
            </div>
          )}

          <div className="space-y-1.5">
            <h4 className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
              Session resource
            </h4>
            <pre
              id="snapshot"
              className="font-mono-code overflow-auto rounded-lg border border-neutral-200 bg-neutral-50 p-3 text-[11px] leading-relaxed text-neutral-800"
            >
              {state.snapshotText}
            </pre>
          </div>
        </div>
      </aside>
    </>
  );
}
