import { useEffect, useState } from "react";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { Workspace } from "./components/Workspace";
import { findOwningForegroundSessionId, isBackgroundSession } from "./state/sessionTree";
import { useWebClient } from "./state/useWebClient";

export function App() {
  const { state, store } = useWebClient();
  const [agentViewOpen, setAgentViewOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth > 900 : true,
  );
  const [inspectorOpen, setInspectorOpen] = useState(false);

  const canInspectSession = state.connected && state.sessionId !== null;

  useEffect(() => {
    if (!canInspectSession) {
      setAgentViewOpen(false);
      setInspectorOpen(false);
    }
  }, [canInspectSession]);

  useEffect(() => {
    const mq = window.matchMedia("(max-width: 900px)");
    const onChange = (event: MediaQueryListEvent) => {
      setSidebarOpen(!event.matches);
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const mod = event.metaKey || event.ctrlKey;
      if (mod && event.key.toLowerCase() === "b") {
        event.preventDefault();
        setSidebarOpen((prev) => !prev);
      } else if (mod && event.key.toLowerCase() === "i") {
        if (canInspectSession) {
          event.preventDefault();
          setInspectorOpen((prev) => !prev);
        }
      } else if (event.key === "Escape") {
        if (inspectorOpen) {
          setInspectorOpen(false);
        } else if (window.innerWidth <= 900 && sidebarOpen) {
          setSidebarOpen(false);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [canInspectSession, inspectorOpen, sidebarOpen]);

  const handleNewSession = () => {
    store.startNewSession();
    setAgentViewOpen(false);
  };

  const handleOpenSession = (sessionId: string) => {
    store.selectSession(sessionId);
    setAgentViewOpen(false);
  };

  const handleOpenAttentionSession = (sessionId: string) => {
    const target = state.sessions.find((item) => item.session_id === sessionId);
    const owningForeground =
      target && isBackgroundSession(target)
        ? findOwningForegroundSessionId(sessionId, state.sessions)
        : null;
    store.selectSession(owningForeground ?? sessionId);
    setAgentViewOpen(false);
  };

  return (
    <div className="flex h-dvh w-full max-w-full flex-col overflow-hidden bg-[#fafaf9] text-neutral-900">
      <TopBar
        state={state}
        store={store}
        onJumpToSession={handleOpenAttentionSession}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
      />
      <main className="relative flex min-h-0 flex-1 overflow-hidden">
        {state.connected && (
          <Sidebar
            state={state}
            open={sidebarOpen}
            onNewSession={handleNewSession}
            onSelectSession={handleOpenSession}
            onSelectAttentionSession={handleOpenAttentionSession}
            onSearchChange={(query) => store.setSearchQuery(query)}
            onToggleArchived={(include) => store.setIncludeArchived(include)}
            onRenameSession={(sessionId, title) => store.renameSession(sessionId, title)}
            onArchiveSession={(sessionId) => store.archiveSession(sessionId)}
            onUnarchiveSession={(sessionId) => store.unarchiveSession(sessionId)}
            onCloseMobile={() => {
              if (window.innerWidth <= 900) setSidebarOpen(false);
            }}
          />
        )}
        <Workspace
          state={state}
          store={store}
          agentViewOpen={agentViewOpen}
          onToggleAgentView={() => setAgentViewOpen((prev) => !prev)}
          inspectorOpen={inspectorOpen}
          onOpenInspector={() => setInspectorOpen(true)}
          onToggleInspector={() => setInspectorOpen((prev) => !prev)}
          onSelectSession={handleOpenSession}
        />
        <InspectorDrawer
          state={state}
          store={store}
          open={inspectorOpen}
          onClose={() => setInspectorOpen(false)}
        />
      </main>
    </div>
  );
}
