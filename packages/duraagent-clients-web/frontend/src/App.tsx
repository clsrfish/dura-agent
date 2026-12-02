import { useEffect, useState } from "react";
import { AgentView } from "./components/AgentView";
import { Sidebar } from "./components/Sidebar";
import { TopBar, type WorkspaceView } from "./components/TopBar";
import { Workspace } from "./components/Workspace";
import { findOwningForegroundSessionId, isBackgroundSession } from "./state/sessionTree";
import { useWebClient } from "./state/useWebClient";

export function App() {
  const { state, store } = useWebClient();
  const [activeView, setActiveView] = useState<WorkspaceView>("conversation");
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth > 900 : true,
  );
  const [inspectorOpen, setInspectorOpen] = useState(false);

  useEffect(() => {
    if (!state.connected) {
      setActiveView("conversation");
    }
  }, [state.connected]);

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
        event.preventDefault();
        setInspectorOpen((prev) => !prev);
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
  }, [inspectorOpen, sidebarOpen]);

  const handleOpenSession = (sessionId: string) => {
    store.selectSession(sessionId);
    setActiveView("conversation");
  };

  const handleOpenAttentionSession = (sessionId: string) => {
    const target = state.sessions.find((item) => item.session_id === sessionId);
    const owningForeground =
      target && isBackgroundSession(target)
        ? findOwningForegroundSessionId(sessionId, state.sessions)
        : null;
    store.selectSession(owningForeground ?? sessionId);
    setActiveView("conversation");
  };

  return (
    <div className="flex h-dvh w-full max-w-full flex-col overflow-hidden bg-[#fafaf9] text-neutral-900">
      <TopBar
        state={state}
        store={store}
        activeView={activeView}
        onChangeView={setActiveView}
        onJumpToSession={handleOpenAttentionSession}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
        inspectorOpen={inspectorOpen}
        onToggleInspector={() => setInspectorOpen((prev) => !prev)}
      />
      <main className="relative flex min-h-0 flex-1 overflow-hidden">
        <Sidebar
          state={state}
          store={store}
          open={sidebarOpen}
          onSelectSession={handleOpenSession}
          onSelectAttentionSession={handleOpenAttentionSession}
          onCloseMobile={() => {
            if (window.innerWidth <= 900) setSidebarOpen(false);
          }}
        />
        {activeView === "agents" ? (
          <AgentView
            state={state}
            onOpenSession={handleOpenSession}
          />
        ) : (
          <Workspace
            state={state}
            store={store}
            inspectorOpen={inspectorOpen}
            onOpenInspector={() => setInspectorOpen(true)}
            onCloseInspector={() => setInspectorOpen(false)}
            onSelectSession={handleOpenSession}
          />
        )}
      </main>
    </div>
  );
}
