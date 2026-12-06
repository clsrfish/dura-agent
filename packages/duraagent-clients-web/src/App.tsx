import { useEffect, useState } from "react";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { Workspace } from "./components/Workspace";
import { useWebClient } from "./state/useWebClient";

export function App() {
  const { managerState, state, actions } = useWebClient();
  const [agentViewOpen, setAgentViewOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth > 900 : true,
  );
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const canInspectSession = state.connected && state.sessionId !== null;

  useEffect(() => {
    if (!state.connected) {
      setSettingsOpen(false);
    }
  }, [state.connected]);

  useEffect(() => {
    if (!canInspectSession) {
      setAgentViewOpen(false);
      setInspectorOpen(false);
    }
  }, [canInspectSession]);

  useEffect(() => {
    setAgentViewOpen(false);
    setInspectorOpen(false);
    setSettingsOpen(false);
  }, [managerState.activeConnectionId]);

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
    actions.startNewSession();
    setAgentViewOpen(false);
  };

  const handleOpenSession = (sessionId: string) => {
    actions.selectSession(sessionId);
    setAgentViewOpen(false);
  };

  const handleOpenAttentionSession = (sessionId: string) => {
    actions.openActiveAttentionSession(sessionId);
    setAgentViewOpen(false);
  };

  const handleJumpToCrossRuntimeAttention = (connectionId: string, sessionId: string) => {
    actions.jumpToAttention(connectionId, sessionId);
    setAgentViewOpen(false);
  };

  return (
    <div className="flex h-dvh w-full max-w-full flex-col overflow-hidden bg-[#fafaf9] text-neutral-900">
      <TopBar
        connections={managerState.connections}
        activeConnectionId={managerState.activeConnectionId}
        attentionItems={managerState.allAttentionItems}
        state={state}
        onConnect={actions.connect}
        onSwitchConnection={actions.switchConnection}
        onRenameConnection={actions.renameConnection}
        onRefreshConnection={actions.refreshConnection}
        onDisconnectConnection={actions.disconnectConnection}
        onJumpToAttention={handleJumpToCrossRuntimeAttention}
        onToggleNotifications={actions.toggleNotifications}
        onOpenSettings={() => setSettingsOpen(true)}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
      />
      <main className="relative flex min-h-0 flex-1 overflow-hidden">
        {state.connected && (
          <Sidebar
            state={state}
            connections={managerState.connections}
            onSwitchConnection={actions.switchConnection}
            open={sidebarOpen}
            onNewSession={handleNewSession}
            onSelectSession={handleOpenSession}
            onSelectAttentionSession={handleOpenAttentionSession}
            onSearchChange={actions.setSearchQuery}
            onToggleArchived={actions.setIncludeArchived}
            onRenameSession={actions.renameSession}
            onArchiveSession={actions.archiveSession}
            onUnarchiveSession={actions.unarchiveSession}
            onCloseMobile={() => {
              if (window.innerWidth <= 900) setSidebarOpen(false);
            }}
          />
        )}
        <Workspace
          state={state}
          actions={actions.workspace}
          agentViewOpen={agentViewOpen}
          onToggleAgentView={() => setAgentViewOpen((prev) => !prev)}
          inspectorOpen={inspectorOpen}
          onOpenInspector={() => setInspectorOpen(true)}
          onToggleInspector={() => setInspectorOpen((prev) => !prev)}
          onSelectSession={handleOpenSession}
        />
        <InspectorDrawer
          state={state}
          actions={actions.inspector}
          open={inspectorOpen}
          onClose={() => setInspectorOpen(false)}
        />
        <SettingsModal
          open={settingsOpen}
          connected={state.connected}
          serviceUrl={state.serviceUrl}
          statusLabel={state.statusMessage || state.statusState}
          onClose={() => setSettingsOpen(false)}
          onRefreshConnection={() => actions.refreshConnection()}
          onDisconnectConnection={() => actions.disconnectConnection()}
          onListExtensions={actions.listExtensions}
          onUpdateExtension={actions.updateExtension}
          onInvokeExtensionAction={actions.invokeExtensionAction}
        />
      </main>
    </div>
  );
}
