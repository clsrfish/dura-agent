import { useEffect, useSyncExternalStore } from "react";
import { createWebClientActions, type WebClientActions } from "./actions";
import { connectionManager, type ConnectionManagerViewState } from "./ConnectionManager";
import type { WebClientViewState } from "./WebClientStore";

const webClientActions = createWebClientActions(connectionManager);

export function useWebClient(): {
  managerState: ConnectionManagerViewState;
  state: WebClientViewState;
  actions: WebClientActions;
} {
  const managerState = useSyncExternalStore(
    connectionManager.subscribe,
    connectionManager.getSnapshot,
    connectionManager.getSnapshot,
  );

  useEffect(() => {
    const onPageHide = () => connectionManager.disconnectAll();
    window.addEventListener("pagehide", onPageHide);
    return () => window.removeEventListener("pagehide", onPageHide);
  }, []);

  return {
    managerState,
    state: managerState.activeState,
    actions: webClientActions,
  };
}
