import { useEffect, useSyncExternalStore } from "react";
import { webClientStore, type WebClientViewState } from "./WebClientStore";

export function useWebClient(): {
  state: WebClientViewState;
  store: typeof webClientStore;
} {
  const state = useSyncExternalStore(
    webClientStore.subscribe,
    webClientStore.getSnapshot,
    webClientStore.getSnapshot,
  );

  useEffect(() => {
    const onPageHide = () => webClientStore.disconnect();
    window.addEventListener("pagehide", onPageHide);
    return () => window.removeEventListener("pagehide", onPageHide);
  }, []);

  return { state, store: webClientStore };
}
