import { DEFAULT_SERVICE_URL, normalizeServiceUrl } from "../api/client";
import type { SessionSummary, StatusState } from "../api/types";
import { findOwningForegroundSessionId, isBackgroundSession } from "./sessionTree";
import { WebClientStore, type WebClientViewState } from "./WebClientStore";

export interface ConnectionSummary {
  id: string;
  label: string;
  serviceUrl: string;
  connected: boolean;
  statusState: StatusState;
  statusMessage: string;
  sessionCount: number;
  attentionCount: number;
  active: boolean;
}

export interface CrossRuntimeAttentionItem {
  connectionId: string;
  connectionLabel: string;
  serviceUrl: string;
  session: SessionSummary;
}

export interface ConnectionManagerViewState {
  version: number;
  connections: ConnectionSummary[];
  activeConnectionId: string | null;
  activeState: WebClientViewState;
  allAttentionItems: CrossRuntimeAttentionItem[];
}

interface ManagedConnection {
  id: string;
  label: string;
  serviceUrl: string;
  store: WebClientStore;
  unsubscribe: () => void;
}

export function formatConnectionHost(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

export const SAVED_RUNTIMES_STORAGE_KEY = "duraagent.web.saved_runtimes.v1";

interface PersistedRuntimeEntry {
  serviceUrl: string;
  label: string;
}

interface PersistedRuntimesState {
  activeServiceUrl: string | null;
  runtimes: PersistedRuntimeEntry[];
}

function defaultStorage(): Storage | null {
  try {
    return typeof window !== "undefined" && window.localStorage ? window.localStorage : null;
  } catch {
    return null;
  }
}

export class ConnectionManager {
  private listeners = new Set<() => void>();
  private version = 0;
  private nextId = 1;
  private connections: ManagedConnection[] = [];
  private disconnectedStores = new Map<string, WebClientStore>();
  private activeId: string | null = null;
  private fallbackStore = new WebClientStore();
  private fallbackUnsubscribe: () => void = () => {};
  private cachedSnapshot: ConnectionManagerViewState | null = null;
  private storage: Storage | null;

  constructor(options?: { storage?: Storage | null; autoRestore?: boolean }) {
    this.storage = options && "storage" in options ? (options.storage ?? null) : defaultStorage();
    this.fallbackUnsubscribe = this.fallbackStore.subscribe(() => this.emit());
    if (options?.autoRestore !== false) {
      this.restoreSavedRuntimes();
    }
  }

  private persistRuntimes(): void {
    if (!this.storage) return;
    try {
      if (this.connections.length === 0) {
        this.storage.removeItem(SAVED_RUNTIMES_STORAGE_KEY);
        return;
      }
      const active = this.activeConnection();
      const payload: PersistedRuntimesState = {
        activeServiceUrl: active ? active.serviceUrl : null,
        runtimes: this.connections.map((entry) => ({
          serviceUrl: entry.serviceUrl,
          label: entry.label,
        })),
      };
      this.storage.setItem(SAVED_RUNTIMES_STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota or private-mode errors.
    }
  }

  restoreSavedRuntimes(): number {
    if (!this.storage) return 0;
    let parsed: unknown;
    try {
      const raw = this.storage.getItem(SAVED_RUNTIMES_STORAGE_KEY);
      if (!raw) return 0;
      parsed = JSON.parse(raw);
    } catch {
      return 0;
    }
    if (!parsed || typeof parsed !== "object" || !Array.isArray((parsed as PersistedRuntimesState).runtimes)) {
      return 0;
    }
    const { runtimes, activeServiceUrl } = parsed as PersistedRuntimesState;
    let restored = 0;
    let activeIdToSelect: string | null = null;
    for (const item of runtimes) {
      if (!item || typeof item !== "object" || typeof item.serviceUrl !== "string") continue;
      const err = this.connect("", item.serviceUrl, typeof item.label === "string" ? item.label : "");
      if (err === null) {
        restored += 1;
        if (activeServiceUrl && this.activeConnection()?.serviceUrl === activeServiceUrl) {
          activeIdToSelect = this.activeId;
        }
      }
    }
    if (activeIdToSelect && this.activeId !== activeIdToSelect) {
      this.activeId = activeIdToSelect;
      this.persistRuntimes();
      this.emit();
    }
    return restored;
  }

  private setFallbackStore(store: WebClientStore): void {
    if (this.fallbackStore === store) return;
    this.fallbackUnsubscribe();
    this.fallbackStore = store;
    this.fallbackUnsubscribe = this.fallbackStore.subscribe(() => this.emit());
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private emit(): void {
    this.version += 1;
    this.cachedSnapshot = null;
    for (const listener of this.listeners) {
      listener();
    }
  }

  private activeConnection(): ManagedConnection | null {
    if (this.activeId === null) return null;
    return this.connections.find((entry) => entry.id === this.activeId) ?? null;
  }

  getActiveStore(): WebClientStore {
    return this.activeConnection()?.store ?? this.fallbackStore;
  }

  getSnapshot = (): ConnectionManagerViewState => {
    if (this.cachedSnapshot) return this.cachedSnapshot;
    const active = this.activeConnection();
    const activeStore = active ? active.store : this.fallbackStore;
    const activeState = activeStore.getSnapshot();

    const connectionSummaries: ConnectionSummary[] = [];
    const allAttentionItems: CrossRuntimeAttentionItem[] = [];

    for (const entry of this.connections) {
      const snap = entry.store.getSnapshot();
      const attention = snap.sessions.filter((item) => item.needs_attention === true);
      const label = entry.label || formatConnectionHost(entry.serviceUrl);
      connectionSummaries.push({
        id: entry.id,
        label,
        serviceUrl: entry.serviceUrl,
        connected: snap.connected,
        statusState: snap.statusState,
        statusMessage: snap.statusMessage,
        sessionCount: snap.sessions.length,
        attentionCount: attention.length,
        active: entry.id === this.activeId,
      });
      if (snap.connected) {
        for (const session of attention) {
          allAttentionItems.push({
            connectionId: entry.id,
            connectionLabel: label,
            serviceUrl: snap.serviceUrl || entry.serviceUrl,
            session,
          });
        }
      }
    }

    this.cachedSnapshot = {
      version: this.version,
      connections: connectionSummaries,
      activeConnectionId: active?.id ?? null,
      activeState,
      allAttentionItems,
    };
    return this.cachedSnapshot;
  };

  connect(token: string, rawServiceUrl: string = DEFAULT_SERVICE_URL, label?: string): string | null {
    let normalized: string;
    try {
      normalized = normalizeServiceUrl(rawServiceUrl);
    } catch (error) {
      if (this.connections.length === 0) {
        this.fallbackStore.connect(token, rawServiceUrl);
      }
      return error instanceof Error
        ? error.message
        : "Enter a valid http:// or https:// Service URL.";
    }

    const trimmedLabel = (label ?? "").trim();
    const existing = this.connections.find((entry) => entry.serviceUrl === normalized);
    if (existing) {
      if (trimmedLabel) {
        existing.label = trimmedLabel;
      }
      this.activeId = existing.id;
      existing.store.connect(token, normalized);
      this.persistRuntimes();
      this.emit();
      return null;
    }

    const reused = this.disconnectedStores.get(normalized);
    if (reused) {
      this.disconnectedStores.delete(normalized);
    }
    const store = reused ?? new WebClientStore();
    if (store === this.fallbackStore) {
      this.setFallbackStore(new WebClientStore());
    }
    const id = `conn-${this.nextId++}`;
    const entry: ManagedConnection = {
      id,
      label: trimmedLabel,
      serviceUrl: normalized,
      store,
      unsubscribe: () => {},
    };
    entry.unsubscribe = store.subscribe(() => this.emit());
    this.connections.push(entry);
    this.activeId = id;
    store.connect(token, normalized);
    this.persistRuntimes();
    this.emit();
    return null;
  }

  renameConnection(id: string, label: string): void {
    const entry = this.connections.find((item) => item.id === id);
    if (!entry) return;
    entry.label = label.trim();
    this.persistRuntimes();
    this.emit();
  }

  switchConnection(id: string): void {
    if (this.activeId === id) return;
    if (!this.connections.some((entry) => entry.id === id)) return;
    this.activeId = id;
    this.persistRuntimes();
    this.emit();
  }

  refreshConnection(id?: string): void {
    const target = id
      ? this.connections.find((entry) => entry.id === id)
      : this.activeConnection();
    target?.store.refresh();
  }

  disconnectConnection(id?: string): void {
    const targetId = id ?? this.activeId;
    if (!targetId) {
      this.fallbackStore.disconnect();
      return;
    }
    const index = this.connections.findIndex((entry) => entry.id === targetId);
    if (index === -1) return;
    const [removed] = this.connections.splice(index, 1);
    if (!removed) return;
    const normalizedUrl = removed.serviceUrl;
    removed.unsubscribe();
    removed.store.disconnect();
    if (normalizedUrl) {
      this.disconnectedStores.set(normalizedUrl, removed.store);
    }

    if (this.activeId === targetId) {
      const next = this.connections[index] ?? this.connections[index - 1] ?? null;
      this.activeId = next ? next.id : null;
    }
    if (this.connections.length === 0) {
      this.setFallbackStore(removed.store);
    }
    this.persistRuntimes();
    this.emit();
  }

  disconnectAll(): void {
    for (const entry of this.connections) {
      entry.unsubscribe();
      entry.store.disconnect();
    }
    this.connections = [];
    this.disconnectedStores.clear();
    this.activeId = null;
    this.fallbackStore.disconnect();
    this.emit();
  }

  private selectAttentionSession(store: WebClientStore, sessionId: string): void {
    const snap = store.getSnapshot();
    const session = snap.sessions.find((item) => item.session_id === sessionId);
    const owningForeground =
      session && isBackgroundSession(session)
        ? findOwningForegroundSessionId(sessionId, snap.sessions)
        : null;
    store.selectSession(owningForeground ?? sessionId);
  }

  jumpToAttention(connectionId: string, sessionId: string): void {
    const target = this.connections.find((entry) => entry.id === connectionId);
    if (!target) return;
    this.activeId = target.id;
    this.selectAttentionSession(target.store, sessionId);
    this.emit();
  }

  openActiveAttentionSession(sessionId: string): void {
    if (this.activeId) {
      this.jumpToAttention(this.activeId, sessionId);
      return;
    }
    this.selectAttentionSession(this.getActiveStore(), sessionId);
  }
}

export const connectionManager = new ConnectionManager();
