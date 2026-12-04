import type { SessionSummary } from "../api/types";
import { getSessionTitle } from "./sessionTree";

export type NotificationPermissionState = "granted" | "denied" | "default" | "unsupported";

export function getNotificationPermission(): NotificationPermissionState {
  if (typeof window === "undefined" || typeof window.Notification === "undefined") {
    return "unsupported";
  }
  return window.Notification.permission;
}

export function isTabUnfocused(): boolean {
  if (typeof document === "undefined") return false;
  return document.hidden || !document.hasFocus();
}

export async function requestNotificationPermission(): Promise<NotificationPermissionState> {
  if (typeof window === "undefined" || typeof window.Notification === "undefined") {
    return "unsupported";
  }
  if (window.Notification.permission === "granted") {
    return "granted";
  }
  if (window.Notification.permission === "denied") {
    return "denied";
  }
  try {
    return await window.Notification.requestPermission();
  } catch {
    return window.Notification.permission;
  }
}

export function notifySessionTransition(
  previous: SessionSummary | undefined,
  next: SessionSummary,
  options: {
    enabled: boolean;
    onFocusSession: (sessionId: string) => void;
  },
): boolean {
  if (!options.enabled) return false;
  if (getNotificationPermission() !== "granted") return false;
  if (!isTabUnfocused()) return false;

  const label = getSessionTitle(next.metadata) ?? next.session_id;
  const enteredAttention = previous?.needs_attention !== true && next.needs_attention === true;
  const completedRun =
    previous?.execution_state === "running" &&
    next.execution_state === "idle" &&
    next.needs_attention !== true;

  if (!enteredAttention && !completedRun) return false;

  const title = enteredAttention
    ? "DuraAgent · Needs Attention"
    : "DuraAgent · Session Completed";
  const body = enteredAttention
    ? `${label} requires your input or approval.`
    : `${label} finished running.`;
  const tag = enteredAttention
    ? `duraagent-attention-${next.session_id}`
    : `duraagent-completed-${next.session_id}`;

  try {
    const notification = new window.Notification(title, { body, tag });
    notification.onclick = () => {
      window.focus();
      options.onFocusSession(next.session_id);
      notification.close();
    };
    return true;
  } catch {
    return false;
  }
}
