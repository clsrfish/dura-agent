import type { JsonObject, SessionSummary } from "../api/types";
import { isObject, isString } from "../api/validators";

const SUBAGENT_METADATA_KEY = "duraagent.subagent";

export type SessionMode = "foreground" | "background";

export interface SubagentMeta {
  parentSessionId: string;
  name: string | null;
}

export interface ForkSourceMeta {
  parentSessionId: string;
  forkSequence: number;
}

export function getForkSourceMeta(metadata?: JsonObject): ForkSourceMeta | null {
  if (!metadata) return null;
  const raw = metadata.fork_source;
  if (!isObject(raw)) return null;
  const parent = raw.parent_session_id;
  const seq = raw.fork_sequence;
  if (
    !isString(parent) ||
    parent.trim().length === 0 ||
    typeof seq !== "number" ||
    !Number.isInteger(seq) ||
    seq < 0
  ) {
    return null;
  }
  return {
    parentSessionId: parent.trim(),
    forkSequence: seq,
  };
}

export interface SessionTreeNode {
  session: SessionSummary;
  subagent: SubagentMeta | null;
  children: SessionTreeNode[];
  depth: number;
}

export function getSessionTitle(metadata?: JsonObject): string | null {
  if (!metadata) return null;
  const raw = metadata.title;
  return isString(raw) && raw.trim().length > 0 ? raw.trim() : null;
}

const DEFAULT_AUTO_TITLE_MAX_LENGTH = 60;

export function deriveSessionTitle(
  prompt: string,
  maxLength = DEFAULT_AUTO_TITLE_MAX_LENGTH,
): string | null {
  const collapsed = prompt.trim().replace(/\s+/g, " ");
  if (!collapsed) return null;
  const cleaned = collapsed.replace(/^[#>*\-•\s]+/, "").trim() || collapsed;
  if (cleaned.length <= maxLength) return cleaned;
  const budget = maxLength - 1;
  const cut = cleaned.slice(0, budget);
  const lastSpace = cut.lastIndexOf(" ");
  const truncated =
    lastSpace >= Math.floor(budget / 2) ? cut.slice(0, lastSpace).trimEnd() : cut.trimEnd();
  return `${truncated}…`;
}

export function isSessionArchived(metadata?: JsonObject): boolean {
  if (!metadata) return false;
  if (typeof metadata.archived === "boolean") return metadata.archived;
  return isString(metadata.archived_at) && metadata.archived_at.trim().length > 0;
}

export function isArchivedSession(session: SessionSummary): boolean {
  return isSessionArchived(session.metadata);
}

export function matchesSessionQuery(session: SessionSummary, query: string): boolean {
  const needle = query.trim().toLowerCase();
  if (!needle) return true;
  if (session.session_id.toLowerCase().includes(needle)) return true;
  const title = getSessionTitle(session.metadata);
  return title !== null && title.toLowerCase().includes(needle);
}

function getSessionMode(metadata?: JsonObject): SessionMode | null {
  if (!metadata) return null;
  if (metadata.mode === "foreground") return "foreground";
  if (metadata.mode === "background") return "background";
  return null;
}

export function getSubagentMeta(metadata?: JsonObject): SubagentMeta | null {
  if (!metadata) return null;
  const raw = metadata[SUBAGENT_METADATA_KEY];
  if (!isObject(raw)) return null;
  const parent = raw.parent_session_id;
  if (!isString(parent) || parent.trim().length === 0) return null;
  const name = isString(raw.name) && raw.name.trim().length > 0 ? raw.name.trim() : null;
  return {
    parentSessionId: parent.trim(),
    name,
  };
}

export function isBackgroundSession(session: SessionSummary): boolean {
  return getSessionMode(session.metadata) === "background";
}

/**
 * Find the nearest owning foreground ancestor of `sessionId`, cycle-safely.
 * Returns `null` when no foreground ancestor exists in `sessions`.
 */
export function findOwningForegroundSessionId(
  sessionId: string,
  sessions: readonly SessionSummary[],
): string | null {
  const byId = new Map<string, SessionSummary>();
  for (const item of sessions) {
    byId.set(item.session_id, item);
  }
  const visited = new Set<string>([sessionId]);
  let current = byId.get(sessionId);
  while (current) {
    const parentId = getSubagentMeta(current.metadata)?.parentSessionId ?? null;
    if (parentId === null || visited.has(parentId)) return null;
    visited.add(parentId);
    const parent = byId.get(parentId);
    if (!parent) return null;
    if (!isBackgroundSession(parent)) return parent.session_id;
    current = parent;
  }
  return null;
}

/**
 * Find all descendant background sessions owned by `foregroundSessionId`, cycle-safely.
 * Traversal stops at any nested foreground session because that session owns its own descendants.
 */
export function getDescendantBackgroundSessionIds(
  foregroundSessionId: string,
  sessions: readonly SessionSummary[],
): string[] {
  const byId = new Map<string, SessionSummary>();
  const childrenOf = new Map<string, string[]>();
  for (const item of sessions) {
    byId.set(item.session_id, item);
    childrenOf.set(item.session_id, []);
  }
  for (const item of sessions) {
    const parentId = getSubagentMeta(item.metadata)?.parentSessionId ?? null;
    if (parentId !== null && parentId !== item.session_id && byId.has(parentId)) {
      childrenOf.get(parentId)!.push(item.session_id);
    }
  }

  const root = byId.get(foregroundSessionId);
  if (!root || isBackgroundSession(root)) return [];

  const result: string[] = [];
  const visited = new Set<string>([foregroundSessionId]);
  const stack: string[] = [...(childrenOf.get(foregroundSessionId) ?? [])].reverse();
  while (stack.length > 0) {
    const sid = stack.pop()!;
    if (visited.has(sid)) continue;
    visited.add(sid);
    const child = byId.get(sid);
    if (!child || !isBackgroundSession(child)) continue;
    result.push(sid);
    const grandChildren = childrenOf.get(sid) ?? [];
    for (let i = grandChildren.length - 1; i >= 0; i -= 1) {
      stack.push(grandChildren[i]!);
    }
  }
  return result;
}

/**
 * Build a cycle-safe forest of sessions from `duraagent.subagent.parent_session_id`.
 * Preserves input ordering and guarantees every session appears exactly once even in pure cycles.
 */
export function buildSessionTree(sessions: readonly SessionSummary[]): SessionTreeNode[] {
  const byId = new Map<string, SessionSummary>();
  const childrenOf = new Map<string, string[]>();
  const parentOf = new Map<string, string | null>();

  for (const item of sessions) {
    byId.set(item.session_id, item);
    childrenOf.set(item.session_id, []);
  }

  for (const item of sessions) {
    const sid = item.session_id;
    const subagent = getSubagentMeta(item.metadata);
    const parentId = subagent?.parentSessionId ?? null;
    if (parentId !== null && byId.has(parentId) && parentId !== sid) {
      parentOf.set(sid, parentId);
      childrenOf.get(parentId)!.push(sid);
    } else {
      parentOf.set(sid, null);
    }
  }

  const visited = new Set<string>();

  const buildNode = (sid: string, ancestry: Set<string>, depth: number): SessionTreeNode => {
    visited.add(sid);
    const nextAncestry = new Set(ancestry);
    nextAncestry.add(sid);
    const childNodes: SessionTreeNode[] = [];
    for (const childId of childrenOf.get(sid) ?? []) {
      if (nextAncestry.has(childId) || visited.has(childId)) continue;
      childNodes.push(buildNode(childId, nextAncestry, depth + 1));
    }
    const session = byId.get(sid)!;
    const subagent = getSubagentMeta(session.metadata);
    return {
      session,
      subagent,
      children: childNodes,
      depth,
    };
  };

  const roots: SessionTreeNode[] = [];
  for (const item of sessions) {
    const sid = item.session_id;
    if (parentOf.get(sid) === null && !visited.has(sid)) {
      roots.push(buildNode(sid, new Set(), 0));
    }
  }
  // Break any remaining pure cycles deterministically so no session is ever dropped.
  for (const item of sessions) {
    const sid = item.session_id;
    if (!visited.has(sid)) {
      roots.push(buildNode(sid, new Set(), 0));
    }
  }
  return roots;
}

function treeContainsSession(node: SessionTreeNode, sessionId: string): boolean {
  if (node.session.session_id === sessionId) return true;
  return node.children.some((child) => treeContainsSession(child, sessionId));
}

export function findSessionTreeForSession(
  sessionId: string,
  sessions: readonly SessionSummary[],
): SessionTreeNode | null {
  const forest = buildSessionTree(sessions);
  return forest.find((root) => treeContainsSession(root, sessionId)) ?? null;
}

export function collectSessionTreeSummaries(node: SessionTreeNode): SessionSummary[] {
  const result: SessionSummary[] = [node.session];
  for (const child of node.children) {
    result.push(...collectSessionTreeSummaries(child));
  }
  return result;
}

export interface SidebarSessionGroups {
  attention: SessionSummary[];
  foreground: SessionTreeNode[];
  background: SessionTreeNode[];
}

/**
 * Partition sessions for the sidebar:
 * - `attention`: flat list of all sessions with `needs_attention === true`
 * - `foreground`: foreground roots with all nested subagents (including background workers) kept
 *   under their owning foreground parent
 * - `background`: only orphan background trees with no foreground ancestor
 */
export function groupSidebarSessions(sessions: readonly SessionSummary[]): SidebarSessionGroups {
  const attention = sessions.filter(
    (item) => !isArchivedSession(item) && item.needs_attention === true,
  );
  const fullTree = buildSessionTree(sessions);

  const foreground: SessionTreeNode[] = [];
  const background: SessionTreeNode[] = [];

  const reindexDepth = (node: SessionTreeNode, depth: number): SessionTreeNode => ({
    ...node,
    depth,
    children: node.children.map((child) => reindexDepth(child, depth + 1)),
  });

  const collectBackgroundRoot = (node: SessionTreeNode, depth: number): SessionTreeNode => {
    const keptChildren: SessionTreeNode[] = [];
    for (const child of node.children) {
      if (!isBackgroundSession(child.session)) {
        foreground.push(reindexDepth(child, 0));
      } else {
        keptChildren.push(collectBackgroundRoot(child, depth + 1));
      }
    }
    return {
      ...node,
      depth,
      children: keptChildren,
    };
  };

  for (const root of fullTree) {
    if (isBackgroundSession(root.session)) {
      background.push(collectBackgroundRoot(root, 0));
    } else {
      foreground.push(reindexDepth(root, 0));
    }
  }

  return { attention, foreground, background };
}
