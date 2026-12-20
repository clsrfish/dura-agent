import { it } from "vitest";

export interface SpecClause {
  given: string | readonly string[];
  when: string | readonly string[];
  then: string | readonly string[];
}

function normalizeClause(
  label: keyof SpecClause,
  clause: string | readonly string[],
): string {
  const parts = (typeof clause === "string" ? [clause] : clause).map((part) =>
    part.trim(),
  );
  if (parts.length === 0 || parts.some((part) => part.length === 0)) {
    throw new Error(
      `Spec "${label}" clause must be a non-empty string or non-empty array of non-empty strings.`,
    );
  }
  return parts.join(" and ");
}

export function formatSpecName(clause: SpecClause): string {
  const given = normalizeClause("given", clause.given);
  const when = normalizeClause("when", clause.when);
  const then = normalizeClause("then", clause.then);
  return `Given ${given}, when ${when}, then ${then}`;
}

export function spec(
  clause: SpecClause,
  fn: () => void | Promise<void>,
  timeout?: number,
): void {
  it(formatSpecName(clause), fn, timeout);
}
