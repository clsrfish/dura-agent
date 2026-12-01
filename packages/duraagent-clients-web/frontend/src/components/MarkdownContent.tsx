import { Check, Copy } from "lucide-react";
import { Children, isValidElement, type ReactNode, useState } from "react";
import Markdown, { type Components } from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";

const SAFE_SCHEMES = new Set(["http:", "https:", "mailto:"]);

export function sanitizeHref(raw: string | undefined): string | null {
  if (!raw) return null;
  // Strip ASCII control characters and surrounding whitespace before scheme inspection.
  const cleaned = raw.replace(/[\u0000-\u001f\u007f]/g, "").trim();
  if (!cleaned) return null;
  if (cleaned.startsWith("#")) return cleaned;
  if (cleaned.startsWith("/") && !cleaned.startsWith("//")) return cleaned;
  try {
    const parsed = new URL(cleaned);
    if (SAFE_SCHEMES.has(parsed.protocol.toLowerCase())) {
      return parsed.href;
    }
    return null;
  } catch {
    return null;
  }
}

function extractText(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractText).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) {
    return extractText(node.props.children);
  }
  return "";
}

function extractLanguage(node: ReactNode): string | null {
  const child = Children.toArray(node)[0];
  if (!isValidElement<{ className?: string }>(child)) return null;
  const className = child.props.className ?? "";
  const match = /language-([a-zA-Z0-9_+-]+)/.exec(className);
  return match?.[1] ?? null;
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const [copied, setCopied] = useState(false);
  const language = extractLanguage(children);
  const rawText = extractText(children).replace(/\n$/, "");

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(rawText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API may be unavailable in restricted contexts.
    }
  };

  return (
    <div className="my-2.5 overflow-hidden rounded-lg border border-neutral-200 bg-neutral-50">
      <div className="flex items-center justify-between border-b border-neutral-200/80 bg-neutral-100/70 px-3 py-1.5">
        <span className="font-mono-code text-[11px] font-medium text-neutral-500">
          {language ?? "code"}
        </span>
        <button
          type="button"
          onClick={() => void handleCopy()}
          aria-label="Copy code"
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-neutral-600 transition-colors hover:bg-neutral-200/70 hover:text-neutral-900"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-emerald-600" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="font-mono-code overflow-x-auto p-3 text-xs leading-relaxed text-neutral-800">
        {children}
      </pre>
    </div>
  );
}

const MARKDOWN_COMPONENTS: Components = {
  a({ href, children }) {
    const safe = sanitizeHref(href);
    if (!safe) {
      return <span className="text-neutral-600 underline decoration-dotted">{children}</span>;
    }
    return (
      <a
        href={safe}
        target="_blank"
        rel="noopener noreferrer"
        className="font-medium text-neutral-900 underline decoration-neutral-400 underline-offset-2 hover:decoration-neutral-900"
      >
        {children}
      </a>
    );
  },
  // Never emit <img> (CSP default-src 'none' & zero-img safety invariant).
  img({ alt, src }) {
    const label = alt?.trim() || "image";
    const safe = sanitizeHref(src);
    if (safe) {
      return (
        <a
          href={safe}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center rounded border border-neutral-200 bg-neutral-50 px-1.5 py-0.5 text-xs text-neutral-700 underline decoration-neutral-400 hover:border-neutral-300"
        >
          {`[Image: ${label}]`}
        </a>
      );
    }
    return <span className="text-xs text-neutral-500">{`[Image: ${label}]`}</span>;
  },
  pre({ children }) {
    return <CodeBlock>{children}</CodeBlock>;
  },
  code({ className, children, ...rest }) {
    const isBlock = Boolean(className && (className.includes("language-") || className.includes("hljs")));
    if (isBlock) {
      return (
        <code className={className} {...rest}>
          {children}
        </code>
      );
    }
    return (
      <code
        className="font-mono-code rounded bg-neutral-200/60 px-1.5 py-0.5 text-[0.85em] text-neutral-900"
        {...rest}
      >
        {children}
      </code>
    );
  },
  h1({ children }) {
    return <h1 className="mt-4 mb-2 text-base font-semibold tracking-tight text-neutral-900 first:mt-0">{children}</h1>;
  },
  h2({ children }) {
    return <h2 className="mt-3.5 mb-1.5 text-sm font-semibold tracking-tight text-neutral-900 first:mt-0">{children}</h2>;
  },
  h3({ children }) {
    return <h3 className="mt-3 mb-1 text-sm font-medium text-neutral-900 first:mt-0">{children}</h3>;
  },
  h4({ children }) {
    return <h4 className="mt-2.5 mb-1 text-xs font-semibold text-neutral-800 first:mt-0">{children}</h4>;
  },
  p({ children }) {
    return <p className="my-2 leading-relaxed first:mt-0 last:mb-0">{children}</p>;
  },
  ul({ children }) {
    return <ul className="my-2 list-disc space-y-1 pl-5 first:mt-0 last:mb-0">{children}</ul>;
  },
  ol({ children }) {
    return <ol className="my-2 list-decimal space-y-1 pl-5 first:mt-0 last:mb-0">{children}</ol>;
  },
  li({ children }) {
    return <li className="leading-relaxed">{children}</li>;
  },
  blockquote({ children }) {
    return (
      <blockquote className="my-2.5 border-l-2 border-neutral-300 pl-3 text-neutral-600 italic first:mt-0 last:mb-0">
        {children}
      </blockquote>
    );
  },
  hr() {
    return <hr className="my-3 border-neutral-200" />;
  },
  table({ children }) {
    return (
      <div className="my-2.5 overflow-x-auto rounded-lg border border-neutral-200">
        <table className="w-full border-collapse text-left text-xs">{children}</table>
      </div>
    );
  },
  thead({ children }) {
    return <thead className="border-b border-neutral-200 bg-neutral-50 text-neutral-700">{children}</thead>;
  },
  th({ children }) {
    return <th className="px-3 py-2 font-semibold">{children}</th>;
  },
  td({ children }) {
    return <td className="border-t border-neutral-100 px-3 py-1.5 text-neutral-700">{children}</td>;
  },
};

interface MarkdownContentProps {
  content: string;
  className?: string;
}

export function MarkdownContent({ content, className = "" }: MarkdownContentProps) {
  return (
    <div className={`min-w-0 break-words text-sm text-neutral-800 ${className}`}>
      <Markdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[[rehypeHighlight, { detect: false, ignoreMissing: true }]]}
        components={MARKDOWN_COMPONENTS}
      >
        {content}
      </Markdown>
    </div>
  );
}
