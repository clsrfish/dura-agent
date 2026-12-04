import { ChevronDown, ChevronRight, FileText, Image as ImageIcon, X } from "lucide-react";
import { useState } from "react";
import type { ContentBlockInput, DraftAttachment } from "../api/types";
import { estimateBlockBytes, formatByteSize } from "../state/attachments";

interface ComposerAttachmentChipsProps {
  attachments: DraftAttachment[];
  disabled?: boolean;
  onRemove: (id: string) => void;
}

export function ComposerAttachmentChips({
  attachments,
  disabled = false,
  onRemove,
}: ComposerAttachmentChipsProps) {
  if (attachments.length === 0) return null;

  return (
    <div
      data-composer-attachments="true"
      className="mb-2 flex flex-wrap gap-1.5 px-1"
    >
      {attachments.map((item) => {
        const name = item.block.name ?? (item.block.type === "image" ? "image" : "file");
        const isImage = item.block.type === "image";
        return (
          <span
            key={item.id}
            data-composer-attachment={name}
            data-attachment-type={item.block.type}
            className="inline-flex max-w-full items-center gap-1.5 rounded-lg border border-neutral-200 bg-neutral-50 px-2 py-1 text-[11px] text-neutral-700"
          >
            {isImage ? (
              <ImageIcon className="h-3.5 w-3.5 shrink-0 text-sky-600" aria-hidden="true" />
            ) : (
              <FileText className="h-3.5 w-3.5 shrink-0 text-neutral-500" aria-hidden="true" />
            )}
            <span className="max-w-[160px] truncate font-medium text-neutral-800">{name}</span>
            <span className="shrink-0 text-[10px] text-neutral-400">
              {formatByteSize(item.sizeBytes)}
            </span>
            <button
              type="button"
              disabled={disabled}
              aria-label={`Remove ${name}`}
              onClick={() => onRemove(item.id)}
              className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded text-neutral-400 hover:bg-neutral-200/80 hover:text-neutral-800 disabled:opacity-40"
            >
              <X className="h-3 w-3" />
            </button>
          </span>
        );
      })}
    </div>
  );
}

interface MessageAttachmentCardProps {
  block: ContentBlockInput;
  index: number;
}

function MessageAttachmentCard({ block, index }: MessageAttachmentCardProps) {
  const [expanded, setExpanded] = useState(false);
  const name = block.name ?? (block.type === "image" ? `image-${index + 1}` : `file-${index + 1}`);
  const isImage = block.type === "image";
  const bytes = estimateBlockBytes(block);
  const hasTextPreview = block.type === "file" && typeof block.text === "string" && block.text.length > 0;

  return (
    <div
      data-message-attachment={name}
      data-attachment-type={block.type}
      className="overflow-hidden rounded-lg border border-neutral-200/90 bg-white/90 text-xs text-neutral-700"
    >
      <div className="flex items-center gap-2 px-2.5 py-1.5">
        {isImage ? (
          <ImageIcon className="h-3.5 w-3.5 shrink-0 text-sky-600" aria-hidden="true" />
        ) : (
          <FileText className="h-3.5 w-3.5 shrink-0 text-neutral-500" aria-hidden="true" />
        )}
        <span className="min-w-0 flex-1 truncate font-medium text-neutral-800">{name}</span>
        {block.media_type && (
          <span className="shrink-0 rounded bg-neutral-100 px-1.5 py-0.5 font-mono-code text-[10px] text-neutral-500">
            {block.media_type}
          </span>
        )}
        {bytes > 0 && (
          <span className="shrink-0 text-[10px] text-neutral-400">{formatByteSize(bytes)}</span>
        )}
        {hasTextPreview && (
          <button
            type="button"
            aria-expanded={expanded}
            aria-label={expanded ? `Hide ${name} preview` : `Preview ${name}`}
            onClick={() => setExpanded((prev) => !prev)}
            className="inline-flex h-5 items-center gap-0.5 rounded px-1 text-[10px] font-medium text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
          >
            {expanded ? (
              <ChevronDown className="h-3 w-3" />
            ) : (
              <ChevronRight className="h-3 w-3" />
            )}
            <span>{expanded ? "Hide" : "Preview"}</span>
          </button>
        )}
      </div>

      {hasTextPreview && expanded && (
        <pre className="font-mono-code max-h-48 overflow-auto border-t border-neutral-100 bg-neutral-50/80 p-2.5 text-[11px] leading-relaxed text-neutral-800 whitespace-pre-wrap break-words">
          {block.text}
        </pre>
      )}
    </div>
  );
}

interface MessageAttachmentsProps {
  blocks: ContentBlockInput[];
}

export function MessageAttachments({ blocks }: MessageAttachmentsProps) {
  const visible = blocks.filter((b) => b.type === "image" || b.type === "file");
  if (visible.length === 0) return null;

  return (
    <div data-message-attachments="true" className="mt-2 space-y-1.5">
      {visible.map((block, index) => (
        <MessageAttachmentCard
          key={`${block.type}-${block.name ?? index}-${index}`}
          block={block}
          index={index}
        />
      ))}
    </div>
  );
}
