import type { ContentBlockInput, DraftAttachment, JsonValue } from "../api/types";
import { isObject, isString } from "../api/validators";

export const MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024;
export const MAX_TOTAL_ATTACHMENT_BYTES = 6 * 1024 * 1024;
export const MAX_ATTACHMENTS = 6;

const ALLOWED_IMAGE_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/gif",
  "image/webp",
]);

const TEXT_EXTENSIONS = new Set([
  ".txt",
  ".md",
  ".markdown",
  ".json",
  ".py",
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".mjs",
  ".cjs",
  ".css",
  ".html",
  ".htm",
  ".xml",
  ".yaml",
  ".yml",
  ".toml",
  ".ini",
  ".cfg",
  ".conf",
  ".csv",
  ".tsv",
  ".log",
  ".sql",
  ".sh",
  ".bash",
  ".zsh",
  ".rs",
  ".go",
  ".java",
  ".c",
  ".h",
  ".cpp",
  ".hpp",
  ".diff",
  ".patch",
]);

export function formatByteSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function estimateBlockBytes(block: ContentBlockInput): number {
  if (block.type === "image" && block.data) {
    return Math.floor((block.data.length * 3) / 4);
  }
  if (block.text) {
    return new TextEncoder().encode(block.text).length;
  }
  if (block.data) {
    return Math.floor((block.data.length * 3) / 4);
  }
  return 0;
}

function fileExtension(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot).toLowerCase() : "";
}

function isSupportedTextFile(file: File): boolean {
  if (file.type.startsWith("text/")) return true;
  if (
    file.type === "application/json" ||
    file.type === "application/xml" ||
    file.type === "application/javascript" ||
    file.type === "application/x-yaml"
  ) {
    return true;
  }
  return TEXT_EXTENSIONS.has(fileExtension(file.name));
}

function readAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}.`));
    reader.onload = () => {
      const result = reader.result;
      if (typeof result !== "string") {
        reject(new Error(`Failed to encode ${file.name}.`));
        return;
      }
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.readAsDataURL(file);
  });
}

export async function readFilesAsAttachments(
  files: FileList | File[],
  existing: DraftAttachment[],
): Promise<{ added: DraftAttachment[]; error: string | null }> {
  const list = Array.from(files);
  const added: DraftAttachment[] = [];
  let totalBytes = existing.reduce((sum, item) => sum + item.sizeBytes, 0);

  for (const file of list) {
    if (existing.length + added.length >= MAX_ATTACHMENTS) {
      return {
        added,
        error: `You can attach up to ${MAX_ATTACHMENTS} files per message.`,
      };
    }
    if (file.size > MAX_ATTACHMENT_BYTES) {
      return {
        added,
        error: `${file.name} exceeds the ${formatByteSize(MAX_ATTACHMENT_BYTES)} per-file limit.`,
      };
    }
    if (totalBytes + file.size > MAX_TOTAL_ATTACHMENT_BYTES) {
      return {
        added,
        error: `Total attachments exceed the ${formatByteSize(MAX_TOTAL_ATTACHMENT_BYTES)} limit.`,
      };
    }

    const name = file.name.trim() || "attachment";
    if (ALLOWED_IMAGE_TYPES.has(file.type)) {
      const base64 = await readAsBase64(file);
      added.push({
        id: crypto.randomUUID(),
        sizeBytes: file.size,
        block: {
          type: "image",
          name,
          media_type: file.type,
          data: base64,
        },
      });
      totalBytes += file.size;
      continue;
    }

    if (isSupportedTextFile(file)) {
      const text = await file.text();
      added.push({
        id: crypto.randomUUID(),
        sizeBytes: file.size,
        block: {
          type: "file",
          name,
          media_type: file.type || "text/plain",
          text,
        },
      });
      totalBytes += file.size;
      continue;
    }

    return {
      added,
      error: `Unsupported file type for ${name}. Attach text/code files or PNG/JPEG/GIF/WebP images.`,
    };
  }

  return { added, error: null };
}

/**
 * Decode `UserInputEvent.fields.content_blocks` from codec.py's wire format
 * (`{ tuple: [{ type: "ContentBlock", fields: { ... } }] }`) or a plain array.
 */
export function decodeHistoryContentBlocks(raw: JsonValue | undefined): ContentBlockInput[] {
  if (!raw) return [];
  const items: JsonValue[] = Array.isArray(raw)
    ? raw
    : isObject(raw) && Array.isArray(raw.tuple)
      ? raw.tuple
      : [];

  const blocks: ContentBlockInput[] = [];
  for (const item of items) {
    if (!isObject(item)) continue;
    const fields =
      item.type === "ContentBlock" && isObject(item.fields) ? item.fields : item;
    if (
      fields.type !== "text" &&
      fields.type !== "image" &&
      fields.type !== "file"
    ) {
      continue;
    }
    const block: ContentBlockInput = { type: fields.type };
    if (isString(fields.text)) block.text = fields.text;
    if (isString(fields.media_type)) block.media_type = fields.media_type;
    if (isString(fields.data)) block.data = fields.data;
    if (isString(fields.name)) block.name = fields.name;
    blocks.push(block);
  }
  return blocks;
}
