import { Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import type { JsonObject, JsonSchemaProperty, JsonValue } from "../api/types";
import { isObject } from "../api/validators";
import {
  buildDefaultObjectFromSchema,
  isNullableSchema,
  primarySchemaType,
  resolveSchemaControlKind,
} from "../state/extensions";

interface SchemaFormProps {
  schema: JsonSchemaProperty;
  value: JsonObject;
  disabled?: boolean;
  idPrefix?: string;
  emptyText?: string;
  onChange: (next: JsonObject) => void;
}

interface StringArrayFieldProps {
  items: string[];
  disabled?: boolean;
  onChange: (next: string[]) => void;
}

function StringArrayField({ items, disabled = false, onChange }: StringArrayFieldProps) {
  const [draft, setDraft] = useState("");

  const addItem = () => {
    const trimmed = draft.trim();
    if (!trimmed) return;
    onChange([...items, trimmed]);
    setDraft("");
  };

  return (
    <div className="space-y-1.5">
      {items.length > 0 && (
        <ul className="flex flex-wrap gap-1.5">
          {items.map((item, idx) => (
            <li
              key={`${item}-${idx}`}
              className="inline-flex items-center gap-1 rounded-md border border-neutral-200 bg-neutral-50 px-2 py-0.5 text-xs text-neutral-800"
            >
              <span className="font-mono-code text-[11px]">{item}</span>
              {!disabled && (
                <button
                  type="button"
                  aria-label={`Remove ${item}`}
                  onClick={() => onChange(items.filter((_, i) => i !== idx))}
                  className="text-neutral-400 hover:text-red-600"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
      {!disabled && (
        <div className="flex items-center gap-1.5">
          <input
            type="text"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                addItem();
              }
            }}
            placeholder="Add item…"
            className="h-8 min-w-0 flex-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={addItem}
            className="inline-flex h-8 items-center gap-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
          >
            <Plus className="h-3.5 w-3.5" />
            Add
          </button>
        </div>
      )}
    </div>
  );
}

interface JsonTextFieldProps {
  value: JsonValue;
  disabled?: boolean;
  onChange: (next: JsonValue) => void;
}

function JsonTextField({ value, disabled = false, onChange }: JsonTextFieldProps) {
  const serialized = JSON.stringify(value ?? null, null, 2);
  const [text, setText] = useState(serialized);
  const [parseError, setParseError] = useState<string | null>(null);

  const handleChange = (raw: string) => {
    setText(raw);
    try {
      const parsed = JSON.parse(raw) as JsonValue;
      setParseError(null);
      onChange(parsed);
    } catch (error) {
      setParseError(error instanceof Error ? error.message : "Invalid JSON");
    }
  };

  return (
    <div className="space-y-1">
      <textarea
        rows={4}
        disabled={disabled}
        value={text}
        onChange={(e) => handleChange(e.target.value)}
        className="font-mono-code w-full rounded-md border border-neutral-200 bg-neutral-50/70 p-2 text-[11px] text-neutral-900 focus:border-neutral-400 focus:bg-white focus:outline-none disabled:opacity-60"
      />
      {parseError && <p className="text-[11px] text-red-600">{parseError}</p>}
    </div>
  );
}

interface RecordFieldProps {
  value: JsonObject;
  disabled?: boolean;
  onChange: (next: JsonObject) => void;
}

function RecordField({ value, disabled = false, onChange }: RecordFieldProps) {
  const [newKey, setNewKey] = useState("");
  const [newVal, setNewVal] = useState("");
  const entries = Object.entries(value);

  const addEntry = () => {
    const trimmedKey = newKey.trim();
    if (!trimmedKey) return;
    onChange({ ...value, [trimmedKey]: newVal });
    setNewKey("");
    setNewVal("");
  };

  const removeEntry = (keyToRemove: string) => {
    const next = { ...value };
    delete next[keyToRemove];
    onChange(next);
  };

  return (
    <div className="space-y-1.5">
      {entries.length > 0 && (
        <div className="space-y-1.5">
          {entries.map(([k, v]) => (
            <div key={k} className="flex items-center gap-1.5">
              <span className="font-mono-code inline-flex h-8 min-w-[96px] items-center rounded-md border border-neutral-200 bg-neutral-50 px-2 text-[11px] text-neutral-700">
                {k}
              </span>
              <input
                type="text"
                disabled={disabled}
                value={typeof v === "string" ? v : JSON.stringify(v)}
                onChange={(e) => onChange({ ...value, [k]: e.target.value })}
                className="h-8 min-w-0 flex-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900 focus:border-neutral-400 focus:outline-none disabled:opacity-60"
              />
              {!disabled && (
                <button
                  type="button"
                  aria-label={`Remove ${k}`}
                  onClick={() => removeEntry(k)}
                  className="inline-flex h-8 w-8 items-center justify-center rounded-md text-neutral-400 hover:bg-neutral-100 hover:text-red-600"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          ))}
        </div>
      )}
      {!disabled && (
        <div className="flex items-center gap-1.5">
          <input
            type="text"
            value={newKey}
            onChange={(e) => setNewKey(e.target.value)}
            placeholder="Key…"
            className="font-mono-code h-8 w-32 rounded-md border border-neutral-200 bg-white px-2 text-[11px] text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none"
          />
          <input
            type="text"
            value={newVal}
            onChange={(e) => setNewVal(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                addEntry();
              }
            }}
            placeholder="Value…"
            className="h-8 min-w-0 flex-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={addEntry}
            className="inline-flex h-8 items-center gap-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
          >
            <Plus className="h-3.5 w-3.5" />
            Add
          </button>
        </div>
      )}
    </div>
  );
}

interface ObjectArrayFieldProps {
  itemSchema: JsonSchemaProperty;
  items: JsonObject[];
  fieldKey: string;
  idPrefix: string;
  disabled?: boolean;
  onChange: (next: JsonObject[]) => void;
}

function ObjectArrayField({
  itemSchema,
  items,
  fieldKey,
  idPrefix,
  disabled = false,
  onChange,
}: ObjectArrayFieldProps) {
  const handleAdd = () => {
    onChange([...items, buildDefaultObjectFromSchema(itemSchema)]);
  };

  const handleUpdate = (index: number, nextItem: JsonObject) => {
    const next = items.slice();
    next[index] = nextItem;
    onChange(next);
  };

  const handleRemove = (index: number) => {
    onChange(items.filter((_, idx) => idx !== index));
  };

  return (
    <div className="space-y-2.5">
      {items.length === 0 ? (
        <p className="rounded-md border border-dashed border-neutral-200 bg-neutral-50/60 px-3 py-2.5 text-[11px] text-neutral-500">
          No items configured.
        </p>
      ) : (
        <div className="space-y-2.5">
          {items.map((item, idx) => (
            <div
              key={`${fieldKey}-${idx}`}
              className="rounded-lg border border-neutral-200 bg-neutral-50/40 p-3"
            >
              <div className="mb-2.5 flex items-center justify-between">
                <span className="text-[11px] font-medium text-neutral-500">
                  #{idx + 1}
                </span>
                {!disabled && (
                  <button
                    type="button"
                    aria-label={`Remove item ${idx + 1}`}
                    onClick={() => handleRemove(idx)}
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-neutral-500 hover:bg-red-50 hover:text-red-600"
                  >
                    <Trash2 className="h-3 w-3" />
                    Remove
                  </button>
                )}
              </div>
              <SchemaForm
                schema={itemSchema}
                value={item}
                disabled={disabled}
                idPrefix={`${idPrefix}-${fieldKey}-${idx}`}
                onChange={(nextItem) => handleUpdate(idx, nextItem)}
              />
            </div>
          ))}
        </div>
      )}
      {!disabled && (
        <button
          type="button"
          onClick={handleAdd}
          className="inline-flex h-8 items-center gap-1.5 rounded-md border border-neutral-200 bg-white px-2.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
        >
          <Plus className="h-3.5 w-3.5" />
          Add item
        </button>
      )}
    </div>
  );
}

export function SchemaForm({
  schema,
  value,
  disabled = false,
  idPrefix = "schema-field",
  emptyText = "This extension has no configurable fields.",
  onChange,
}: SchemaFormProps) {
  const properties = schema.properties ?? {};
  const entries = Object.entries(properties);
  const requiredSet = new Set(schema.required ?? []);

  if (entries.length === 0) {
    return (
      <p className="rounded-md border border-dashed border-neutral-200 bg-neutral-50/60 px-3 py-4 text-xs text-neutral-500">
        {emptyText}
      </p>
    );
  }

  const setField = (key: string, nextFieldValue: JsonValue) => {
    onChange({ ...value, [key]: nextFieldValue });
  };

  return (
    <div className="space-y-4">
      {entries.map(([key, prop]) => {
        const label = prop.title || key;
        const required = requiredSet.has(key);
        const nullable = isNullableSchema(prop);
        const control = resolveSchemaControlKind(prop);
        const current = value[key] !== undefined ? value[key] : prop.default;
        const fieldId = `${idPrefix}-${key}`;

        return (
          <div key={key} className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={fieldId}
                className="flex items-center gap-1.5 text-xs font-medium text-neutral-800"
              >
                <span>{label}</span>
                {required && <span className="text-red-500">*</span>}
                {prop["x-secret"] && (
                  <span className="rounded border border-amber-200/80 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-700">
                    env var
                  </span>
                )}
              </label>
              <span className="font-mono-code text-[10px] text-neutral-400">{key}</span>
            </div>

            {prop.description && (
              <p className="text-[11px] leading-relaxed text-neutral-500">{prop.description}</p>
            )}

            {control === "boolean" && (
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-neutral-700">
                <input
                  id={fieldId}
                  type="checkbox"
                  disabled={disabled}
                  checked={Boolean(current)}
                  onChange={(e) => setField(key, e.target.checked)}
                  className="h-4 w-4 rounded border-neutral-300 text-neutral-900 focus:ring-neutral-500"
                />
                <span>{current ? "Enabled" : "Disabled"}</span>
              </label>
            )}

            {control === "enum" && (
              <select
                id={fieldId}
                disabled={disabled}
                value={current === null || current === undefined ? "" : String(current)}
                onChange={(e) => {
                  const raw = e.target.value;
                  if (raw === "" && nullable) {
                    setField(key, null);
                    return;
                  }
                  const match = prop.enum?.find((opt) => String(opt) === raw);
                  setField(key, match !== undefined ? match : raw);
                }}
                className="h-8 w-full rounded-md border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900 focus:border-neutral-400 focus:outline-none disabled:opacity-60"
              >
                {nullable && <option value="">(none)</option>}
                {(prop.enum ?? []).map((opt) => (
                  <option key={String(opt)} value={String(opt)}>
                    {String(opt)}
                  </option>
                ))}
              </select>
            )}

            {control === "number" && (
              <input
                id={fieldId}
                type="number"
                disabled={disabled}
                min={prop.minimum}
                max={prop.maximum}
                step={primarySchemaType(prop) === "integer" ? 1 : "any"}
                value={typeof current === "number" ? String(current) : ""}
                placeholder={nullable ? "null" : undefined}
                onChange={(e) => {
                  const raw = e.target.value.trim();
                  if (raw === "") {
                    setField(key, nullable ? null : 0);
                    return;
                  }
                  const parsed =
                    primarySchemaType(prop) === "integer"
                      ? Number.parseInt(raw, 10)
                      : Number.parseFloat(raw);
                  if (!Number.isNaN(parsed)) {
                    setField(key, parsed);
                  }
                }}
                className="h-8 w-full rounded-md border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900 focus:border-neutral-400 focus:outline-none disabled:opacity-60"
              />
            )}

            {control === "string" && (
              <input
                id={fieldId}
                type="text"
                disabled={disabled}
                value={typeof current === "string" ? current : ""}
                placeholder={nullable ? "(unset)" : undefined}
                onChange={(e) => {
                  const raw = e.target.value;
                  if (raw === "" && nullable) {
                    setField(key, null);
                  } else {
                    setField(key, raw);
                  }
                }}
                className="h-8 w-full rounded-md border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-400 focus:outline-none disabled:opacity-60"
              />
            )}

            {control === "string_array" && (
              <StringArrayField
                items={Array.isArray(current) ? current.map((v) => String(v)) : []}
                disabled={disabled}
                onChange={(nextItems) => setField(key, nextItems)}
              />
            )}

            {control === "object_array" && prop.items && (
              <ObjectArrayField
                itemSchema={prop.items}
                items={
                  Array.isArray(current)
                    ? current.filter((item): item is JsonObject => isObject(item))
                    : []
                }
                fieldKey={key}
                idPrefix={idPrefix}
                disabled={disabled}
                onChange={(nextItems) => setField(key, nextItems)}
              />
            )}

            {control === "object" && (
              <div className="rounded-lg border border-neutral-200 bg-neutral-50/40 p-3">
                <SchemaForm
                  schema={prop}
                  value={isObject(current) ? current : {}}
                  disabled={disabled}
                  idPrefix={`${idPrefix}-${key}`}
                  onChange={(nextObj) => setField(key, nextObj)}
                />
              </div>
            )}

            {control === "record" && (
              <RecordField
                value={isObject(current) ? current : {}}
                disabled={disabled}
                onChange={(nextObj) => setField(key, nextObj)}
              />
            )}

            {control === "json" && (
              <JsonTextField
                key={`${key}-${JSON.stringify(value[key] === undefined)}`}
                value={current ?? null}
                disabled={disabled}
                onChange={(nextJson) => setField(key, nextJson)}
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
