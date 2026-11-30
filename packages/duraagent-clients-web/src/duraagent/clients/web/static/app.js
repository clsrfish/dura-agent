"use strict";

const byId = (id) => document.getElementById(id);
const runtime = byId("runtime");
const session = byId("session");
let token = "";
let generation = 0;
let controller = null;
let modelController = null;
let modelGeneration = 0;
let runtimeId = null;
let sessionId = null;
let selectionVersion = 0;
let subscription = null;
let reconnectTimer = null;
let observation = null;
const creations = new Map();
const inputs = new Map();
const inquiries = new Map();
const ephemeral = new Map();
let activeInquiryGroup = null;
let refreshingInquiryGroup = null;

const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const text = (value) => typeof value === "string";
const integer = (value) => Number.isSafeInteger(value) && value >= 0;
const nullable = (value, check) => value === null || check(value);
const array = (value, check) => Array.isArray(value) && value.every(check);
const reference = (value) => object(value) && text(value.event_id) && text(value.type);
const call = (value) => object(value) && text(value.call_id) && text(value.kind)
  && ["before", "executing", "completed"].includes(value.status)
  && typeof value.waiting === "boolean" && object(value.request)
  && ["start", "result", "attempt_failure", "retry"].every((key) => nullable(value[key], object));
const configuration = (value) => object(value) && text(value.system_prompt)
  && integer(value.max_operations_per_run) && nullable(value.tools, (v) => array(v, text))
  && object(value.model) && text(value.model.name)
  && nullable(value.model.reasoning_effort, text)
  && nullable(value.model.context_window_tokens, integer)
  && object(value.extension_config) && Object.values(value.extension_config).every(object);
const resource = (value) => object(value) && text(value.session_id) && integer(value.version)
  && configuration(value.config) && object(value.metadata)
  && array(value.pending_inputs, reference) && array(value.calls, call);
const historyItem = (item) => object(item) && integer(item.index)
  && text(item.recorded_at) && object(item.event);
const ephemeralItem = (item) => object(item)
  && Object.keys(item).sort().join(",") === "call_id,data,kind,session_id,text,timestamp"
  && text(item.session_id) && item.session_id.trim().length > 0
  && text(item.call_id) && item.call_id.trim().length > 0
  && ["model_delta", "tool_progress"].includes(item.kind)
  && nullable(item.text, text)
  && text(item.timestamp) && item.timestamp.trim().length > 0;
const history = (value) => array(value, historyItem)
  && value.every((item, index) => item.index === index);
const identities = (value) => array(value, (item) => object(item) && text(item.session_id))
  && new Set(value.map((item) => item.session_id)).size === value.length;
const runtimes = (value) => object(value) && array(value.runtimes, text)
  && new Set(value.runtimes).size === value.runtimes.length;
const models = (value) => array(value, (item) => object(item)
  && ["name", "provider_id", "provider_type", "vendor", "model_id"].every((key) => text(item[key]))
  && item.name.trim().length > 0)
  && new Set(value.map((item) => item.name)).size === value.length;

function creationState() {
  if (!creations.has(runtimeId)) creations.set(runtimeId, {
    session_id: "", model: null, system_prompt: null, reasoning_effort: null, configuration: "",
    models: [], modelMessage: "Select a Runtime to discover models.", attempt: null,
  });
  return creations.get(runtimeId);
}

function inputState() {
  const key = JSON.stringify([runtimeId, sessionId]);
  if (!inputs.has(key)) inputs.set(key, { draft: "", attempt: null, warning: false });
  return inputs.get(key);
}

function observationState() {
  if (!observation || observation.runtime !== runtimeId || observation.session !== sessionId) {
    observation = { runtime: runtimeId, session: sessionId, stopped: false, events: [] };
  }
  return observation;
}

function renderAttempt(prefix, attempt) {
  byId(`${prefix}-status`).textContent = attempt?.message || "";
  byId(`${prefix}-status`).dataset.state = attempt?.uncertain ? "unknown" : attempt?.state || "";
  byId(`${prefix}-payload`).hidden = !attempt;
  byId(`${prefix}-payload`).textContent = attempt ? requestJSON(attempt.request) : "";
  byId(`retry-${prefix}`).hidden = !attempt || !["unknown", "rejected"].includes(attempt.state);
  byId(`edit-${prefix}`).hidden = !attempt || !["unknown", "rejected"].includes(attempt.state);
}

function renderWrites() {
  const connected = token !== "";
  byId("reconnect").disabled = !connected || sessionId === null;
  byId("create-panel").hidden = !connected || runtimeId === null;
  byId("input-panel").hidden = !connected || sessionId === null;
  if (connected && runtimeId !== null) {
    const state = creationState();
    const locked = state.attempt && state.attempt.state !== "accepted";
    byId("new-session").value = state.session_id;
    byId("system-prompt").value = state.system_prompt ?? "";
    byId("reasoning").value = state.reasoning_effort ?? "";
    byId("configuration-overrides").value = state.configuration;
    options(byId("model"), state.models, "Select a model", state.model);
    byId("model-status").textContent = state.modelMessage;
    for (const id of ["new-session", "system-prompt", "reasoning", "configuration-overrides"]) byId(id).disabled = Boolean(locked);
    byId("model").disabled = Boolean(locked) || state.models.length === 0;
    byId("create").disabled = Boolean(locked) || !state.models.includes(state.model);
    renderAttempt("create", state.attempt);
  } else {
    for (const id of ["new-session", "system-prompt", "reasoning", "configuration-overrides"]) byId(id).value = "";
    options(byId("model"), [], "Select a model", null);
    renderAttempt("create", null);
  }
  if (connected && sessionId !== null) {
    const state = inputState();
    const locked = state.attempt && state.attempt.state !== "accepted";
    byId("input-target").textContent = `Input target: ${runtimeId} / ${sessionId}`;
    byId("message").value = state.draft;
    for (const id of ["message", "send", "resume"]) byId(id).disabled = Boolean(locked);
    byId("new-input-warning").hidden = !state.warning;
    renderAttempt("input", state.attempt);
  } else {
    byId("input-target").textContent = "";
    byId("message").value = "";
    renderAttempt("input", null);
  }
  renderInquiries();
}

class ReadError extends Error {
  constructor(state, message) { super(message); this.state = state; }
}

function status(state, message) {
  byId("status").dataset.state = state;
  byId("status").textContent = message;
  byId("content").setAttribute("aria-busy", String(state === "loading"));
}

function clearContent(message = "Select a Session to inspect its resource and history.", preserveInquiryDrafts = false) {
  const group = inquiryGroup();
  refreshingInquiryGroup = preserveInquiryDrafts && group
    && (activeInquiryGroup === group || refreshingInquiryGroup === group) ? group : null;
  activeInquiryGroup = null;
  renderInquiries();
  byId("selected").textContent = "No Session selected";
  byId("empty").textContent = message;
  byId("resource").hidden = true;
  byId("snapshot").textContent = "";
  byId("history").replaceChildren();
  byId("count").textContent = "";
}

function options(element, values, placeholder, selected) {
  const prompt = new Option(placeholder, "");
  prompt.disabled = true;
  const entries = values.map((value, index) => new Option(value, String(index)));
  element.replaceChildren(prompt, ...entries);
  // Select values are local indices: even "" and ".." remain unambiguous resource identities.
  const index = selected === null ? -1 : values.indexOf(selected);
  element.selectedIndex = index + 1;
  element.disabled = values.length === 0;
}

function invalidate() {
  stopStream();
  generation += 1;
  controller?.abort();
  controller = new AbortController();
  return { generation, signal: controller.signal };
}

function invalidateModels() {
  modelGeneration += 1;
  modelController?.abort();
  modelController = new AbortController();
  return { generation: modelGeneration, signal: modelController.signal };
}

function disconnect(message = "Disconnected. Token and displayed data cleared.", state = "disconnected") {
  invalidate();
  invalidateModels();
  selectionVersion += 1;
  for (const entry of [...creations.values(), ...inputs.values(),
    ...Array.from(inquiries.values()).flatMap((group) => [...group.entries.values()])]) {
    const attempt = entry.attempt;
    if (attempt?.state === "pending") {
      attempt.serial += 1;
      attempt.controller.abort();
      attempt.state = "unknown";
      attempt.uncertain = true;
      attempt.message = "Result unknown after disconnect; the Service may have accepted it. Reconnect to the original target and retry the original request.";
    }
  }
  token = "";
  byId("token").value = "";
  byId("token").disabled = false;
  byId("connect").disabled = false;
  byId("disconnect").disabled = true;
  byId("refresh").disabled = true;
  runtimeId = sessionId = null;
  observation = null;
  options(runtime, [], "Select a Runtime", null);
  options(session, [], "Select a Session", null);
  clearContent("Connect to browse saved work.");
  renderWrites();
  status(state, message);
}

async function read(operation, parameters, validate, request) {
  const query = new URLSearchParams(parameters).toString();
  let response;
  try {
    response = await fetch(`/api/${operation}${query ? `?${query}` : ""}`, {
      headers: { Authorization: `Bearer ${token}` },
      signal: request.signal, cache: "no-store", credentials: "omit", redirect: "error",
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ReadError("unavailable", "Web host unavailable. Check the local process and refresh.");
  }
  let value;
  try { value = await response.json(); }
  catch { throw new ReadError("invalid-response", "Invalid response: expected JSON."); }
  if (!response.ok) {
    const code = object(value) && object(value.error) ? value.error.code : null;
    const message = object(value) && object(value.error) && text(value.error.message)
      ? value.error.message : `HTTP ${response.status}`;
    const state = response.status === 401 ? "unauthorized"
      : code === "invalid_response" ? "invalid-response"
      : response.status >= 500 ? "unavailable" : "error";
    throw new ReadError(state, `${state === "unauthorized" ? "Unauthorized" : "Request failed"}: ${message}`);
  }
  if (!validate(value)) throw new ReadError("invalid-response", "Invalid response: resource shape or history order does not match the Service contract.");
  return value;
}

function renderEphemeral() {
  const panel = byId("ephemeral-panel");
  const list = byId("ephemeral");
  if (!panel || !list) return;
  if (!ephemeral.size) {
    list.replaceChildren();
    panel.hidden = true;
    return;
  }
  const rows = Array.from(ephemeral.values()).map((entry) => {
    const row = node("li");
    row.dataset.callId = entry.call_id;
    row.dataset.kind = entry.kind;
    const meta = node("span", `${entry.kind} · ${entry.call_id} · ${entry.timestamp}`);
    meta.className = "ephemeral-meta";
    row.append(meta);
    const parts = [];
    if (entry.text) parts.push(entry.text);
    if (entry.data !== null && entry.data !== undefined) {
      parts.push(JSON.stringify(entry.data, null, 2));
    }
    const body = node("pre", parts.join("\n"));
    body.className = "ephemeral-text";
    row.append(body);
    return row;
  });
  list.replaceChildren(...rows);
  panel.hidden = false;
}

function clearEphemeral() {
  ephemeral.clear();
  renderEphemeral();
}

function renderHistory(events) {
  const group = inquiryGroup();
  let ephemeralChanged = false;
  for (const item of events) {
    const toolFields = eventFields(item.event, "ToolResultEvent");
    if (toolFields?.session_id === sessionId && nonblank(toolFields.call_id)) {
      if (group && ["succeeded", "failed"].includes(toolFields.outcome)) {
        group.closed.add(toolFields.call_id);
      }
      if (ephemeral.delete(toolFields.call_id)) ephemeralChanged = true;
    }
    const modelFields = eventFields(item.event, "ModelResultEvent");
    if (modelFields?.session_id === sessionId && nonblank(modelFields.call_id)) {
      if (ephemeral.delete(modelFields.call_id)) ephemeralChanged = true;
    }
  }
  if (group) renderInquiries();
  if (ephemeralChanged) renderEphemeral();
  const expanded = new Set(Array.from(byId("history").children)
    .filter((row) => row.querySelector("details").open).map((row) => Number(row.dataset.index)));
  const rows = events.map((item) => {
    const record = item.event.version === 1 && object(item.event.record) ? item.event.record : {};
    const fields = object(record.fields) ? record.fields : {};
    const row = node("li");
    row.dataset.index = item.index;
    const details = node("details");
    details.open = expanded.has(item.index);
    const summary = node("summary", `#${item.index} · ${text(record.type) ? record.type : "Unrecognized event"}`);
    const meta = node("span", `${item.recorded_at} · ${text(fields.event_id) ? fields.event_id : "No event identity"}`);
    meta.className = "event-meta";
    summary.append(meta);
    details.append(summary, node("pre", JSON.stringify(item, null, 2)));
    row.append(details);
    return row;
  });
  byId("history").replaceChildren(...rows);
  byId("count").textContent = `(${events.length})`;
}

function renderDetails(snapshot, events, identity) {
  byId("selected").textContent = identity;
  byId("empty").textContent = "";
  byId("snapshot").textContent = JSON.stringify(snapshot, null, 2);
  updateInquiries(snapshot);
  renderHistory(events);
  byId("resource").hidden = false;
}

function streamStatus(state, message) {
  byId("stream-status").dataset.state = state;
  byId("stream-status").textContent = `${state}: ${message}`;
  byId("reconnect").disabled = !token || sessionId === null;
  byId("stop-stream").disabled = !subscription && !reconnectTimer;
}

function stopStream() {
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
  const old = subscription;
  subscription = null;
  if (old) {
    old.controller.abort();
    clearTimeout(old.deadline);
    clearTimeout(old.resourceTimer);
    old.socket.onopen = old.socket.onmessage = old.socket.onerror = old.socket.onclose = null;
    old.socket.close();
  }
  clearEphemeral();
  streamStatus("stopped", "Observation stopped. This does not stop Service execution.");
}

const sameJSON = (left, right) => {
  if (left === right) return true;
  if (Array.isArray(left)) return Array.isArray(right) && left.length === right.length
    && left.every((value, index) => sameJSON(value, right[index]));
  return object(left) && object(right) && Object.keys(left).length === Object.keys(right).length
    && Object.keys(left).every((key) => Object.hasOwn(right, key) && sameJSON(left[key], right[key]));
};

const nonblank = (value) => text(value) && value.trim().length > 0;
const exactKeys = (value, keys) => object(value)
  && Object.keys(value).sort().join(",") === keys.slice().sort().join(",");
function recordFields(value, type) {
  return exactKeys(value, ["type", "fields"]) && value.type === type && object(value.fields)
    ? value.fields : null;
}
function eventFields(value, type) {
  if (!exactKeys(value, ["version", "record"]) || value.version !== 1) return null;
  const fields = recordFields(value.record, type);
  return fields && nonblank(fields.event_id) && nonblank(fields.session_id) ? fields : null;
}

function decodedJSON(value) {
  if (value === null || text(value) || typeof value === "boolean"
      || (typeof value === "number" && Number.isFinite(value))) return value;
  if (Array.isArray(value)) return value.map(decodedJSON);
  if (exactKeys(value, ["object"]) && object(value.object)) {
    return Object.fromEntries(Object.entries(value.object).map(([key, item]) => [key, decodedJSON(item)]));
  }
  throw new Error("Unsupported JSON fact encoding");
}

function inquiryGroup() {
  if (!token || runtimeId === null || sessionId === null) return null;
  const key = JSON.stringify([runtimeId, sessionId]);
  if (!inquiries.has(key)) inquiries.set(key, {
    entries: new Map(), closed: new Set(), version: -1, notice: "",
  });
  return inquiries.get(key);
}

function inquiryFact(value, identity) {
  const request = eventFields(value.request, "ToolCallRequestEvent");
  const start = eventFields(value.start, "CallStartedEvent");
  if (value.kind !== "tool" || value.status !== "executing" || value.result !== null
      || !nonblank(value.call_id) || request?.name !== "inquire"
      || request.session_id !== identity || start?.session_id !== identity
      || request.call_id !== value.call_id || start.call_id !== value.call_id
      || request.event_id === start.event_id) return null;
  const args = decodedJSON(request.arguments);
  const spec = recordFields(start.result_spec, "ToolResultSpec");
  if (!exactKeys(args, ["prompt"]) || !text(args.prompt) || !spec || spec.expires_at !== null
      || !sameJSON(decodedJSON(spec.result_schema), {
        type: "object", properties: { answer: {} }, required: ["answer"], additionalProperties: false,
      })) return null;
  const origin = request.origin === null ? null : recordFields(request.origin, "CallOrigin");
  if (request.origin !== null && (!origin
      || !["call_id", "point", "key"].every((key) => nonblank(origin[key]))
      || !["before", "executing", "completed"].includes(origin.status)
      || origin.call_id === value.call_id)) return null;
  return { prompt: args.prompt, origin };
}

function updateInquiries(snapshot) {
  const group = inquiryGroup();
  if (!group || snapshot.session_id !== sessionId) return;
  activeInquiryGroup = group;
  refreshingInquiryGroup = null;
  if (snapshot.version < group.version) {
    renderInquiries();
    return;
  }
  group.version = snapshot.version;
  for (const entry of group.entries.values()) entry.available = false;
  let unsupported = 0;
  const callsById = new Map();
  const duplicates = new Set();
  for (const value of snapshot.calls) {
    if (callsById.has(value.call_id)) duplicates.add(value.call_id);
    callsById.set(value.call_id, value);
  }
  for (const value of snapshot.calls) {
    let fact;
    try {
      fact = duplicates.has(value.call_id) ? null : inquiryFact(value, sessionId);
      if (fact?.origin) {
        const parent = callsById.get(fact.origin.call_id);
        const source = eventFields(parent?.request,
          parent?.kind === "model" ? "ModelCallRequestEvent" : "ToolCallRequestEvent");
        if (!parent || duplicates.has(parent.call_id) || !["model", "tool"].includes(parent.kind)
            || source?.session_id !== sessionId || source.call_id !== parent.call_id) fact = null;
      }
    }
    catch { fact = null; } // Unsupported facts remain in the original resource viewer.
    if (!fact) {
      if (value.request?.record?.fields?.name === "inquire") unsupported += 1;
      continue;
    }
    let entry = group.entries.get(value.call_id);
    if (!entry) {
      entry = {
        parameters: Object.freeze({ runtime: runtimeId, session: sessionId, call: value.call_id }),
        fact, request: value.request, start: value.start, available: true,
        draft: "", mode: "text", attempt: null, error: "", ui: null,
      };
      group.entries.set(value.call_id, entry);
    }
    if (!sameJSON(entry.request, value.request) || !sameJSON(entry.start, value.start)) {
      unsupported += 1;
      continue;
    }
    entry.available = true;
  }
  group.notice = unsupported
    ? `${unsupported} inquiry fact(s) are completed, unsupported or inconsistent; no new answer form is inferred. Inspect the original Session resource and history.`
    : "Only recognized, started inquiry Calls can receive a new answer.";
  renderInquiries();
}

function node(tag, content = "") {
  const element = document.createElement(tag);
  element.textContent = content;
  return element;
}

function inquiryUI(entry) {
  const row = node("article");
  row.className = "inquiry";
  row.dataset.callId = entry.parameters.call;
  row.append(node("h4", `Inquiry Call: ${entry.parameters.call}`), node("p", entry.fact.prompt));
  row.append(node("pre", JSON.stringify({
    ...entry.parameters, origin: entry.fact.origin,
  }, null, 2)));
  const form = node("form");
  const modeLabel = node("label", "Answer mode");
  const mode = node("select");
  mode.setAttribute("aria-label", "Answer mode");
  mode.append(new Option("Text (string)", "text"), new Option("JSON value", "json"));
  mode.value = entry.mode;
  modeLabel.append(mode);
  const answerLabel = node("label", "Answer");
  const answer = node("textarea");
  answer.setAttribute("aria-label", "Answer");
  answer.rows = 3;
  answer.value = entry.draft;
  answerLabel.append(answer);
  const buttons = node("div");
  buttons.className = "row";
  for (const value of [true, false]) {
    const button = node("button", `Use boolean ${value}`);
    button.type = "button";
    button.addEventListener("click", () => {
      entry.mode = mode.value = "json";
      entry.draft = answer.value = String(value);
    });
    buttons.append(button);
  }
  const send = node("button", "Submit answer");
  send.type = "submit";
  buttons.append(send);
  form.append(modeLabel, answerLabel,
    node("p", 'JSON true / false are booleans; "true" / "false" are strings. Text mode always sends a string.'),
    buttons);
  answer.addEventListener("input", () => { entry.draft = answer.value; entry.error = ""; });
  mode.addEventListener("change", () => { entry.mode = mode.value; entry.error = ""; });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const group = inquiryGroup();
    if (!group || activeInquiryGroup !== group || !entry.available
        || group.entries.get(entry.parameters.call) !== entry
        || group.closed.has(entry.parameters.call) || entry.attempt) return;
    try {
      const value = entry.mode === "text" ? entry.draft : JSON.parse(entry.draft);
      // JSON.parse accepts overflowing exponents; never silently serialize them to null.
      JSON.stringify(value, (key, item) => {
        if (typeof item === "number" && !Number.isFinite(item)) throw new Error("Use finite JSON numbers");
        if (typeof item === "number" && Number.isInteger(item) && !Number.isSafeInteger(item)) {
          throw new Error("Integer exceeds the browser's exact range; use a string if appropriate");
        }
        return item;
      });
      entry.attempt = attempt("answer", { ...entry.parameters }, JSON.stringify({
        outcome: "succeeded", result: { answer: value },
      }));
      entry.error = "";
      submit(entry, entry.attempt);
    } catch (error) {
      entry.error = `Invalid JSON answer: ${error.message}`;
      renderInquiries();
    }
  });
  const state = node("p");
  state.className = "answer-status";
  state.setAttribute("aria-live", "polite");
  const availability = node("p");
  const payload = node("pre");
  payload.className = "answer-payload";
  const retry = node("button", "Retry original answer");
  retry.type = "button";
  retry.addEventListener("click", () => {
    if (token && inquiryGroup()?.entries.get(entry.parameters.call) === entry
        && ["unknown", "rejected"].includes(entry.attempt?.state)) submit(entry, entry.attempt);
  });
  const edit = node("button", "Edit rejected answer");
  edit.type = "button";
  edit.addEventListener("click", () => {
    if (entry.attempt?.state !== "rejected" || entry.attempt.uncertain || !entry.available
        || inquiryGroup()?.closed.has(entry.parameters.call)) return;
    entry.attempt = null;
    renderInquiries();
  });
  row.append(availability, form, state, payload, retry, edit);
  return { row, form, send, state, payload, retry, edit, availability };
}

function renderInquiries() {
  const group = inquiryGroup();
  byId("inquiry-panel").hidden = !group;
  const container = byId("inquiries");
  const rows = new Set();
  if (group) {
    byId("inquiry-notice").textContent = group.notice;
    for (const entry of group.entries.values()) {
      const ui = entry.ui ||= inquiryUI(entry);
      rows.add(ui.row);
      const available = (activeInquiryGroup === group || refreshingInquiryGroup === group)
        && entry.available && !group.closed.has(entry.parameters.call);
      ui.form.hidden = !available || Boolean(entry.attempt);
      ui.send.disabled = activeInquiryGroup !== group;
      ui.availability.textContent = available
        ? activeInquiryGroup === group ? "" : "Refreshing this Session. You can keep editing; new answer submission waits for the resource."
        : entry.attempt
        ? "Call is not currently answerable. Original submission status is retained below; inspect the resource and history."
        : "Call is not currently answerable. An unsent draft is not an admitted answer; inspect the resource and history.";
      ui.state.textContent = entry.error || entry.attempt?.message || "";
      ui.state.dataset.state = entry.attempt?.uncertain ? "unknown" : entry.attempt?.state || "";
      ui.payload.hidden = !entry.attempt;
      ui.payload.textContent = entry.attempt ? requestJSON(entry.attempt.request) : "";
      ui.retry.hidden = !["unknown", "rejected"].includes(entry.attempt?.state);
      ui.edit.hidden = !available || entry.attempt?.state !== "rejected" || entry.attempt.uncertain;
      if (ui.row.parentNode !== container) container.append(ui.row);
    }
  }
  for (const row of Array.from(container.children)) if (!rows.has(row)) row.remove();
  if (!group) byId("inquiry-notice").textContent = "";
}

function retainHistory(state, events) {
  if (events.length < state.events.length
      || state.events.some((item, index) => !sameJSON(item, events[index]))) {
    throw new ReadError("invalid-response", "History conflicts with previously observed facts.");
  }
  state.events = events;
}

async function loadSnapshot(request, state, streamError = null) {
  const parameters = { runtime: state.runtime, session: state.session };
  try {
    const [snapshot, events] = await Promise.all([
      read("session", parameters, resource, request),
      read("history", parameters, history, request),
    ]);
    if (request.generation !== generation || observation !== state) return;
    if (snapshot.session_id !== state.session) {
      throw new ReadError("invalid-response", "Invalid response: Session identity mismatch.");
    }
    retainHistory(state, events);
    renderDetails(snapshot, events, state.session);
    if (streamError) {
      status(streamError.state || "unavailable", `${streamError.message} Manual snapshot loaded without live coverage; displayed facts may be stale.`);
    } else {
      streamStatus("stopped", "Observation remains stopped. This is a one-shot snapshot, not live coverage.");
      status("ready", "Session snapshot loaded. Observation remains stopped.");
    }
  } catch (error) {
    if (request.generation !== generation || observation !== state || error.name === "AbortError") return;
    if (error.state === "unauthorized") disconnect(error.message, "unauthorized");
    else {
      status(error.state || "error", `Snapshot failed: ${error.message}`);
      streamStatus("error", `Snapshot failed: ${error.message}`);
    }
  }
}

function loadDetails(request, retries = 0) {
  if (sessionId === null || request.generation !== generation) return;
  stopStream();
  const state = observationState();
  if (state.stopped) return loadSnapshot(request, state);
  const parameters = { runtime: runtimeId, session: sessionId };
  const url = new URL("/api/events", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  url.search = new URLSearchParams(parameters);
  const current = {
    socket: new WebSocket(url), controller: new AbortController(), deadline: null,
    resourceTimer: null, resourceBusy: false, resourceDirty: false,
    initial: null, cursor: null, checkpoint: null, events: null, buffer: [], bufferBytes: 0,
    batchCount: 0, batchBytes: 0,
  };
  subscription = current;
  const active = () => subscription === current && request.generation === generation;
  const readRequest = { generation: request.generation, signal: current.controller.signal };
  streamStatus(retries ? "reconnecting" : "connecting", "Waiting for subscription checkpoint and history catch-up.");

  function failure(error, retryable = false) {
    if (!active()) return;
    stopStream();
    if (error.state === "unauthorized") {
      disconnect(error.message, "unauthorized");
      streamStatus("error", error.message);
      return;
    }
    status(error.state || "unavailable", `${error.message} Displayed facts may be stale.`);
    if (retryable && request.manualSnapshot && current.events === null) {
      request.manualSnapshot = false;
      streamStatus("error", `${error.message} Reading a manual snapshot only; observation is stopped.`);
      loadSnapshot(request, state, error);
      return;
    }
    if (retryable && retries < 5) {
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        if (request.generation === generation && token) loadDetails(request, retries + 1);
      }, 500 * 2 ** retries);
      streamStatus("reconnecting", `${error.message} Read-only retry ${retries + 1}/5 scheduled.`);
    } else {
      streamStatus("error", `${error.message} Use Reconnect observation or Refresh to retry.`);
    }
  }

  const invalid = (message) => new ReadError("invalid-response", `Invalid stream: ${message}`);
  function merge(events, item) {
    if (item.index < events.length) {
      if (!sameJSON(events[item.index], item)) throw invalid("conflicting history overlap");
    } else if (item.index === events.length) events.push(item);
    else throw invalid("history gap");
  }

  async function refreshResource() {
    current.resourceTimer = null;
    if (!active() || current.resourceBusy || !current.events) return;
    current.resourceBusy = true;
    current.resourceDirty = false;
    try {
      const snapshot = await read("session", parameters, resource, readRequest);
      if (!active()) return;
      if (snapshot.session_id !== parameters.session) throw invalid("Session identity mismatch");
      byId("snapshot").textContent = JSON.stringify(snapshot, null, 2);
      updateInquiries(snapshot);
    } catch (error) {
      if (active()) failure(error, error.state === "unavailable");
    } finally {
      current.resourceBusy = false;
      if (active() && current.resourceDirty) scheduleResource();
    }
  }

  function scheduleResource() {
    current.resourceDirty = true;
    if (!current.resourceBusy && !current.resourceTimer) {
      current.resourceTimer = setTimeout(refreshResource, 100);
    }
  }

  async function catchUp() {
    try {
      const [snapshot, events] = await Promise.all([
        read("session", parameters, resource, readRequest),
        read("history", parameters, history, readRequest),
      ]);
      if (!active()) return;
      if (snapshot.session_id !== parameters.session) throw invalid("Session identity mismatch");
      if (events.length <= current.initial) throw invalid("history is behind the initial checkpoint");
      for (const item of current.buffer) merge(events, item);
      retainHistory(state, events);
      current.buffer = [];
      current.events = events;
      clearEphemeral();
      renderDetails(snapshot, events, parameters.session);
      status(events.length ? "ready" : "empty", "Loaded Session resource and history.");
      streamStatus("live", "History caught up; receiving updates.");
      if (current.resourceDirty) scheduleResource();
    } catch (error) {
      if (active()) failure(error, error.state === "unavailable");
    }
  }

  current.deadline = setTimeout(() => failure(
    new ReadError("unavailable", "Subscription checkpoint timed out."), true
  ), 10000);
  current.socket.onopen = () => {
    if (active()) current.socket.send(JSON.stringify({ type: "authenticate", token }));
  };
  current.socket.onmessage = (message) => {
    if (!active()) return;
    try {
      const bytes = text(message.data) ? new Blob([message.data]).size : null;
      if (bytes === null || bytes > 1024 * 1024) throw invalid("frame exceeds 1 MiB or is not text");
      const frame = JSON.parse(message.data);
      if (!object(frame)) throw invalid("expected envelope");
      const keys = Object.keys(frame).sort().join(",");
      if (frame.type === "error" && keys === "error,type" && object(frame.error)
          && Object.keys(frame.error).sort().join(",") === "code,message"
          && text(frame.error.code) && text(frame.error.message)) {
        const state = frame.error.code === "unauthorized" ? "unauthorized"
          : frame.error.code === "invalid_response" ? "invalid-response" : "error";
        failure(new ReadError(state, `${frame.error.code}: ${frame.error.message}`),
          ["unavailable", "internal_error"].includes(frame.error.code));
      } else if (frame.type === "checkpoint" && keys === "cursor,type"
          && Number.isSafeInteger(frame.cursor) && frame.cursor >= -1) {
        if (current.initial === null) {
          if (frame.cursor < state.events.length - 1) throw invalid("initial checkpoint regressed after reconnect");
          current.initial = current.cursor = current.checkpoint = frame.cursor;
          clearTimeout(current.deadline);
          current.deadline = null;
          catchUp();
        } else {
          if (frame.cursor !== current.cursor || frame.cursor <= current.checkpoint) throw invalid("checkpoint does not match a new contiguous batch");
          current.checkpoint = frame.cursor;
          current.batchCount = current.batchBytes = 0;
          clearTimeout(current.deadline);
          current.deadline = null;
          if (current.events) renderHistory(current.events);
          scheduleResource();
        }
      } else if (frame.type === "event" && keys === "item,type" && historyItem(frame.item)) {
        if (current.initial === null || frame.item.index !== current.cursor + 1) throw invalid("event is not contiguous after checkpoint");
        current.cursor = frame.item.index;
        current.batchCount += 1;
        current.batchBytes += bytes;
        if (current.batchCount > 4096 || current.batchBytes > 8 * 1024 * 1024) throw invalid("batch buffer limit exceeded");
        if (current.events) merge(current.events, frame.item);
        else {
          current.buffer.push(frame.item);
          current.bufferBytes += bytes;
          if (current.buffer.length > 4096
              || current.bufferBytes > 8 * 1024 * 1024) throw invalid("catch-up buffer limit exceeded");
        }
        if (!current.deadline) current.deadline = setTimeout(
          () => failure(invalid("batch checkpoint timed out")), 10000
        );
      } else if (frame.type === "ephemeral" && keys === "item,type" && ephemeralItem(frame.item)) {
        if (current.initial === null || frame.item.session_id !== parameters.session) {
          throw invalid("ephemeral update before checkpoint or for another Session");
        }
        if (current.events) {
          const committed = current.events.some((ev) => {
            const fields = eventFields(ev.event, "ModelResultEvent")
              || eventFields(ev.event, "ToolResultEvent");
            return fields?.session_id === parameters.session
              && fields.call_id === frame.item.call_id;
          });
          if (!committed) {
            const existing = ephemeral.get(frame.item.call_id);
            if (frame.item.kind === "model_delta") {
              const prev = existing && existing.kind === "model_delta" ? existing.text : "";
              ephemeral.set(frame.item.call_id, {
                call_id: frame.item.call_id,
                kind: "model_delta",
                text: prev + (frame.item.text || ""),
                data: frame.item.data,
                timestamp: frame.item.timestamp,
              });
            } else {
              ephemeral.set(frame.item.call_id, {
                call_id: frame.item.call_id,
                kind: "tool_progress",
                text: frame.item.text || "",
                data: frame.item.data,
                timestamp: frame.item.timestamp,
              });
            }
            renderEphemeral();
          }
        }
      } else throw invalid("unknown envelope or invalid shape");
    } catch (error) {
      failure(error instanceof ReadError ? error : invalid("invalid JSON"));
    }
  };
  current.socket.onerror = () => failure(new ReadError("unavailable", "Subscription transport failed."), true);
  current.socket.onclose = () => failure(new ReadError("unavailable", "Subscription closed unexpectedly."), true);
}

async function loadSessions(request) {
  const values = await read("sessions", { runtime: runtimeId }, identities, request);
  if (request.generation !== generation) return;
  const ids = values.map((item) => item.session_id);
  if (!ids.includes(sessionId)) {
    sessionId = null;
    observation = null;
  }
  options(session, ids, "Select a Session", sessionId);
  renderWrites();
  if (sessionId !== null) await loadDetails(request);
  else {
    clearContent(ids.length ? "Select a Session to inspect its resource and history." : "No saved Sessions in this Runtime.");
    status(ids.length ? "ready" : "empty", ids.length ? `${ids.length} saved Sessions. Select one to inspect.` : "No saved Sessions in this Runtime.");
  }
}

async function loadModels() {
  const request = invalidateModels();
  const state = creationState();
  state.models = [];
  state.modelMessage = "Loading models…";
  renderWrites();
  try {
    const values = await read("models", { runtime: runtimeId }, models, request);
    if (request.generation !== modelGeneration) return;
    state.models = values.map((value) => value.name);
    if (!state.models.includes(state.model)) state.model = null;
    state.modelMessage = values.length ? "Select an advertised model." : "No models available. Session creation is unavailable.";
  } catch (error) {
    if (request.generation !== modelGeneration || error.name === "AbortError") return;
    state.modelMessage = `Model discovery failed: ${error.message}`;
    if (error.state === "unauthorized") {
      disconnect(error.message, "unauthorized");
      return;
    }
  }
  renderWrites();
}

async function loadRuntime(request) {
  await Promise.all([loadSessions(request), loadModels()]);
}

async function loadRuntimes(request) {
  const value = await read("runtimes", {}, runtimes, request);
  if (request.generation !== generation) return;
  if (!value.runtimes.includes(runtimeId)) {
    runtimeId = null;
    sessionId = null;
    observation = null;
  }
  options(runtime, value.runtimes, "Select a Runtime", runtimeId);
  renderWrites();
  if (runtimeId !== null) await loadRuntime(request);
  else {
    clearContent(value.runtimes.length ? "Select a Runtime, then a saved Session." : "No Runtimes available.");
    status(value.runtimes.length ? "ready" : "empty", value.runtimes.length ? "Connected. Select a Runtime." : "Connected. No Runtimes available.");
  }
}

async function run(load, { manualSnapshot = false, preserveInquiryDrafts = false } = {}) {
  const request = invalidate();
  request.manualSnapshot = manualSnapshot;
  clearContent("Loading…", preserveInquiryDrafts);
  status("loading", "Loading…");
  try { await load(request); }
  catch (error) {
    if (request.generation !== generation || error.name === "AbortError") return;
    controller.abort();
    if (error.state === "unauthorized") disconnect(error.message, "unauthorized");
    else {
      clearContent("No data displayed. Refresh to retry.");
      status(error.state || "error", error.message);
    }
  }
}

function requestJSON({ operation, parameters, body }) {
  return `{\n  "operation": ${JSON.stringify(operation)},\n  "parameters": ${JSON.stringify(parameters)},\n  "payload": ${body}\n}`;
}

function attempt(operation, parameters, body) {
  return {
    request: Object.freeze({
      operation, parameters: Object.freeze(parameters), body,
    }),
    state: "pending", uncertain: false, message: "", serial: 0, controller: null,
  };
}

async function submit(entry, pending) {
  const serial = ++pending.serial;
  const selectedAtStart = selectionVersion;
  const { operation, parameters, body } = pending.request;
  const payload = JSON.parse(body);
  pending.state = "pending";
  pending.message = (pending.uncertain ? "Result unknown from an earlier attempt. Retrying…" : "Submitting…")
    + " Switching or disconnecting does not cancel Service admission.";
  pending.controller = new AbortController();
  const deadline = setTimeout(() => pending.controller.abort(), 20000);
  renderWrites();
  let value;
  try {
    const response = await fetch(`/api/${operation}?${new URLSearchParams(parameters)}`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
      body, signal: pending.controller.signal,
      cache: "no-store", credentials: "omit", redirect: "error",
    });
    value = await response.json();
    if (serial !== pending.serial) return;
    if (!response.ok) {
      const structured = object(value) && object(value.error)
        && text(value.error.code) && text(value.error.message);
      if (response.status >= 400 && response.status < 500 && structured) {
        pending.state = "rejected";
        pending.message = pending.uncertain
          ? `Result unknown from an earlier attempt. Latest attempt rejected (${value.error.code}): ${value.error.message}. Original admission remains uncertain; retry the original request or confirm duplication risk before editing.`
          : `Rejected (${value.error.code}): ${value.error.message}. Original request retained; no success assumed.`;
      } else {
        throw new Error(structured ? `${value.error.code}: ${value.error.message}` : `HTTP ${response.status}`);
      }
    } else {
      const valid = operation === "create"
        ? resource(value) && value.session_id === payload.session_id
        : object(value) && value.session_id === parameters.session
          && (operation === "answer" ? nonblank(value.event_id) : value.event_id === payload.input_id)
          && typeof value.created === "boolean";
      if (!valid) throw new Error("Invalid response: receipt or Session identity does not match the request");
      pending.state = "accepted";
      pending.uncertain = false;
      pending.message = operation === "create" ? "Session created."
        : `${operation === "answer" ? "Answer" : "Input"} accepted (${value.created ? "new admission" : "already admitted"}). This is not ${operation === "answer" ? "approval permission or " : ""}execution completion. Event ID: ${value.event_id}`;
      if (operation === "send") entry.draft = "";
    }
  } catch (error) {
    if (serial !== pending.serial) return;
    pending.state = "unknown";
    pending.uncertain = true;
    pending.message = `Result unknown; the Service may have accepted this request. ${error.name === "AbortError" ? "Request timed out." : error.message} Retry the original request, not a new identity.`;
  } finally {
    clearTimeout(deadline);
    renderWrites();
  }
  // Reads and writes have separate lifetimes. Never select or refresh a newer target.
  if (pending.state !== "accepted" || selectedAtStart !== selectionVersion
      || !token || runtimeId !== parameters.runtime
      || (operation !== "create" && sessionId !== parameters.session)) return;
  if (operation === "create") {
    sessionId = payload.session_id;
    selectionVersion += 1;
    const known = Array.from(session.options).slice(1).map((option) => option.textContent);
    options(session, [...new Set([...known, sessionId])], "Select a Session", sessionId);
    renderWrites();
  }
  await run(loadRuntimes, { preserveInquiryDrafts: operation !== "create" });
}

function newInput(operation) {
  if (!token || sessionId === null) return;
  const state = inputState();
  if (state.attempt && state.attempt.state !== "accepted") return;
  const payload = { input_id: crypto.randomUUID() };
  if (operation === "send") payload.content = state.draft;
  state.attempt = attempt(operation, { runtime: runtimeId, session: sessionId }, JSON.stringify(payload));
  state.warning = false;
  submit(state, state.attempt);
}

function creationOverrides(draft) {
  if (!draft.trim()) return { value: {}, source: "{}" };
  const value = JSON.parse(draft);
  if (!object(value)) throw new Error("Configuration overrides must be a JSON object");
  const tokens = draft.match(/"(?:\\[\s\S]|[^"\\])*"|[{}[\]:]|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g) || [];
  const keys = [];
  for (let index = 0; index < tokens.length; index += 1) {
    const item = tokens[index];
    if (item === "{") keys.push(new Set());
    else if (item === "[") keys.push(null);
    else if (item === "}" || item === "]") keys.pop();
    else if (item.startsWith('"') && tokens[index + 1] === ":") {
      const name = JSON.parse(item);
      if (keys.at(-1).has(name)) throw new Error(`Duplicate configuration field: ${name}`);
      keys.at(-1).add(name);
    } else if (/^-?\d/.test(item)) {
      if (!Number.isFinite(Number(item))) throw new Error("Use finite JSON numbers");
      if (!/[.eE]/.test(item) && !Number.isSafeInteger(Number(item))) {
        throw new Error("Use integers within the browser's exact range");
      }
    }
  }
  const allowed = ["extension_config", "tools", "max_operations_per_run",
    "context_window_tokens", "system_prompt", "reasoning_effort"];
  if (Object.keys(value).some((key) => !allowed.includes(key))) {
    throw new Error("Unknown configuration override field");
  }
  return { value, source: draft.trim() };
}

byId("create-form").addEventListener("input", (event) => {
  const field = {
    "new-session": "session_id", "system-prompt": "system_prompt",
    "reasoning": "reasoning_effort", "configuration-overrides": "configuration",
  }[event.target.id];
  if (field) creationState()[field] = event.target.value;
});
byId("model").addEventListener("change", () => {
  creationState().model = byId("model").selectedOptions[0].textContent;
  renderWrites();
});
byId("create-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!token || runtimeId === null) return;
  const state = creationState();
  if ((state.attempt && state.attempt.state !== "accepted") || !state.models.includes(state.model)) return;
  if (!state.session_id.trim()) {
    byId("create-status").textContent = "Session ID must be nonblank.";
    return;
  }
  let body;
  try {
    const overrides = creationOverrides(state.configuration);
    const payload = { session_id: state.session_id, model: state.model };
    for (const field of ["system_prompt", "reasoning_effort"]) {
      if (state[field] === null) continue;
      if (Object.hasOwn(overrides.value, field)) throw new Error(`Set ${field} in only one input`);
      payload[field] = field === "reasoning_effort" && state[field] === "null" ? null : state[field];
    }
    const fields = JSON.stringify(payload);
    // Preserve validated numeric tokens such as 1.0 instead of serializing JS numbers.
    body = Object.keys(overrides.value).length
      ? `${fields.slice(0, -1)},${overrides.source.slice(1)}` : fields;
  } catch (error) {
    byId("create-status").textContent = error.message;
    return;
  }
  state.attempt = attempt("create", { runtime: runtimeId }, body);
  submit(state, state.attempt);
});
byId("message").addEventListener("input", () => { inputState().draft = byId("message").value; });
byId("message-form").addEventListener("submit", (event) => { event.preventDefault(); newInput("send"); });
byId("resume").addEventListener("click", () => newInput("resume"));
for (const prefix of ["create", "input"]) {
  const stateFor = () => prefix === "create" ? creationState() : inputState();
  byId(`retry-${prefix}`).addEventListener("click", () => {
    const state = stateFor();
    if (token && ["unknown", "rejected"].includes(state.attempt?.state)) submit(state, state.attempt);
  });
  byId(`edit-${prefix}`).addEventListener("click", () => {
    const state = stateFor();
    if (!["unknown", "rejected"].includes(state.attempt?.state)) return;
    if (state.attempt.uncertain
        && !window.confirm("The original request may already be accepted. Editing discards its retry identity; a new request can duplicate work. Continue?")) return;
    state.warning = state.attempt.uncertain;
    state.attempt = null;
    renderWrites();
  });
}

byId("connect-form").addEventListener("submit", (event) => {
  event.preventDefault();
  token = byId("token").value;
  byId("token").value = "";
  byId("token").disabled = true;
  byId("connect").disabled = true;
  byId("disconnect").disabled = false;
  byId("refresh").disabled = false;
  run(loadRuntimes);
});
runtime.addEventListener("change", () => {
  selectionVersion += 1;
  invalidateModels();
  runtimeId = runtime.selectedOptions[0].textContent;
  sessionId = null;
  observation = null;
  options(session, [], "Select a Session", null);
  renderWrites();
  run(loadRuntime);
});
session.addEventListener("change", () => {
  selectionVersion += 1;
  if (sessionId !== session.selectedOptions[0].textContent) observation = null;
  sessionId = session.selectedOptions[0].textContent;
  renderWrites();
  run(loadDetails);
});
byId("refresh").addEventListener("click", () => {
  if (observation) observation.stopped = false;
  invalidateModels();
  options(runtime, [], "Refreshing Runtimes", null);
  options(session, [], "Refreshing Sessions", null);
  run(loadRuntimes, { manualSnapshot: true });
});
byId("disconnect").addEventListener("click", () => disconnect());
byId("stop-stream").addEventListener("click", () => {
  observationState().stopped = true;
  stopStream();
  if (byId("resource").hidden) clearContent("Observation stopped before a snapshot loaded. Reconnect or Refresh to read.");
  status("ready", "Observation stopped. Displayed facts are not being updated; reconnect or Refresh to catch up.");
});
byId("reconnect").addEventListener("click", () => {
  if (observation) observation.stopped = false;
  run(loadRuntimes);
});
window.addEventListener("pagehide", () => disconnect());
