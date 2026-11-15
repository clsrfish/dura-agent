# DuraAgent Web client

`duraagent-clients-web` is an independently installable local browser client.
Its Python import path is `duraagent.clients.web`; its wheel includes all HTML,
CSS and JavaScript. No Node build, CDN or external assets are needed.

```bash
dura-agent-web --service-url http://127.0.0.1:8765 --port 8766
# Equivalent: python -m duraagent.clients.web
```

Open **http://127.0.0.1:8766**, enter the running Service's token, connect, select a
Runtime, then a saved Session. Inspect the complete public Session resource and
ordered history; expand an event to see its original JSON.
Select an advertised model to create a Session using a nonblank ID, then use
**Send message** or **Resume**. Untouched system-prompt and reasoning inputs inherit
global defaults; clearing an edited prompt selects `""`, and reasoning text `null`
clears that value. **Configuration overrides (JSON)** accepts the Service's
optional creation settings, including
`{"extension_config":{"builtin":{"require_approval":["delete"]}}}`.
Lists and nested configuration fields replace previous values, without implicit
deep merging. Unknown fields, malformed/duplicate/non-finite JSON and invalid
settings are rejected; do not put credentials in settings saved to Session history.
Configuration JSON keeps its numeric tokens: `1.0` and `1e0` remain floats rather
than becoming integer `1`. The captured request body is forwarded unchanged and
reused for explicit retries.
Started builtin `inquire` Calls
show answer forms, including inquiries derived by the builtin approval rule.
A receipt confirms admission; execution continues in the Service.

The [operations guide](../../docs/cli.md#web-browser) covers form inputs,
observation controls, uncertain writes, inquiry answers and page-memory recovery.
The [Web requirements](../../docs/specs/ubiquitous-language.md#local-web-client)
define the behavioral contracts.

The local aiohttp host owns static delivery and an explicitly mapped fixed-upstream
transport. It consumes the Service's public JSON resource contracts; its browser
validation belongs to this client. It needs no Python protocol types, Harness,
Service implementation, database, model provider or CLI. Importing it starts
neither a server nor execution.

## Trust and limits

The host binds only to `127.0.0.1`. `--service-url` is an HTTP(S) origin, configured
at startup, with no path, query, credentials or fragment. The local interface is:

| Method | Local operation | Public Service resource suffix |
| --- | --- | --- |
| GET | `/api/runtimes` | `/v1/runtimes` |
| GET | `/api/models?runtime=...` | `/v1/runtimes/{runtime}/models` |
| GET | `/api/sessions?runtime=...` | `/v1/runtimes/{runtime}/sessions` |
| GET | `/api/session?runtime=...&session=...` | `/v1/runtimes/{runtime}/sessions/{session}` |
| GET | `/api/history?runtime=...&session=...` | `/v1/runtimes/{runtime}/sessions/{session}/history` |
| GET (WebSocket) | `/api/events?runtime=...&session=...` | `/v1/runtimes/{runtime}/sessions/{session}/events` |
| POST | `/api/create?runtime=...` | `/v1/runtimes/{runtime}/sessions` |
| POST | `/api/send?runtime=...&session=...` | `/v1/runtimes/{runtime}/sessions/{session}/messages` |
| POST | `/api/resume?runtime=...&session=...` | `/v1/runtimes/{runtime}/sessions/{session}/continuations` |
| POST | `/api/answer?runtime=...&session=...&call=...` | `/v1/runtimes/{runtime}/sessions/{session}/calls/{call}/receipts` |

Identity query parameters are encoded as upstream path components, including
slash, percent, Unicode and dot-only IDs. No arbitrary URL, method, generic event
submission or arbitrary tool-result endpoint is forwarded. Writes require
uncompressed `application/json` objects within 1 MiB, matching the public
operation's fields and primitive types;
duplicate keys and extra fields fail before forwarding. Service validation remains
authoritative for input values.

Use only a Web host and upstream you trust: the local host necessarily sees the
Authorization header or first WebSocket authentication frame while forwarding.
Tokens are held only in page memory, cleared from the input after connecting and discarded on
disconnect/reload; they are not saved to browser storage, cookies, URLs, files or
access logs. A shared connection pool has no default authority or cookie jar:
each browser request supplies its own token. Redirects are rejected. Cross-origin
requests and non-loopback Host headers are rejected; the Service gains no CORS
exceptions and no dependency on this client.

This is not a remote, multi-user deployment. Do not expose or reverse-proxy the
Web listener. Use HTTPS for a non-local upstream; plain HTTP to a remote Service
does not protect the token. This token still grants the Service's full authority,
including operations this client does not expose.

HTTP requests time out after 15 seconds and responses over 16 MiB fail explicitly,
without truncation or success-shaped empty data. Authentication, unavailable
upstream and invalid response errors are shown in the page. Resource and history
are separate reads and may represent different commit points. Switching
selection, refreshing or disconnecting invalidates outstanding reads. Model
discovery has its own Runtime-scoped lifetime, independent of Session reads.
Unknown history events remain inspectable as text; no history HTML is executed.

## Live transport

Selecting a Session opens a read-only subscription. The browser sends exactly
`{"type":"authenticate","token":"..."}` as its first frame, waits for the initial
checkpoint, then reads complete history and the Session resource. Live facts
buffer during these reads and merge by index; identical overlap appears once.
A snapshot may lead or lag the live tail, but must include all history through
the initial checkpoint. Missing positions, conflicting overlap, invalid frames
and checkpoints fail explicitly.

New batches update history and trigger a coalesced public Session-resource GET
(at most one in flight with a 100 ms delay). There is no history polling while
live or idle. Unexpected transport closure retries read-only observation at
0.5, 1, 2, 4 and 8 seconds, at most five retries per selection/refresh/manual
reconnect. Each retry subscribes before catching up, including facts committed
while offline. Authentication and malformed-stream failures stop automatic retries.

The host admits at most eight subscriptions, separately from its HTTP pool.
Authentication frames are bounded to 64 KiB and must arrive within five seconds;
extra client application frames are rejected rather than forwarded.
Upstream handshakes and forwarding writes are bounded to five seconds.
Redirects stop before the second handshake, before forwarding the token.
Healthy long-lived subscriptions do not inherit the 15-second HTTP deadline;
both connections use heartbeat monitoring. Upstream frames are limited to 1 MiB.
The browser allows ten seconds for initial/batch checkpoints and limits both
uncheckpointed batches and catch-up buffering to 4,096 facts / 8 MiB.
Exceeding these bounds is an explicit error, never truncated success.
History GETs use the same 16 MiB HTTP bound; pagination is not implemented.
Last displayed facts may remain visible as stale after a stream
error, and must not be interpreted as a complete current view.

## Inquiry fact decoding

The page recognizes version-1 public `ToolCallRequestEvent` / `CallStartedEvent`
facts for executing `inquire` Calls with matching Session/Call identities, no
final result, a text `prompt` and the builtin `{answer: JSON}` result schema.
It shows the question, Call identity and structured derivation origin (parent
Call, status, point and key), without interpreting question wording as authority.
Unsupported/inconsistent facts stay inspectable in the resource/history viewer;
they do not produce speculative answer forms.

Submission uses `{"outcome":"succeeded","result":{"answer":value}}` and targets
only that inquiry Call's receipt endpoint. Service deduplication uses Session,
Call and the exact outcome/result; answers have no client `input_id`.
Only the builtin approval hook interprets the answer as permission for a guarded
tool.

## Build and install

The shared `duraagent` and `duraagent.clients` parents are PEP 420 namespaces.
This distribution owns only files inside `duraagent/clients/web`.

From the repository root, build the wheel and source distribution with:

```bash
uv build --package duraagent-clients-web
```

Install the resulting wheel independently with:

```bash
uv pip install dist/duraagent_clients_web-0.1.0-py3-none-any.whl
```

See [browser acceptance](../../docs/cli.md#local-host-and-acceptance) for commands
that exercise the host and installed assets.
