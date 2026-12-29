# DuraAgent CLI and Python client

`duraagent-clients-cli` provides `dura-agent`, a Python network client and a
reusable console. It connects to a Service rather than running the Agent locally.
Output is plain text or JSON (`--json`) without ANSI styling.

## Quick start

[Set up the workspace](../../README.md#set-up-locally) and
[start a Service](../duraagent-services/README.md#start-the-service).
Set `DURA_AGENT_TOKEN` in the client environment to the same private Service token.

```bash
dura-agent model list
# Replace the placeholder with an exact name returned above.
dura-agent session create --model '<advertised-name>' --title 'Demo'
dura-agent session send <session-id> 'Hello'
dura-agent session list --tree
dura-agent session status <session-id>
dura-agent session history <session-id>
```

Global routing options precede `<resource> <action>`:

```bash
dura-agent --url http://127.0.0.1:8765 session status <session-id>
```

## Commands

- `runtime watch [--json]` — stream live Session and sub-agent observations
- `model list [--json]` — list models from the Service Runtime's provider
- `extension <list|update|action>` — inspect, update, and run actions on Runtime extensions
- `session list [--tree] [--mode foreground|background] [--attention] [--json]` — browse Sessions, agent hierarchy, and attention state
- `session create [--session-id ID] --model MODEL [--title STR] [--metadata JSON]` — create a foreground Session (auto-generates UUID v4 if ID is omitted; background Sessions are only created as subagents by an owning Session)
- `session update <session> [--title STR] [--metadata JSON] [--event-id ID]` — durably merge Session metadata
- `session status <session>` — inspect configuration, Calls, and pending inputs
- `session history <session>` — read accepted Event history
- `session send <session> <message> [--event-id ID]` — durably admit a message
- `session external-event <session> <source> <name> <value>` — admit a named external event
- `session resume <session> [--event-id ID]` — continue existing work after a turn limit
- `session cancel <session>` — cancel an active turn
- `session watch <session> [--json]` — stream live ephemeral updates and committed Events
- `session receipt <session> <call_id> <result>` — submit an external tool or inquiry result
- `session chat <session>` — interactive chat with inline inquiry and approval prompts
- `trigger <list|create|get|pause|resume|delete>` — manage durable scheduled and webhook triggers
- `bridge <validate|serve>` — validate or run the Webhook / Telegram / Feishu channel bridge

Admission is not completion; inspect status/history before retrying uncertain
writes. Run `dura-agent --help` or `dura-agent <resource> <action> --help` for options.

## Further reading

- [Python client source](src/duraagent/clients/cli/)
- [Reusable console](src/duraagent/clients/cli/console.py)
- [Shared-process console example](../../examples/README.md#shared-process-console)
- [Service configuration](../duraagent-services/README.md#configuration)
- [Architecture & ubiquitous language](../../docs/ubiquitous-language.md#architecture-vocabulary)
