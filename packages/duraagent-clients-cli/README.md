# DuraAgent CLI and Python client

`duraagent-clients-cli` provides `dura-agent`, a Python network client and a
reusable console. It connects to a Service rather than running the Agent locally.

## Quick start

[Set up the workspace](../../README.md#set-up-locally) and
[start a Service](../duraagent-services/README.md#start-the-service).
Set `DURA_AGENT_TOKEN` in the client environment to the same private Service token.

```bash
dura-agent models
# Replace the placeholder with an exact name returned above.
dura-agent create demo --model '<advertised-name>'
dura-agent send demo 'Hello' --input-id first-message
dura-agent sessions
dura-agent status demo
dura-agent history demo
```

Global routing options precede the command:

```bash
dura-agent --url http://127.0.0.1:8765 --runtime main status demo
```

Use `dura-agent watch <session>` to stream live ephemeral updates and committed
events, `receipt` to answer an inquiry, and `resume` to continue after a turn
limit.
Admission is not completion; inspect status/history before retrying uncertain
writes. Run `dura-agent --help` or `dura-agent COMMAND --help` for options.

## Further reading

- [Python client source](src/duraagent/clients/cli/)
- [Reusable console](src/duraagent/clients/cli/console.py)
- [Shared-process console example](../../examples/README.md#shared-process-console)
- [Service configuration](../duraagent-services/README.md#configuration)
- [Service transport contract](../../docs/ubiquitous-language.md#service-transport)
