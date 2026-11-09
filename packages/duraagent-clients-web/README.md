# DuraAgent Web client

`duraagent-clients-web` is an independently installable package shell for a future
Web client. Its Python import path is `duraagent.clients.web`.

The package currently provides no UI, Web framework, transport implementation,
runtime entry point or agent engine. Importing it performs no initialization, and
it has no runtime dependencies.

Future client interactions belong at the public `duraagent.services.protocol`
boundary, provided by the separate `duraagent-services-protocol` distribution.
Dependencies on public definitions will be added when used; Service internals
and Harness Runtime implementations are not client dependencies.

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
