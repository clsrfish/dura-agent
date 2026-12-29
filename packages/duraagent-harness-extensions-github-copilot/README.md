# GitHub Copilot provider extension

`duraagent-harness-extensions-github-copilot` provides model discovery and invocation
through LiteLLM. Harness and Service do not install this provider implicitly.

## Login and select

After [workspace setup](../../README.md#set-up-locally):

```bash
dura-agent-github-copilot login
```

Login is separate from the Copilot app/editor and does not verify model access.
Credentials default to `~/.config/litellm/github_copilot`; use
`GITHUB_COPILOT_TOKEN_DIR` to choose another host-side directory.
Keep credentials out of configuration and source control.

Once installed, the [Service](../duraagent-services/README.md#start-the-service)
discovers this extension automatically via Python entry points (`duraagent.extensions`).
Enable it in `duraagent.toml` (or via Settings UI), then use `dura-agent model list`
to discover exact model selectors. Real model requests may consume your subscription
allowance.

## Configuration

The default provider ID is `github-copilot`. To enable and configure an instance
in `duraagent.toml`:

```toml
[providers.work]
type = "github-copilot"
timeout = 30.0
```

Keep IDs stable for saved Sessions. IDs distinguish configurations, not accounts;
instances share the host-selected credentials.

## Further reading

- [Registration, configuration and embedding API](src/duraagent/harness/extensions/github_copilot/__init__.py)
- [Direct embedding example](../../examples/embedded_agent.py)
- [Ownership and model boundaries](../../docs/ubiquitous-language.md#ownership-and-model-boundaries)
