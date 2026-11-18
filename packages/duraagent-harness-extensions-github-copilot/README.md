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

Start the [Service](../duraagent-services/README.md#start-the-service) with
`--extension duraagent.harness.extensions.github_copilot:register`.
Use `dura-agent models` to discover exact model selectors. Real model requests
may consume your subscription allowance.

## Configuration

The default provider ID is `github-copilot`. To configure an instance in the
Service's `--config` file:

```json
{
  "extensions": {
    "github-copilot": {
      "instances": [{"provider_id": "work", "timeout": 30.0}]
    }
  }
}
```

Keep IDs stable for saved Sessions. IDs distinguish configurations, not accounts;
instances share the host-selected credentials.

## Further reading

- [Registration, configuration and embedding API](src/duraagent/harness/extensions/github_copilot/__init__.py)
- [Direct embedding example](../../examples/embedded_agent.py)
- [Provider contracts](../../docs/ubiquitous-language.md#model-provider-requirements)
