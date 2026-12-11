from dataclasses import asdict, dataclass, field

from duraagent.harness.extensions.api import (
    BoundProvider,
    Extension,
    ExtensionRegistry,
    ExtensionSpec,
)

from ._provider import GitHubCopilotProvider, InstanceConfig


@dataclass(frozen=True, kw_only=True)
class GitHubCopilotConfig:
    instances: list[InstanceConfig] = field(default_factory=lambda: [InstanceConfig()])

    def __post_init__(self):
        if not self.instances or any(
            not isinstance(instance, InstanceConfig) for instance in self.instances
        ):
            raise ValueError("GitHub Copilot requires at least one configured instance")
        if len({instance.provider_id for instance in self.instances}) != len(self.instances):
            raise ValueError("Duplicate GitHub Copilot provider identities")


def github_copilot(config: GitHubCopilotConfig | None = None) -> Extension:
    settings = GitHubCopilotConfig() if config is None else config
    return Extension(
        id="github-copilot",
        version="1",
        config=asdict(settings),
        providers=tuple(
            BoundProvider(
                provider_id=instance.provider_id,
                provider_type="github-copilot",
                provider=GitHubCopilotProvider(
                    instance_id=instance.provider_id, timeout=float(instance.timeout)
                ),
            )
            for instance in settings.instances
        ),
    )


def register(registry: ExtensionRegistry) -> ExtensionSpec:
    registry.register("github-copilot", "1", GitHubCopilotConfig, github_copilot)
    return ExtensionSpec(id="github-copilot", version="1", default_enabled=False)
