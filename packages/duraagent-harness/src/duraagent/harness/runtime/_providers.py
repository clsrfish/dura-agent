from collections.abc import Iterable, Mapping

from duraagent.harness.domain._validation import revalidated
from duraagent.harness.extensions.api import BoundProvider

from ._contracts import ModelDescriptor, Provider, parse_model_selector


async def model_catalog(providers: Iterable[BoundProvider]) -> tuple[ModelDescriptor, ...]:
    models = []
    for contribution in providers:
        catalog = tuple(await contribution.provider.models())
        if any(not isinstance(model, ModelDescriptor) for model in catalog):
            raise TypeError("Provider catalog must contain ModelDescriptor values")
        for original in catalog:
            model = revalidated(original)
            if (model.provider_id, model.provider_type) != (
                contribution.provider_id,
                contribution.provider_type,
            ):
                raise ValueError(
                    f"Misattributed model in provider catalog: {contribution.provider_id}"
                )
            models.append(model)
    if len({model.name for model in models}) != len(models):
        raise ValueError("Provider catalog contains duplicate model identities")
    return tuple(models)


def resolve_provider(providers: Mapping[str, BoundProvider], selector: str) -> Provider:
    provider_id, _, _ = parse_model_selector(selector)
    contribution = providers.get(provider_id)
    if contribution is None:
        raise ValueError(f"Model provider is not available in this Session: {provider_id}")
    return contribution.provider
