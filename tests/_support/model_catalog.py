from unittest.mock import Mock

from duraagent.harness.extensions.api import BoundProvider
from duraagent.harness.runtime import ModelDescriptor, create_runtime
from duraagent.harness.testing import MockModelProvider


def descriptor(**fields):
    return ModelDescriptor(
        **{
            "provider_id": "work",
            "provider_type": "provider",
            "vendor": "vendor",
            "model_id": "model",
            **fields,
        }
    )


def contribution(identity="work", provider_type="adapter"):
    return BoundProvider(
        provider_id=identity, provider_type=provider_type, provider=MockModelProvider([])
    )


def runtime(*extensions):
    return create_runtime(
        store=Mock(spec_set=[]), tool_executions=Mock(spec_set=[]), extensions=extensions
    )
