from duraagent.harness.runtime import ModelDescriptor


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
