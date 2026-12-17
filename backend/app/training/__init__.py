from ..problems import RequestError

KIND = "adapter_train"


def retired() -> RequestError:
    return RequestError(
        410, "Built-in character adapter training has been retired.",
        code="training_retired", retryable=False,
        suggestions=["Use Brush v0.5.0 for training. Existing adapters and records remain available."],
    )
