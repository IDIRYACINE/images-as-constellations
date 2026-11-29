_MODEL_REGISTRY = {}


def register_model(func):
    _MODEL_REGISTRY[func.__name__] = func
    return func


def create_model(name, **kwargs):
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"unknown model {name!r}; registered: {sorted(_MODEL_REGISTRY)}")
    return _MODEL_REGISTRY[name](**kwargs)
