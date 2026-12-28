"""Bundled graph runtime."""


def __getattr__(name):
    if name in ("port", "record"):
        from .. import _builder

        return getattr(_builder, name)
    raise AttributeError(name)
