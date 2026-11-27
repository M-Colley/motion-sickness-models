"""Named model presets.

A preset is a zero-argument factory that returns a model configured with the
parameter values of one publication. Third-party packages can add presets by
calling ``register`` at import time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .base import Model

_FACTORIES: dict[str, Callable[[], Model]] = {}


def register(name: str) -> Callable[[Callable[[], Model]], Callable[[], Model]]:
    """Decorator that registers a preset factory under ``name``."""

    def deco(factory: Callable[[], Model]) -> Callable[[], Model]:
        if name in _FACTORIES:
            raise ValueError(f"model preset {name!r} is already registered")
        _FACTORIES[name] = factory
        return factory

    return deco


def get_model(name: str) -> Model:
    """Instantiate a registered preset."""
    try:
        return _FACTORIES[name]()
    except KeyError as err:
        raise KeyError(f"unknown model {name!r}; known: {model_names()}") from err


def model_names() -> list[str]:
    return sorted(_FACTORIES)


@dataclass(frozen=True)
class ModelInfo:
    name: str
    scale: str
    requires: tuple[str, ...]
    status: str
    summary: str
    references: tuple[str, ...]


def list_models() -> list[ModelInfo]:
    """Describe every registered preset."""
    out = []
    for name in model_names():
        m = get_model(name)
        out.append(
            ModelInfo(
                name=name,
                scale=str(m.scale),
                requires=tuple(sorted(getattr(m, "requires", frozenset()))),
                status=m.status,
                summary=m.summary,
                references=tuple(r.citation for r in m.references),
            )
        )
    return out
