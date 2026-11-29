"""Action registry: the REGISTER decorator + lookups.

Contract (studio/CONTRACTS.md):

    actions/registry.py: REGISTER decorator -> ACTIONS dict; list_actions()
    -> list[ActionSpec]; get_action(action_id) -> (ActionSpec, apply_fn,
    code_fn).

``REGISTER`` decorates a small class exposing ``apply(self, rows, params)``
and ``code(self, params, ctx)``; one instance is created at import time and
its bound methods are stored. ``import studio.actions`` imports this module
first and then every category module (see ``platform/actions/__init__.py``),
so all registration side effects have run by the time the package import
returns.
"""
from __future__ import annotations

from typing import Any, Callable

from studio.types import ActionSpec

#: action_id -> (ActionSpec, apply_fn, code_fn)
ACTIONS: dict[str, tuple[ActionSpec, Callable[..., list[dict]], Callable[..., str]]] = {}


def REGISTER(  # noqa: N802 - contract-mandated name
    action_id: str,
    category: str,
    title: str,
    description: str = "",
    params_schema: dict[str, Any] | None = None,
) -> Callable[[type], type]:
    """Class decorator registering one preprocessing action.

    The decorated class must define:

        apply(self, rows: list[dict], params: dict) -> list[dict]   # pure
        code(self, params: dict, ctx: dict) -> str                  # pandas snippet

    A class attribute ``HARNESS_GUARDED = True`` marks actions the executor's
    suggest() layer proposes from harness findings (informational only).
    """

    def decorate(cls: type) -> type:
        instance = cls()
        spec = ActionSpec(
            action_id=action_id,
            category=category,
            title=title,
            description=description,
            params_schema=dict(params_schema or {}),
            harness_guarded=bool(getattr(cls, "HARNESS_GUARDED", False)),
        )
        if action_id in ACTIONS:
            raise ValueError(f"action_id {action_id!r} is already registered")
        ACTIONS[action_id] = (spec, instance.apply, instance.code)
        return cls

    return decorate


def list_actions() -> list[ActionSpec]:
    """All registered ActionSpecs, in registration order."""
    return [spec for spec, _, _ in ACTIONS.values()]


def get_action(action_id: str) -> tuple[ActionSpec, Callable, Callable]:
    """(ActionSpec, apply_fn, code_fn) for one action; KeyError if unknown."""
    try:
        return ACTIONS[action_id]
    except KeyError:
        raise KeyError(
            f"unknown action_id {action_id!r}; available actions: {sorted(ACTIONS)}"
        ) from None
