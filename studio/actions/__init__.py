"""Platform preprocessing actions (registry + category modules).

Import contract (studio/CONTRACTS.md): ``import studio.actions`` imports
:mod:`platform.actions.registry` FIRST and then every category module, so
all @REGISTER side effects have run by the time this package import returns.

Typical use::

    from studio.actions import get_action, list_actions
    spec, apply_fn, code_fn = get_action("sentinel_to_null")
    rows = apply_fn(rows, {"sentinals": [-999, "NA"], "columns": None})
    snippet = code_fn(params, {"dataset": "credit", "columns": [...]})
"""
from __future__ import annotations

# registry first: category modules import REGISTER from it
from studio.actions import registry  # noqa: F401
from studio.actions.registry import (  # noqa: F401
    ACTIONS,
    REGISTER,
    get_action,
    list_actions,
)
# P1.4 (Round 7): pure join-cardinality helper the executor's guard calls on
# every allowed apply (fan-out note on near-unique groupby keys, delta notes
# on groupby/pivot) — exported here so studio.prep_session imports it from
# the package root like every other action-layer symbol. Same for
# parse_datetime (Fix Wave 3): prep_session's suggest-engine lint probes the
# exact parser the parse_dates/datetime_parts actions use, so lint and action
# can never disagree about what a date string is.
from studio.actions._util import parse_datetime  # noqa: F401
from studio.actions.reshape import row_count_before_after  # noqa: F401
from studio.actions import (  # noqa: F401  (imported for registration side effects)
    clean,
    derive,
    domain,
    encode,
    missing,
    reshape,
    schema,
    split,
    transform,
)
from studio.actions import filter as filter_module  # noqa: F401

__all__ = [
    "registry",
    "ACTIONS",
    "REGISTER",
    "get_action",
    "list_actions",
    "row_count_before_after",
    "parse_datetime",
    "schema",
    "missing",
    "clean",
    "filter_module",
    "transform",
    "reshape",
    "derive",
    "domain",
    "split",
    "encode",
]
