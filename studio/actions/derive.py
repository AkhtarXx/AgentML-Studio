"""Derived-feature actions: datetime parts, haversine distance, datetime difference.

Fix Wave 3 (KC7 3, docs/research/2026-practitioner-research/kaggle-reality-check/
KC7_scale_probes.md): on the 1,458,644-row NYC Taxi probe the studio trainer
reached 0.55616 sealed RMSLE with tool-native features while the same LightGBM
plus just two derived features the vocabulary lacked — haversine
pickup->dropoff and hour-of-day — scored 0.44395. "+0.112 RMSLE is feature
vocabulary ALONE (haversine + hour-of-day — two derived features the
trainer's vocabulary lacks; the reference model reaches 81% of the no-leak
winner's depth with just those two)." These actions give the prep layer that
vocabulary deterministically (pure stdlib math, fixed constants, sorted
outputs).

Trainer-side wiring (Fix wave 4, R11 §4.3): ``studio/trainer.py``'s
``Feature.operation`` now also names ``hour_of_day`` / ``month`` /
``haversine`` / ``abs_datetime_difference``, implemented as thin wrappers
over this module's pure helpers (``parse_datetime``, ``haversine_km``) so
the trainer's derived features and these prep actions can never disagree
about the math. ``abs_datetime_difference`` is deliberately absent from
the trainer's auto-discovery (the KC7 target-identity leak) and available
only as an explicit ``derived`` spec.

Fix wave 5 (KC9 §gap 1): ``year`` joins the parts — the single biggest
feature gap the campaign measured (−0.039 RMSLE on Bike Sharing, 41% of
the winner gap; the +64.8% 2011→2012 mean shift the non-stationarity
finding reports but the vocabulary could not express). Both sides gain it
together: ``datetime_parts`` derives ``{column}_year`` and the trainer's
``Feature.operation`` vocabulary plus its discover path carry it, so prep
columns and trainer-derived parts stay one vocabulary.

Fix wave 7 (KC15 §"Fix priorities" item 2, the Rossmann blind): grouped
rolling aggregates — the winners' #1 feature family. KC15 measured the
tool at 0.20614 sealed RMSPE where the winner's core craft was "per-store
rolling stats over quarter/year split by dow/promo" and the gap ladder
shows "perfect per-store calibration ≈0.151 — between-store std 0.1372
dominates", while the trainer vocabulary had NO grouped rolling op at
all. ``grouped_rolling_stats`` adds the family on both sides at once:
this action for the prep layer, and ``Feature(operation="rolling_stat")``
in the trainer — a thin wrapper over the SAME pure helper
(:func:`grouped_rolling_values`), so prep columns and trainer-derived
features can never disagree about the math. Strictly causal by
construction: a row's aggregate sees only STRICTLY EARLIER rows of its
own entity×group cell (rows sharing an order value never see each other
— the ``lag`` operation's "simultaneous events cannot predict one
another" rule).
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import timezone
from itertools import groupby

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
    hashable,
    parse_datetime,
    py,
    require_column,
    require_columns,
)
from studio.actions.registry import REGISTER

#: Mean-Earth-radius sphere used by every Kaggle NYC-taxi reference kernel
#: (R = 6371.0 km) — the convention KC7 3's reference model measured with.
#: Fixed, not configurable: the feature must replay byte-identically.
EARTH_RADIUS_KM = 6371.0

_DATETIME_PARTS = ("hour", "dayofweek", "month", "year")
_DIFFERENCE_UNITS = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
}


def haversine_km(
    lat_a: float, lon_a: float, lat_b: float, lon_b: float
) -> float:
    """Great-circle distance in kilometres on the mean-radius sphere.

    Pure math-module implementation (deterministic, no dependencies)::
        a = sin(dlat/2)^2 + cos(lat_a) * cos(lat_b) * sin(dlon/2)^2
        d = 2 * R * asin(sqrt(a))
    The ``a`` term is clamped to [0, 1] before ``asin`` so floating
    overshoot on antipodal or identical points cannot raise.
    """
    phi_a = math.radians(lat_a)
    phi_b = math.radians(lat_b)
    d_phi = math.radians(lat_b - lat_a)
    d_lambda = math.radians(lon_b - lon_a)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi_a) * math.cos(phi_b) * math.sin(d_lambda / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


@REGISTER(
    "datetime_parts",
    "transform",
    "Datetime parts",
    "Decompose a datetime column into calendar-part columns: {column}_hour (0-23), {column}_dayofweek (Monday=0), {column}_month (1-12), {column}_year. Values parse via ISO-8601 plus common formats; unparseable cells become null in every part. (KC7 3: hour-of-day is half of the +0.112 RMSLE the feature vocabulary lacked on NYC Taxi. KC9 §gap 1: year is the single biggest feature gap measured in the campaign — −0.039 RMSLE on Bike Sharing, 41% of the winner gap; the +64.8% 2011→2012 mean shift the non-stationarity finding reports but the vocabulary could not express.)",
    {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "parts": {
                "type": "array",
                "items": {"type": "string", "enum": list(_DATETIME_PARTS)},
                "description": "Parts to derive (default: all four, in hour/dayofweek/month/year order)",
            },
        },
        "required": ["column"],
    },
)
class DatetimeParts:
    """Calendar decomposition of one datetime column. Parses each cell with
    the shared parse_datetime (ISO-8601 plus common formats); unparseable
    cells become None in every requested part column; rows lacking the
    source column are unchanged. Output naming matches
    studio.features.history_features ({column}_hour / _dayofweek / _month),
    so the prep action and the point-in-time feature builder speak one
    vocabulary. Part-column collisions raise (list the offenders) — derived
    columns never silently overwrite.

    dayofweek is Monday=0 .. Sunday=6 (the pandas ``.dt.dayofweek`` /
    Python ``date.weekday()`` convention); month is 1-12; year is the
    calendar year (fix wave 5, KC9 §gap 1 — the non-stationarity part:
    −0.039 RMSLE measured on Bike Sharing, 41% of the winner gap, the
    +64.8% 2011→2012 mean shift the vocabulary could not express)."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column = params.get("column")
        parts = params.get("parts")
        if parts is None:
            parts = list(_DATETIME_PARTS)
        if not isinstance(parts, (list, tuple)) or not parts:
            raise ValueError(f"datetime_parts: 'parts' must be a non-empty list from {_DATETIME_PARTS}")
        parts = list(parts)
        if len(set(parts)) != len(parts):
            raise ValueError(f"datetime_parts: 'parts' contains duplicates: {parts}")
        unknown = [part for part in parts if part not in _DATETIME_PARTS]
        if unknown:
            raise ValueError(f"datetime_parts: unknown part(s) {unknown}; choose from {_DATETIME_PARTS}")
        if not rows:
            return []
        cols = columns_of(rows)
        require_column(cols, column, "datetime_parts")
        collisions = [f"{column}_{part}" for part in parts if f"{column}_{part}" in cols]
        if collisions:
            raise ValueError(f"datetime_parts: output column(s) {collisions} already exist")
        out = []
        for row in rows:
            new_row = dict(row)
            if column in new_row:
                parsed = parse_datetime(new_row[column])
                for part in parts:
                    if parsed is None:
                        new_row[f"{column}_{part}"] = None
                    elif part == "hour":
                        new_row[f"{column}_{part}"] = parsed.hour
                    elif part == "dayofweek":
                        new_row[f"{column}_{part}"] = parsed.weekday()
                    elif part == "year":
                        new_row[f"{column}_{part}"] = parsed.year
                    else:  # month
                        new_row[f"{column}_{part}"] = parsed.month
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column = params.get("column")
        parts = params.get("parts") or list(_DATETIME_PARTS)
        accessors = {"hour": "hour", "dayofweek": "dayofweek", "month": "month", "year": "year"}
        body = [
            f"_dt = pd.to_datetime(df[{py(column)}])",
        ]
        for part in parts:
            body.append(f"df[{py(f'{column}_{part}')}] = _dt.dt.{accessors[part]}")
        body.append("del _dt")
        return "\n".join(code_lines("datetime_parts", ctx) + body)


@REGISTER(
    "haversine_distance",
    "transform",
    "Haversine distance (km)",
    "Great-circle distance in kilometres between two (lat, lon) column pairs, written to 'name' (default 'haversine_km'). Earth radius fixed at 6371.0 km (the reference-kernel convention). Rows where any coordinate is missing/non-numeric become null. (KC7 3: haversine is the other half of the +0.112 RMSLE the feature vocabulary lacked on NYC Taxi.)",
    {
        "type": "object",
        "properties": {
            "lat_a": {"type": "string", "description": "Latitude column of the first point"},
            "lon_a": {"type": "string", "description": "Longitude column of the first point"},
            "lat_b": {"type": "string", "description": "Latitude column of the second point"},
            "lon_b": {"type": "string", "description": "Longitude column of the second point"},
            "name": {"type": "string", "description": "Output column; default 'haversine_km'"},
        },
        "required": ["lat_a", "lon_a", "lat_b", "lon_b"],
    },
)
class HaversineDistance:
    """Per-row great-circle distance between the two coordinate pairs.
    Distance is symmetric in the pair order; each coordinate cell goes
    through best-effort numeric coercion (missing/non-numeric -> None, and
    one None nulls the whole distance for that row). Rows lacking any of
    the four source columns are unchanged; an existing output column name
    raises rather than silently overwriting.

    The radius is the module constant :data:`EARTH_RADIUS_KM` (6371.0 km),
    deliberately not a parameter: the derived feature must replay
    byte-identically (KC7's reference kernels all used 6371)."""

    HARNESS_GUARDED = True

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        lat_a, lon_a = params.get("lat_a"), params.get("lon_a")
        lat_b, lon_b = params.get("lat_b"), params.get("lon_b")
        name = params.get("name") or "haversine_km"
        sources = [lat_a, lon_a, lat_b, lon_b]
        if not rows:
            return []
        cols = columns_of(rows)
        require_columns(cols, sources, "haversine_distance")
        if name in cols:
            raise ValueError(f"haversine_distance: output column {name!r} already exists")
        out = []
        for row in rows:
            new_row = dict(row)
            if all(source in new_row for source in sources):
                coordinates = [as_number(new_row[source]) for source in sources]
                new_row[name] = (
                    None
                    if any(value is None for value in coordinates)
                    else haversine_km(*coordinates)
                )
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        name = params.get("name") or "haversine_km"
        lat_a, lon_a = params.get("lat_a"), params.get("lon_a")
        lat_b, lon_b = params.get("lat_b"), params.get("lon_b")
        body = [
            "import numpy as np",
            f"_p = np.radians(df[[{py(lat_a)}, {py(lon_a)}, {py(lat_b)}, {py(lon_b)}]])",
            f"_dphi = _p[{py(lat_b)}] - _p[{py(lat_a)}]",
            f"_dlon = _p[{py(lon_b)}] - _p[{py(lon_a)}]",
            f"_a = np.sin(_dphi / 2) ** 2 + np.cos(_p[{py(lat_a)}]) * np.cos(_p[{py(lat_b)}]) * np.sin(_dlon / 2) ** 2",
            f"df[{py(name)}] = 2 * {EARTH_RADIUS_KM} * np.arcsin(np.sqrt(np.clip(_a, 0, 1)))",
            "del _p, _dphi, _dlon, _a",
        ]
        return "\n".join(code_lines("haversine_distance", ctx) + body)


@REGISTER(
    "datetime_difference",
    "transform",
    "Datetime difference",
    "Absolute elapsed time |column_b - column_a| between two datetime columns, in 'unit' (default seconds), written to 'name' (default '{a}_{b}_diff_{unit}'). Unparseable cells become null. (KC7 3: trip duration == |dropoff - pickup| is the target-identity shape — when the difference replicates the target it is a leak, not a feature; the target-identity screen (Fix Wave 3, agent FIX-5) pairs with this action and must flag that case. Derive it only when both timestamps genuinely exist at prediction time.)",
    {
        "type": "object",
        "properties": {
            "column_a": {"type": "string", "description": "First datetime column"},
            "column_b": {"type": "string", "description": "Second datetime column"},
            "unit": {"type": "string", "enum": list(_DIFFERENCE_UNITS), "description": "Output unit (default 'seconds')"},
            "name": {"type": "string", "description": "Output column; default '{a}_{b}_diff_{unit}'"},
        },
        "required": ["column_a", "column_b"],
    },
)
class DatetimeDifference:
    """Absolute difference between two datetime columns (the trip-duration
    class: |dropoff - pickup|). Each cell parses with the shared
    parse_datetime; if either side is unparseable the result is None. Rows
    lacking either source column are unchanged; an existing output column
    name raises rather than silently overwriting.

    Deliberately NOT auto-proposed by PrepSession.suggest(): on KC7's taxi
    probe the duration target was exactly |dropoff_datetime - pickup_datetime|,
    so proposing it blindly would manufacture the campaign's own headline
    leak; the target-identity screen (agent FIX-5) is the guard that pairs
    with this vocabulary entry."""

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        column_a, column_b = params.get("column_a"), params.get("column_b")
        unit = params.get("unit", "seconds")
        if unit not in _DIFFERENCE_UNITS:
            raise ValueError(
                f"datetime_difference: 'unit' must be one of {sorted(_DIFFERENCE_UNITS)}, got {unit!r}"
            )
        name = params.get("name") or f"{column_a}_{column_b}_diff_{unit}"
        if not rows:
            return []
        cols = columns_of(rows)
        require_column(cols, column_a, "datetime_difference", param="column_a")
        require_column(cols, column_b, "datetime_difference", param="column_b")
        if column_a == column_b:
            raise ValueError(
                "datetime_difference: 'column_a' and 'column_b' must differ (a column minus itself is always zero)"
            )
        if name in cols:
            raise ValueError(f"datetime_difference: output column {name!r} already exists")
        scale = _DIFFERENCE_UNITS[unit]
        out = []
        for row in rows:
            new_row = dict(row)
            if column_a in new_row and column_b in new_row:
                start = parse_datetime(new_row[column_a])
                end = parse_datetime(new_row[column_b])
                if start is None or end is None:
                    new_row[name] = None
                else:
                    new_row[name] = abs((end - start).total_seconds()) / scale
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        column_a, column_b = params.get("column_a"), params.get("column_b")
        unit = params.get("unit", "seconds")
        name = params.get("name") or f"{column_a}_{column_b}_diff_{unit}"
        body = [
            f"df[{py(name)}] = ("
            f"pd.to_datetime(df[{py(column_b)}]) - pd.to_datetime(df[{py(column_a)}])"
            ").abs().dt.total_seconds()",
            f"df[{py(name)}] = df[{py(name)}] / {py(_DIFFERENCE_UNITS[unit])}",
        ]
        return "\n".join(code_lines("datetime_difference", ctx) + body)


#: Fix wave 7 (KC15): the grouped-rolling stats the Rossmann winners built
#: their #1 feature family from — one per entity×group cell, over the most
#: recent ``window`` STRICTLY-EARLIER observations.
ROLLING_STATS = ("mean", "median", "std", "count")


def _order_tick(value):
    """Causal order key for a rolling window: epoch seconds for datetimes
    (naive = UTC, the trainer's ``_timestamp`` convention), the number itself
    for numeric order columns (an integer event-day axis), loud ValueError
    otherwise — a row whose order cannot be parsed cannot be placed in time,
    and a silently mis-ordered rolling window is a leak, not a feature."""
    stamp = parse_datetime(value)
    if stamp is not None:
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.timestamp()
    number = as_number(value)
    if number is None:
        raise ValueError(
            f"grouped_rolling_stats: order column value {value!r} is neither a datetime "
            "nor a number — rolling windows are causal, so every row must be placeable "
            "in time (KC15: the winners' per-store rolling stats, sorted by date)"
        )
    return number


def _rolling_reduce(past, window, stats):
    """The (up to) ``window`` most recent past values reduced to the stats.

    Population std (ddof=0): a single past observation is a spread of 0, not
    a null — the feature must be defined from the first usable lag onward.
    An empty window reports ``count=0`` and None for the other stats.
    """
    values = past[-window:] if window < len(past) else past
    if not values:
        return {stat: (0.0 if stat == "count" else None) for stat in stats}
    reduced = {}
    for stat in stats:
        if stat == "count":
            reduced[stat] = float(len(values))
        elif stat == "mean":
            reduced[stat] = sum(values) / len(values)
        elif stat == "median":
            ordered = sorted(values)
            middle = len(ordered) // 2
            reduced[stat] = (ordered[middle] if len(ordered) % 2
                              else (ordered[middle - 1] + ordered[middle]) / 2)
        else:  # std
            mean = sum(values) / len(values)
            reduced[stat] = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    return reduced


def grouped_rolling_values(
    rows: list[dict],
    *,
    entity_column: str,
    group_columns: list[str] | tuple[str, ...] | None,
    value_column: str,
    order_column: str,
    window: int,
    stats: list[str] | tuple[str, ...],
) -> list[dict[str, float | None]]:
    """Per-row strictly-past grouped rolling aggregates, aligned with the
    input row order (fix wave 7, KC15).

    The pure core shared by the ``grouped_rolling_stats`` prep action and the
    trainer's ``Feature(operation="rolling_stat")`` — one vocabulary, one math.
    Each row belongs to the cell keyed by its (entity, *group) values; the
    aggregate at a row reads only STRICTLY EARLIER rows of the same cell
    (ordered by ``order_column``; rows sharing an order value never see one
    another — the ``lag`` operation's simultaneity rule), over the most
    recent ``window`` usable past values. Returns one ``{stat: value}`` dict
    per input row, in the input row order.
    """
    if window < 1:
        raise ValueError(f"grouped_rolling_stats: 'window' must be >= 1, got {window!r}")
    stats = list(stats)
    unknown = [stat for stat in stats if stat not in ROLLING_STATS]
    if unknown:
        raise ValueError(f"grouped_rolling_stats: unknown stat(s) {unknown}; choose from {ROLLING_STATS}")
    if len(set(stats)) != len(stats):
        raise ValueError(f"grouped_rolling_stats: 'stats' contains duplicates: {stats}")
    keys = [entity_column, *(group_columns or ())]
    cells: dict[tuple, list[tuple[float, int]]] = defaultdict(list)
    for index, row in enumerate(rows):
        cell = tuple(hashable(row.get(column)) for column in keys)
        cells[cell].append((_order_tick(row.get(order_column)), index))
    output: list[dict[str, float | None] | None] = [None] * len(rows)
    for series in cells.values():
        past: list[float] = []
        for _, simultaneous in groupby(sorted(series), key=lambda item: item[0]):
            positions = [index for _, index in simultaneous]
            # Every row at this order value sees the SAME strictly-past
            # window — none of them sees another row at the same instant.
            reduced = _rolling_reduce(past, window, stats)
            for index in positions:
                output[index] = reduced
            for index in positions:
                if (value := as_number(rows[index].get(value_column))) is not None:
                    past.append(value)
    return output


@REGISTER(
    "grouped_rolling_stats",
    "transform",
    "Grouped rolling stats (strictly causal)",
    "Per-entity rolling mean/median/std/count over the most recent 'window' STRICTLY-EARLIER rows of each entity×group cell, ordered by 'order_column'. One output column per requested stat: {name}_{stat} (default name '{value}_rolling{window}'). Rows sharing an order value never see each other; an empty window yields count=0 and null stats. Unparseable order cells raise (a rolling window that cannot be placed in time is a leak, not a feature). (KC15: per-store rolling stats split by dow/promo are the Rossmann winners' #1 feature family — the tool's vocabulary lacked a grouped rolling op entirely; between-store std 0.1372 dominated the gap ladder.)",
    {
        "type": "object",
        "properties": {
            "entity_column": {"type": "string", "description": "Entity column (e.g. Store)"},
            "group_columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Additional grouping columns within the entity (e.g. [Promo] or [DayOfWeek]); default []",
            },
            "value_column": {"type": "string", "description": "Numeric column aggregated"},
            "order_column": {"type": "string", "description": "Chronological order column (datetime or numeric)"},
            "window": {"type": "integer", "minimum": 1, "description": "Number of past observations per cell"},
            "stats": {
                "type": "array",
                "items": {"type": "string", "enum": list(ROLLING_STATS)},
                "description": "Stats to derive (default: ['mean'])",
            },
            "name": {"type": "string", "description": "Output base name; default '{value}_rolling{window}'"},
        },
        "required": ["entity_column", "value_column", "order_column", "window"],
    },
)
class GroupedRollingStats:
    """Strictly causal grouped rolling aggregates (fix wave 7, KC15).

    The Rossmann winner's core feature family — per-store rolling stats
    split by dow/promo — expressed as a pure row transform: within each
    (entity, *groups) cell, ordered by ``order_column``, a row's outputs
    reduce the most recent ``window`` STRICTLY-EARLIER usable values of
    ``value_column``. Causality is structural, not advisory: same-instant
    rows are mutually invisible (the ``lag`` rule), the first row of a cell
    has an empty window (count 0, null stats), and value cells that fail
    numeric coercion are skipped rather than poisoning the window. Rows
    lacking any source column leave the action unchanged; an existing
    output column raises rather than silently overwriting.

    Deliberately NOT harness-guarded (the datetime_difference precedent):
    no studio surface proposes it from harness findings yet, so the
    guarded-set pin stays untouched — the operator derives it explicitly.
    """

    def apply(self, rows: list[dict], params: dict) -> list[dict]:
        entity = params.get("entity_column")
        groups = params.get("group_columns") or []
        value = params.get("value_column")
        order = params.get("order_column")
        window = params.get("window")
        stats = params.get("stats")
        if stats is None:
            stats = ["mean"]
        name = params.get("name") or f"{value}_rolling{window}"
        if not isinstance(window, int) or isinstance(window, bool) or window < 1:
            raise ValueError(f"grouped_rolling_stats: 'window' must be an integer >= 1, got {window!r}")
        if not rows:
            return []
        cols = columns_of(rows)
        require_column(cols, entity, "grouped_rolling_stats", param="entity_column")
        require_column(cols, value, "grouped_rolling_stats", param="value_column")
        require_column(cols, order, "grouped_rolling_stats", param="order_column")
        # group_columns is optional (the default [] rolls per entity alone).
        groups = params.get("group_columns") or []
        groups = (require_columns(cols, groups, "grouped_rolling_stats", param="group_columns")
                  if groups else [])
        if not isinstance(stats, (list, tuple)) or not stats:
            raise ValueError(f"grouped_rolling_stats: 'stats' must be a non-empty list from {ROLLING_STATS}")
        stats = list(stats)
        outputs = [f"{name}_{stat}" for stat in stats]
        collisions = [out for out in outputs if out in cols]
        if collisions:
            raise ValueError(f"grouped_rolling_stats: output column(s) {collisions} already exist")
        reduced = grouped_rolling_values(rows, entity_column=entity, group_columns=groups,
                                         value_column=value, order_column=order,
                                         window=window, stats=stats)
        out = []
        for row, values in zip(rows, reduced):
            new_row = dict(row)
            for stat in stats:
                new_row[f"{name}_{stat}"] = values[stat]
            out.append(new_row)
        return out

    def code(self, params: dict, ctx: dict) -> str:
        entity = params.get("entity_column")
        groups = params.get("group_columns") or []
        value = params.get("value_column")
        order = params.get("order_column")
        window = params.get("window")
        stats = list(params.get("stats") or ["mean"])
        # The emitted snippet interpolates stats as method names, so they are
        # validated here exactly as apply() validates them — the emitted-code
        # quoting fuzz (L14 F6) refuses adversarial params rather than
        # letting them break out of the pandas expression.
        unknown = [stat for stat in stats if stat not in ROLLING_STATS]
        if unknown:
            raise ValueError(
                f"grouped_rolling_stats: unknown stat(s) {unknown}; choose from {ROLLING_STATS}"
            )
        if not isinstance(window, int) or isinstance(window, bool) or window < 1:
            raise ValueError(f"grouped_rolling_stats: 'window' must be an integer >= 1, got {window!r}")
        name = params.get("name") or f"{value}_rolling{window}"
        key = repr([entity] + list(groups))
        body = ["import numpy as np",
                f"_sorted = df.sort_values([{py(order)}], kind='stable')",
                "# note: rows sharing an order value are mutually excluded by the stdlib action;",
                "# this pandas equivalent sees same-timestamp rows sorted earlier as 'past'",
                f"_cell = _sorted.groupby({key}, dropna=False, sort=False)[{py(value)}]"]
        for stat in stats:
            if stat == "std":
                agg = (f"lambda s: s.shift(1).rolling({window}, min_periods=1)"
                       ".apply(lambda w: float(np.std(w)))")
            else:
                agg = f"lambda s: s.shift(1).rolling({window}, min_periods=1).{stat}()"
            output = f"{name}_{stat}"
            body.append(f"_sorted[{py(output)}] = _cell.transform({agg})")
            body.append(f"df[{py(output)}] = _sorted[{py(output)}].reindex(df.index)")
        body.append("del _sorted, _cell")
        return "\n".join(code_lines("grouped_rolling_stats", ctx) + body)
