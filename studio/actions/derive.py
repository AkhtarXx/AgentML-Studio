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
"""
from __future__ import annotations

import math

from studio.actions._util import (
    as_number,
    code_lines,
    columns_of,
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
