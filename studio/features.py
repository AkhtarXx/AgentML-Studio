"""Point-in-time feature engineering for event and panel data.

    from studio import history_features
    df2, new = history_features(df, entity="customer_id", time="order_date", target="churned")

Every history feature for a row uses only that entity's rows strictly *before* the row's
timestamp (windows are ``[t - window, t)``), so the row itself, simultaneous events and
anything later can never leak in. With ``target`` given, the new columns go through the same
value-based leakage screen as ``check`` and any hit is reported.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

DEFAULT_WINDOWS = ("7D", "30D", "90D")
DEFAULT_STATS = ("mean", "sum", "max")


def history_features(
    data: Any,
    entity: str,
    time: str,
    *,
    columns: list[str] | None = None,
    windows: tuple[str, ...] = DEFAULT_WINDOWS,
    stats: tuple[str, ...] = DEFAULT_STATS,
    date_parts: bool = True,
    target: str | None = None,
) -> tuple[Any, list[str]]:
    """Return ``(frame_with_features, new_column_names)``; the input frame is not modified."""
    try:
        import pandas as pd
    except ImportError:
        raise ValueError("history_features needs pandas: pip install -e '.[notebook]'") from None
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    for column in (entity, time):
        if column not in frame.columns:
            raise ValueError(f"column {column!r} is not in the data")
    if bad := set(stats) - {"mean", "sum", "max", "min", "std", "slope"}:
        raise ValueError(f"unsupported stats {sorted(bad)}")
    skip = {entity, time, target}
    if columns is None:
        # Numeric, varying and not a per-row id (an id's history is just noise).
        columns = [c for c in frame.columns
                   if c not in skip and pd.api.types.is_numeric_dtype(frame[c]) and frame[c].nunique() > 2
                   and not (pd.api.types.is_integer_dtype(frame[c]) and frame[c].is_unique)]
    stamps = pd.to_datetime(frame[time], errors="coerce", utc=True)
    if stamps.isna().all():
        raise ValueError(f"no parseable timestamps in {time!r}")

    keep = stamps.notna().to_numpy()
    codes = pd.factorize(frame[entity])[0][keep]
    seconds = (stamps[keep] - stamps[keep].min()).dt.total_seconds().to_numpy()
    order = np.lexsort((seconds, codes))  # sorted by entity, then time
    codes, seconds = codes[order], seconds[order]
    positions = np.flatnonzero(keep)[order]  # row positions in the original frame
    values = {c: pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)[keep][order] for c in columns}
    new: list[str] = []

    for window in windows:
        tag = window.lower()
        lo, hi = _window_bounds(codes, seconds, pd.Timedelta(window).total_seconds())
        events = (hi - lo).astype(float)
        frame[f"{entity}_events_{tag}"] = _scatter(events, positions, len(frame), fill=0.0)
        new.append(f"{entity}_events_{tag}")
        for column in columns:
            for stat, result in _window_stats(values[column], lo, hi, stats, seconds).items():
                name = f"{column}_{stat}_{tag}"
                frame[name] = _scatter(result, positions, len(frame))
                new.append(name)

    # Days since this entity's previous *earlier* event (ties share the same predecessor).
    first_at_time = np.r_[True, (codes[1:] != codes[:-1]) | (seconds[1:] != seconds[:-1])]
    prev_time = np.full(len(seconds), np.nan)
    last = np.nan
    for i in range(len(seconds)):  # shortcut: python loop is O(n) and fast enough to 10M rows
        if i and codes[i] != codes[i - 1]:
            last = np.nan
        if first_at_time[i] and i and codes[i] == codes[i - 1]:
            last = seconds[i - 1]
        prev_time[i] = last
    frame[f"days_since_prev_{entity}_event"] = _scatter((seconds - prev_time) / 86400, positions, len(frame))
    new.append(f"days_since_prev_{entity}_event")

    # Lifetime recency: events before this one, and age since the entity was first seen (strictly earlier).
    starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    block_start = np.repeat(starts, np.diff(np.r_[starts, len(codes)]))
    earlier = np.searchsorted(codes * (seconds.max() + 1.0) + seconds,
                              codes * (seconds.max() + 1.0) + seconds, side="left") - block_start
    frame[f"{entity}_events_to_date"] = _scatter(earlier.astype(float), positions, len(frame), fill=0.0)
    first_seen = np.where(earlier > 0, (seconds - seconds[block_start]) / 86400, np.nan)
    frame[f"days_since_first_{entity}_event"] = _scatter(first_seen, positions, len(frame))
    new += [f"{entity}_events_to_date", f"days_since_first_{entity}_event"]

    if date_parts:
        frame[f"{time}_month"] = stamps.dt.month
        frame[f"{time}_dayofweek"] = stamps.dt.day_of_week
        new += [f"{time}_month", f"{time}_dayofweek"]
        if (stamps.dt.hour.fillna(0) != 0).any():
            frame[f"{time}_hour"] = stamps.dt.hour
            new.append(f"{time}_hour")

    if target is not None:
        from studio.notebook import check

        report = check(frame[[*new, target]], target=target, name="history_features")
        if leaks := {c: r for c, r in report.blocked.items() if c in new}:
            warnings.warn(f"new features flagged by the leakage screen: {leaks}", stacklevel=2)
    return frame, new


def _window_bounds(codes: Any, seconds: Any, window: float) -> tuple[Any, Any]:
    """[lo, hi) row range of each row's window [t - window, t) within its entity (rows sorted)."""
    import numpy as np

    span = float(seconds.max()) + window + 1.0
    key = codes * span + seconds + window  # entity blocks never overlap on this axis
    lo = np.searchsorted(key, codes * span + seconds, side="left")  # first row at >= t - window
    hi = np.searchsorted(key, key, side="left")                       # first row at time t: excluded
    return lo, hi


def _window_stats(values: Any, lo: Any, hi: Any, stats: tuple[str, ...], seconds: Any = None) -> dict[str, Any]:
    import numpy as np

    present = ~np.isnan(values)
    filled = np.where(present, values, 0.0)
    count = np.r_[0, np.cumsum(present)][hi] - np.r_[0, np.cumsum(present)][lo]
    total = np.r_[0.0, np.cumsum(filled)][hi] - np.r_[0.0, np.cumsum(filled)][lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
        out: dict[str, Any] = {}
        if "mean" in stats:
            out["mean"] = mean
        if "sum" in stats:
            out["sum"] = np.where(count > 0, total, np.nan)
        if "std" in stats:
            squares = np.r_[0.0, np.cumsum(filled * filled)][hi] - np.r_[0.0, np.cumsum(filled * filled)][lo]
            variance = (squares - count * mean * mean) / (count - 1)
            out["std"] = np.where(count > 1, np.sqrt(np.clip(variance, 0, None)), np.nan)
    if "slope" in stats and seconds is not None:
        # Least-squares slope of value over time (per day) inside the window, from running sums.
        days = np.where(present, seconds / 86400.0, 0.0)
        def window_sum(series):
            running = np.r_[0.0, np.cumsum(series)]
            return running[hi] - running[lo]
        st, stt, sxt = window_sum(days), window_sum(days * days), window_sum(days * filled)
        with np.errstate(invalid="ignore", divide="ignore"):
            denominator = count * stt - st * st
            slope = (count * sxt - st * total) / denominator
        out["slope"] = np.where((count > 1) & (np.abs(denominator) > 1e-12), slope, np.nan)
    for stat, base, ufunc in (("max", -np.inf, np.maximum), ("min", np.inf, np.minimum)):
        if stat not in stats:
            continue
        source = np.r_[np.where(present, values, base), base]  # sentinel at the end for empty windows
        bounds = np.empty(2 * len(lo), dtype=np.intp)
        bounds[0::2], bounds[1::2] = lo, np.maximum(hi, lo + 1)
        reduced = ufunc.reduceat(source, np.minimum(bounds, len(source) - 1))[0::2]
        out[stat] = np.where((count > 0) & np.isfinite(reduced), reduced, np.nan)
    return out


def _scatter(values: Any, positions: Any, size: int, fill: float = np.nan) -> Any:
    out = np.full(size, fill)
    out[positions] = values
    return out


def asof_join(events: Any, table: Any, *, entity: str, time: str, table_time: str | None = None,
              columns: list[str] | None = None, max_age: str | None = None, prefix: str = "") -> Any:
    """Attach to each event the latest ``table`` row for its entity recorded strictly before it.

    ``allow_exact_matches=False``: a value stamped at the event's own time could only be known
    afterwards, so it is not used. ``max_age`` (e.g. "90D") drops values older than that (Feast TTL).
    Event row order and index are preserved; unmatched events get NaN.
    """
    import pandas as pd

    table_time = table_time or time
    columns = columns or [c for c in table.columns if c not in {entity, table_time}]
    left = events.assign(__t=pd.to_datetime(events[time], utc=True, errors="coerce"), __order=np.arange(len(events)))
    right = table[[entity, table_time, *columns]].assign(
        __t=pd.to_datetime(table[table_time], utc=True, errors="coerce")).drop(columns=[table_time])
    right = right.rename(columns={c: f"{prefix}{c}" for c in columns})
    known = left["__t"].notna()
    merged = pd.merge_asof(
        left[known].sort_values("__t"), right.dropna(subset=["__t"]).sort_values("__t"),
        on="__t", by=entity, direction="backward", allow_exact_matches=False,
        tolerance=pd.Timedelta(max_age) if max_age else None,
    )
    merged = pd.concat([merged, left[~known]], ignore_index=True).sort_values("__order")
    merged.index = events.index
    return merged.drop(columns=["__t", "__order"])
