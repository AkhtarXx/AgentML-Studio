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
    if bad := set(stats) - {"mean", "sum", "max", "min", "std"}:
        raise ValueError(f"unsupported stats {sorted(bad)}")
    skip = {entity, time, target}
    if columns is None:
        columns = [c for c in frame.columns
                   if c not in skip and pd.api.types.is_numeric_dtype(frame[c]) and frame[c].nunique() > 2]
    stamps = pd.to_datetime(frame[time], errors="coerce", utc=True)
    if stamps.isna().all():
        raise ValueError(f"no parseable timestamps in {time!r}")

    work = pd.DataFrame({"__entity": frame[entity].array, "__t": stamps.array, "__one": 1.0}, index=frame.index)
    for column in columns:
        work[column] = pd.to_numeric(frame[column], errors="coerce")
    work = work[work["__t"].notna()].sort_values(["__entity", "__t"], kind="stable")
    new: list[str] = []

    grouped = work.groupby("__entity", sort=False)
    for window in windows:
        tag = window.lower()
        # closed="left": the window is [t - window, t), so same-time and later rows are excluded.
        counts = _by_row(grouped.rolling(window, on="__t", closed="left")["__one"].sum(), work, pd)
        frame[f"{entity}_events_{tag}"] = counts.reindex(frame.index).fillna(0.0)
        new.append(f"{entity}_events_{tag}")
        for column in columns:
            rolled = grouped.rolling(window, on="__t", closed="left")[column]
            for stat in stats:
                values = _by_row(getattr(rolled, stat)(), work, pd)
                name = f"{column}_{stat}_{tag}"
                frame[name] = values.reindex(frame.index)
                new.append(name)

    # Days since this entity's previous *earlier* event (ties share the same predecessor).
    distinct = work[["__entity", "__t"]].drop_duplicates()
    distinct = distinct.assign(__prev=distinct.groupby("__entity")["__t"].shift())
    prev = work[["__entity", "__t"]].merge(distinct, on=["__entity", "__t"], how="left")
    prev.index = work.index
    frame[f"days_since_prev_{entity}_event"] = ((prev["__t"] - prev["__prev"]).dt.total_seconds() / 86400).reindex(frame.index)
    new.append(f"days_since_prev_{entity}_event")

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


def _by_row(result: Any, work: Any, pd: Any) -> Any:
    """Grouped time-rolling output comes back in ``work`` order (sorted by entity, time), indexed by
    group and timestamp; re-label it with the original row index."""
    if len(result) != len(work):
        raise RuntimeError("rolling output does not align with the input rows")
    return pd.Series(result.to_numpy(), index=work.index)
