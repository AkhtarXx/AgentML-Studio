"""explore() and point-in-time history_features()."""

from __future__ import annotations

import random

import pytest

pd = pytest.importorskip("pandas")

from studio import explore, history_features  # noqa: E402


def _orders(n: int = 6000) -> "pd.DataFrame":
    rng = random.Random(5)
    rows = []
    for i in range(n):
        y = int(rng.random() < 0.1)
        rows.append({"order_id": i, "customer_id": f"C{rng.randint(1, 600)}",
                     "order_date": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                     "amount": round(rng.lognormvariate(3, 1), 2), "channel": rng.choice(["web", "app"]),
                     "country": "PK", "promo": "NA" if rng.random() < 0.7 else "Y",
                     "refunded": y, "churned": y})
    frame = pd.DataFrame(rows)
    frame["amount_usd"] = frame["amount"] * 0.0036
    return frame


def test_explore_reports_grain_entity_time_health_signals_and_redundancy() -> None:
    report = explore(_orders(), target="churned")
    assert report.primary_key == ["order_id"]
    assert report.entity["column"] == "customer_id"
    assert report.time["column"] == "order_date" and report.time["days"] > 300
    flags = {c["name"]: c["flags"] for c in report.columns}
    assert "constant" in flags["country"] and "mostly missing" in flags["promo"]
    assert report.signals[0]["column"] == "refunded" and report.signals[0]["suspicious"]
    pairs = {frozenset((r["a"], r["b"])) for r in report.redundant}
    assert frozenset(("amount", "amount_usd")) in pairs
    assert "Grain" in str(report) and "<table>" in report._repr_html_()


def test_history_features_never_see_same_time_or_future_rows() -> None:
    frame = pd.DataFrame({
        "cust": ["a", "b", "a", "a", "b", "a"],
        "ts": ["2025-01-05", "2025-01-02", "2025-01-01", "2025-01-05", "2025-01-03", "2025-02-20"],
        "amount": [20.0, 5.0, 10.0, 30.0, 7.0, 40.0],
    })
    out, new = history_features(frame, entity="cust", time="ts", windows=("30D",), stats=("sum",))
    assert out["cust_events_30d"].tolist() == [1, 0, 0, 1, 1, 0]
    assert out["amount_sum_30d"].fillna(-1).tolist() == [10, -1, -1, 10, 5, -1]
    assert out["days_since_prev_cust_event"].fillna(-1).tolist() == [4, -1, -1, 4, 1, 46]
    assert list(frame.columns) == ["cust", "ts", "amount"]  # input untouched
    assert {"ts_month", "ts_dayofweek"} <= set(new)


def test_history_features_pass_the_leakage_screen_on_realistic_data() -> None:
    import warnings

    frame = _orders()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a leak warning would fail the test
        out, new = history_features(frame, entity="customer_id", time="order_date",
                                    columns=["amount"], target="churned")
    assert "amount_mean_30d" in new and len(out) == len(frame)
