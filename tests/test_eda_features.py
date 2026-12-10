"""explore() and point-in-time history_features()."""

from __future__ import annotations

import random

import numpy as np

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


def test_explore_research_checks_missingness_time_text_imbalance_conflicts() -> None:
    rng = random.Random(9)
    rows = []
    for i in range(12000):
        month = 1 + i % 12
        if month == 6 and rng.random() < 0.6:
            continue  # an outage month: far fewer rows
        y = int(rng.random() < 0.25)
        joined = rng.random() < 0.2
        rows.append({
            "id": i, "ts": f"2025-{month:02d}-{1 + i % 27:02d}",
            "bureau_score": None if joined else rng.randint(300, 850),
            "bureau_age": None if joined else rng.randint(1, 30),          # co-missing with bureau_score
            "phone": None if (y and rng.random() < 0.6) else "x",          # missing predicts the target
            "price_txt": f"${rng.randint(1, 900):,}",                      # numbers stored as text
            "tier": "gold" if rng.random() < 0.97 else rng.choice(["silver", "bronze"]),  # imbalanced
            "y": y,
        })
    rows += [{**rows[0], "y": 1 - rows[0]["y"]}] * 2  # identical features, different label
    report = explore(pd.DataFrame(rows), target="y")
    combos = [set(c["columns"]) for c in report.missingness["co_missing"]]
    assert {"bureau_score", "bureau_age"} in combos
    assert "phone" in report.missingness["predicts_target"]
    assert any(p["period"] == "2025-06" and p["what"] == "row count" for p in report.over_time)
    flags = {c["name"]: c["flags"] for c in report.columns}
    assert any(f.startswith("numbers stored as text") for f in flags["price_txt"])
    assert any(f.startswith("imbalanced") for f in flags["tier"])
    assert report.conflicting_labels >= 1


def test_trend_recency_and_asof_join_are_point_in_time() -> None:
    from studio import asof_join

    frame = pd.DataFrame({"cust": ["a", "b", "a", "a", "b", "a"],
                          "ts": ["2025-01-05", "2025-01-02", "2025-01-01", "2025-01-05", "2025-01-03", "2025-02-20"],
                          "amount": [20.0, 5.0, 10.0, 30.0, 7.0, 40.0]})
    out, _ = history_features(frame, "cust", "ts", windows=("60D",), stats=("slope",), date_parts=False)
    assert out["cust_events_to_date"].tolist() == [1, 0, 0, 1, 1, 3]
    assert out["days_since_first_cust_event"].fillna(-1).tolist() == [4, -1, -1, 4, 1, 50]
    assert out["amount_slope_60d"].iloc[5] == pytest.approx(3.75)
    scores = pd.DataFrame({"cust": ["a", "a", "b"], "as_of": ["2024-12-31", "2025-01-05", "2025-01-01"],
                           "score": [600, 650, 700]})
    joined = asof_join(frame, scores, entity="cust", time="ts", table_time="as_of")
    assert joined["score"].tolist() == [600, 700, 600, 600, 700, 650]  # same-day 650 is not yet known
    assert list(joined.index) == list(frame.index)
    aged = asof_join(frame, scores, entity="cust", time="ts", table_time="as_of", max_age="30D")
    assert np.isnan(aged["score"].iloc[5])  # 650 is 46 days old on 2025-02-20


def test_permutation_importance_ranks_the_real_signal_first() -> None:
    from studio import fit, split

    rng = np.random.default_rng(3)
    n = 4000
    frame = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    frame["y"] = (frame.signal + 1.0 * rng.normal(size=n) > 0).astype(int)
    train, test = split(frame, "y")
    model = fit(train, "y", features=["signal", "noise"])
    ranking = model.importance(test)
    assert ranking[0]["feature"] == "signal" and ranking[0]["importance"] > 0.1
    assert abs(next(r for r in ranking if r["feature"] == "noise")["importance"]) < 0.02


def test_fast_importance_equals_row_level_importance() -> None:
    from studio import fit, split
    from studio import notebook

    rng = np.random.default_rng(4)
    n = 1500
    frame = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n),
                          "kind": rng.choice(["a", "b", "c"], n)})
    frame["y"] = (frame.signal + (frame.kind == "a") + rng.normal(size=n) > 0.5).astype(int)
    train, test = split(frame, "y")
    model = fit(train, "y", features=["signal", "noise", "kind"])
    fast = model.importance(test, n_repeats=3, seed=1)
    original = notebook._feature_blocks
    try:
        notebook._feature_blocks = lambda report: None
        slow = model.importance(test, n_repeats=3, seed=1)
    finally:
        notebook._feature_blocks = original
    assert [r["feature"] for r in fast] == [r["feature"] for r in slow]
    for a, b in zip(fast, slow):
        assert a["importance"] == pytest.approx(b["importance"], abs=1e-9)
