"""The README notebook example must keep working end to end (docs are code)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")


def test_readme_notebook_flow_runs_and_makes_sensible_choices() -> None:
    from studio import Encoder, asof_join, check, compare, explore, fit, history_features, split

    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"customer_id": rng.integers(0, 300, n).astype(str),
                       "order_date": (pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")).astype(str),
                       "merchant": rng.choice(["m1", "m2", "m3", "m4"], n), "amount": rng.lognormal(3, 1, n)})
    df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-(np.log(df.amount) - 3))) * 0.4).astype(int)
    credit_scores = pd.DataFrame({"customer_id": rng.integers(0, 300, 600).astype(str),
                                  "as_of": (pd.Timestamp("2024-12-01") + pd.to_timedelta(rng.integers(0, 380, 600), unit="D")).astype(str),
                                  "score": rng.integers(300, 850, 600)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explore(df, target="churned")
        df, new = history_features(df, entity="customer_id", time="order_date", target="churned")
        df = asof_join(df, credit_scores, entity="customer_id", time="order_date", table_time="as_of")
        train, test = split(df, target="churned", group="customer_id")
        shift = compare(train, test, target="churned", group="customer_id")
        enc = Encoder(target="churned", group="customer_id", group_by=["merchant"], values=["amount"])
        train, test = enc.fit_transform(train), enc.transform(test)
        report = check(train, target="churned")
        model = fit(train, target="churned")
        ranking = model.importance(test)
    assert shift.verdict == "SIMILAR"                     # a random grouped split is not drift
    assert shift.adversarial["auc"] < 0.65                 # grouped folds: customers are not memorised
    assert report.entity_column == "customer_id" and report.ok
    assert "order_date_grouped" not in train.columns       # dates are not categories
    assert {"auc", "brier"} <= set(model.scores) and ranking
