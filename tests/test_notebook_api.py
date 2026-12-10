"""Notebook API (check/split) and the CI `check` gate."""

from __future__ import annotations

import random

import pytest

pd = pytest.importorskip("pandas")

from studio import check, cli, split  # noqa: E402


def _frame(n: int = 3000) -> "pd.DataFrame":
    rng = random.Random(4)
    rows = []
    for _ in range(n):
        y = int(rng.random() < 0.3)
        rows.append({"customer_id": str(rng.randint(1, 600)), "fico": rng.randint(500, 850), "dti": rng.random(),
                     "zone": rng.choice(["n1", "n2"]) if y else rng.choice(["s1", "s2", "s3"]),
                     "sex": rng.choice("MF"), "recovery_amount": rng.random() * 900 if y else 0.0, "defaulted": y})
    return pd.DataFrame(rows)


def test_check_returns_safe_features_matching_training_rules() -> None:
    report = check(_frame(), target="defaulted")
    assert not report.ok
    assert {"recovery_amount", "sex", "zone"} <= set(report.blocked)
    assert report.safe_features == ["fico", "dti"]
    assert report.entity_column == "customer_id" and "customer_id" in report.split_advice
    assert "Safe features" in str(report) and "<table>" in report._repr_html_()
    with pytest.raises(ValueError, match="recovery_amount"):
        report.raise_for_blockers()
    assert check(_frame()[["fico", "dti", "defaulted"]], target="defaulted").ok


def test_split_keeps_entities_on_one_side_and_warns_when_ungrouped() -> None:
    frame = _frame()
    train, test = split(frame, "defaulted", group="customer_id")
    assert set(train.customer_id).isdisjoint(test.customer_id) and len(train) + len(test) == len(frame)
    with pytest.warns(UserWarning, match="customer_id"):
        split(frame, "defaulted")


def test_check_rejects_unknown_target_and_bad_input() -> None:
    with pytest.raises(ValueError, match="not a column"):
        check(_frame(), target="nope")
    with pytest.raises(TypeError):
        check(42)


def test_cli_check_exit_codes(tmp_path, capsys) -> None:
    leaky, clean = tmp_path / "leaky.csv", tmp_path / "clean.csv"
    frame = _frame()
    frame.to_csv(leaky, index=False)
    frame[["fico", "dti", "defaulted"]].to_csv(clean, index=False)
    assert cli.main(["check", "--file", str(leaky), "--target", "defaulted"]) == 2
    assert "BLOCKED" in capsys.readouterr().out
    assert cli.main(["check", "--file", str(clean), "--target", "defaulted"]) == 0


def test_fit_predict_save_load_and_cli_predict(tmp_path, capsys) -> None:
    from studio import TrainedModel, fit

    frame = _frame()
    model = fit(frame, "defaulted")  # check() picks the features and the entity column to group by
    assert set(model.features) == {"fico", "dti"} and {"auc", "brier"} <= set(model.scores)
    new = frame.drop(columns=["defaulted"]).head(5)
    path = model.save(tmp_path / "model.json")
    assert TrainedModel.load(path).predict(new).round(6).tolist() == model.predict(new).round(6).tolist()
    new.to_csv(tmp_path / "new.csv", index=False)
    assert cli.main(["predict", "--model", str(path), "--file", str(tmp_path / "new.csv"),
                     "--output", str(tmp_path / "out.csv"), "--keep", "customer_id"]) == 0
    out = pd.read_csv(tmp_path / "out.csv")
    assert list(out.columns) == ["customer_id", "predicted_defaulted"] and len(out) == 5


def test_mlflow_logging_records_scores_and_guardrails(tmp_path, monkeypatch) -> None:
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    from studio import fit

    logged = {}

    @contextmanager
    def start_run(run_name=None):
        yield SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    fake = SimpleNamespace(start_run=start_run, set_tags=lambda t: logged.update(tags=t),
                           log_params=lambda p: logged.update(params=p),
                           log_metrics=lambda m: logged.update(metrics=m),
                           log_dict=lambda d, name: logged.update(artifact=(name, d)))
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    frame = _frame()[["fico", "dti", "defaulted"]]
    assert fit(frame, "defaulted").log_mlflow() == "run-1"
    assert "test_auc" in logged["metrics"] and logged["params"]["features"] == "fico,dti"
    assert logged["artifact"][0] == "agentml_model.json"
