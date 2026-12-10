"""compare(): schema, drift, unseen categories, cross-set duplicates, label conflicts, adversarial AUC."""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

from studio import compare  # noqa: E402


def _make(rng, n=4000, shift=0.0, extra_city=False):
    return pd.DataFrame({"amount": rng.lognormal(3 + shift, 1, n), "age": rng.integers(18, 80, n),
                         "city": rng.choice(["a", "b", "c"] + (["d"] if extra_city else []), n),
                         "y": (rng.random(n) < 0.2).astype(int)})


def test_similar_sets_are_reported_similar() -> None:
    rng = np.random.default_rng(1)
    report = compare(_make(rng), _make(rng), target="y")
    assert report.verdict == "SIMILAR" and not report.drifted
    assert report.adversarial["auc"] is None or report.adversarial["auc"] < 0.6


def test_shift_unseen_duplicates_schema_and_conflicts_are_found() -> None:
    rng = np.random.default_rng(2)
    ref = _make(rng)
    ref = pd.concat([ref, ref.head(5).assign(y=1 - ref.head(5).y)], ignore_index=True)  # conflicting labels
    cur = pd.concat([_make(rng, shift=0.5, extra_city=True), ref.head(50)], ignore_index=True)
    cur["age"] = cur["age"].astype(str)  # type change
    cur["new_col"] = 1
    report = compare(ref, cur, target="y")
    assert report.verdict == "SHIFTED"
    assert {"amount", "city"} <= set(report.drifted)
    assert report.schema["type_changed"] == ["age"] and report.schema["new_in_current"] == ["new_col"]
    assert report.unseen[0]["column"] == "city" and report.unseen[0]["examples"] == ["d"]
    assert report.duplicates["current_rows_also_in_reference"] >= 50
    assert report.duplicates["reference_conflicting_label_groups"] >= 5
    assert report.adversarial["top_features"][0]["column"] in {"amount", "city"}
    assert "SHIFTED" in str(report) and "<table>" in report._repr_html_()
