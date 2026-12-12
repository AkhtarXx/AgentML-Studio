"""Compare two datasets (train vs test, or last month vs this month) before trusting a model.

    from studio import compare
    compare(train, test, target="churned")

Checks (sources in docs/research_eda_feature_engineering.md, section A):
schema conformance (new / missing columns, type changes), unseen categories, per-feature drift
(normalised Wasserstein for numbers, Jensen-Shannon for categories, threshold 0.1 as in
Evidently; PSI with reference deciles for credit-style reading), exact duplicate rows across the
two sets, conflicting labels for identical features, and adversarial validation (how well a
model tells the sets apart, overall and per feature).
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from libs.harness_core.sota_stats import _grouped_auroc, _mann_whitney_auroc, _quantile_bins

DRIFT_THRESHOLD = 0.1
SMALL_SAMPLE = 1000  # at or below this many values per side, use KS / chi-square (p < 0.05) instead
SAMPLE_ROWS = 50_000


@dataclass
class CompareReport:
    rows: tuple[int, int]
    schema: dict[str, list[str]]
    drift: list[dict[str, Any]]
    unseen: list[dict[str, Any]]
    duplicates: dict[str, Any]
    adversarial: dict[str, Any]
    verdict: str
    notes: list[str] = field(default_factory=list)

    @property
    def drifted(self) -> list[str]:
        return [d["column"] for d in self.drift if d["drifted"]]

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in ("rows", "schema", "drift", "unseen", "duplicates",
                                                    "adversarial", "verdict", "notes")}

    def __str__(self) -> str:
        out = [f"{self.verdict}: {self.rows[0]:,} vs {self.rows[1]:,} rows"]
        out += [f"  - {note}" for note in self.notes]
        if self.drift:
            out.append("Drift (distance >= 0.1 or p-value < 0.05 = drifted):")
            out += [f"  {d['column']:<24} {d['metric']:<12} {d['score']:.3f}  PSI {d['psi'] if d['psi'] is not None else '-'}"
                    f"{'  DRIFTED' if d['drifted'] else ''}" for d in self.drift[:15]]
        return "\n".join(out)

    __repr__ = __str__

    def _repr_html_(self) -> str:
        e = html.escape
        notes = "".join(f"<li>{e(n)}</li>" for n in self.notes)
        rows = "".join(f"<tr><td><code>{e(d['column'])}</code></td><td>{e(d['metric'])}</td><td>{d['score']:.3f}</td>"
                       f"<td>{d['psi'] if d['psi'] is not None else ''}</td><td>{'drifted' if d['drifted'] else ''}</td></tr>"
                       for d in self.drift[:20])
        return (f"<div><b>{e(self.verdict)}</b>: {self.rows[0]:,} vs {self.rows[1]:,} rows<ul>{notes}</ul>"
                f"<table><tr><th>column</th><th>metric</th><th>score</th><th>PSI</th><th></th></tr>{rows}</table></div>")


def _frame(data: Any):
    import pandas as pd

    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if len(frame) > SAMPLE_ROWS:
        frame = frame.iloc[:: -(-len(frame) // SAMPLE_ROWS)]
    return frame


def compare(reference: Any, current: Any, *, target: str | None = None, ignore: list[str] | None = None,
            group: str | None = None, adversarial: bool = True, seed: int = 0) -> CompareReport:
    """``group``: entity column (customer_id). Rows of one entity are not independent, so drift tests
    use one row per entity and the adversarial model uses grouped folds; without it, per-entity
    constant features make two random customer groups look "shifted"."""
    try:
        import pandas as pd
    except ImportError:
        raise ValueError("compare needs pandas: pip install -e '.[notebook]'") from None
    ref, cur = _frame(reference), _frame(current)
    skip = set(ignore or []) | ({target} if target else set()) | ({group} if group else set())
    shared = [c for c in ref.columns if c in cur.columns and c not in skip]
    schema = {"missing_in_current": [c for c in ref.columns if c not in cur.columns],
              "new_in_current": [c for c in cur.columns if c not in ref.columns], "type_changed": [],
              "identifier_like_skipped": []}
    numeric, categorical = [], []
    for column in shared:
        a, b = pd.api.types.is_numeric_dtype(ref[column]), pd.api.types.is_numeric_dtype(cur[column])
        if a and b:
            numeric.append(column)
            continue
        as_time = _as_epoch(ref[column]), _as_epoch(cur[column])
        if as_time[0] is not None and as_time[1] is not None:
            ref, cur = ref.assign(**{column: as_time[0]}), cur.assign(**{column: as_time[1]})
            numeric.append(column)  # dates drift as a time axis, not as 365 categories
        elif a != b:
            schema["type_changed"].append(column)
        elif ref[column].nunique() > 100:
            schema["identifier_like_skipped"].append(column)  # unseen ids / free text are expected
        else:
            categorical.append(column)
    # Rows of one entity are not independent: drift tests see one row per entity.
    one_ref = ref.drop_duplicates(subset=[group]) if group else ref
    one_cur = cur.drop_duplicates(subset=[group]) if group else cur

    drift, unseen = [], []
    for column in numeric:
        x, y = one_ref[column].dropna().to_numpy(float), one_cur[column].dropna().to_numpy(float)
        if len(x) < 2 or len(y) < 2:
            continue
        if min(len(x), len(y)) <= SMALL_SAMPLE:
            # Distances are noisy on small samples; use a test instead (Evidently's rule).
            from scipy.stats import ks_2samp

            p_value = float(ks_2samp(x, y).pvalue)
            drift.append({"column": column, "metric": "ks p-value", "score": round(p_value, 4),
                          "psi": _psi(x, y), "drifted": bool(p_value < 0.05)})
            continue
        score = _wasserstein(x, y) / (np.std(x) or 1.0)
        drift.append({"column": column, "metric": "wasserstein", "score": round(float(score), 4),
                      "psi": _psi(x, y), "drifted": bool(score >= DRIFT_THRESHOLD)})
    for column in categorical:
        x = one_ref[column].astype("string").fillna("__missing__")
        y = one_cur[column].astype("string").fillna("__missing__")
        p, q = x.value_counts(normalize=True), y.value_counts(normalize=True)
        levels = p.index.union(q.index)
        if min(len(x), len(y)) <= SMALL_SAMPLE:
            from scipy.stats import chi2_contingency

            table = np.array([x.value_counts().reindex(levels, fill_value=0).to_numpy(),
                              y.value_counts().reindex(levels, fill_value=0).to_numpy()])
            p_value = float(chi2_contingency(table)[1]) if table.shape[1] > 1 else 1.0
            drift.append({"column": column, "metric": "chi2 p-value", "score": round(p_value, 4), "psi": None,
                          "drifted": bool(p_value < 0.05)})
        else:
            score = _jensen_shannon(p.reindex(levels, fill_value=0).to_numpy(), q.reindex(levels, fill_value=0).to_numpy())
            drift.append({"column": column, "metric": "jensen-shannon", "score": round(score, 4), "psi": None,
                          "drifted": bool(score >= DRIFT_THRESHOLD)})
        new_share = float((~y.isin(set(x))).mean())
        if new_share > 0 and x.nunique() <= 5000:
            unseen.append({"column": column, "share_of_rows": round(new_share, 4),
                           "examples": sorted(set(y) - set(x))[:5]})
    drift.sort(key=lambda d: (not d["drifted"], -d["score"] if "p-value" not in d["metric"] else d["score"]))

    features = [c for c in shared if c not in schema["type_changed"]]  # duplicates: all shared columns
    ref_hash = pd.util.hash_pandas_object(ref[features].astype("string"), index=False)
    cur_hash = pd.util.hash_pandas_object(cur[features].astype("string"), index=False)
    overlap = int(cur_hash.isin(set(ref_hash)).sum())
    duplicates = {"current_rows_also_in_reference": overlap, "share": round(overlap / max(1, len(cur)), 4)}
    if target and target in ref.columns:
        labels = ref.assign(_h=ref_hash.to_numpy()).groupby("_h")[target].nunique()
        duplicates["reference_conflicting_label_groups"] = int((labels > 1).sum())

    adv = _adversarial(ref, cur, numeric, categorical, seed, group,
                       schema["identifier_like_skipped"]) if adversarial else {}
    notes = []
    if schema["missing_in_current"] or schema["new_in_current"] or schema["type_changed"]:
        notes.append("schema differs: " + str({k: v for k, v in schema.items() if v and k != "identifier_like_skipped"}))
    if drifted := [d["column"] for d in drift if d["drifted"]]:
        notes.append(f"{len(drifted)} feature(s) drifted: {', '.join(drifted[:8])}")
    for item in unseen[:5]:
        notes.append(f"{item['column']}: {item['share_of_rows']:.1%} of rows have values never seen before")
    if overlap:
        notes.append(f"{overlap} row(s) appear in both sets: test scores will be optimistic")
    if duplicates.get("reference_conflicting_label_groups"):
        notes.append(f"{duplicates['reference_conflicting_label_groups']} identical feature rows carry different labels")
    if adversarial and adv.get("note"):
        # Fix wave 5 (KC10 Part 2): the adversarial screen must never degrade
        # silently — AUC=None with no note is indistinguishable from "ran and
        # found nothing", which is exactly how the >100-distinct typing bug
        # hid (the DOI run reported `adversarial: unavailable`, no note).
        notes.append(f"adversarial validation unavailable: {adv['note']}")
    if adv.get("auc") is not None and adv["auc"] >= 0.7:
        notes.append(f"a model separates the sets with AUC {adv['auc']:.2f}; most separating: "
                     + ", ".join(f["column"] for f in adv["top_features"][:3]))
    shifted = bool(drifted) or (adv.get("auc") or 0.5) >= 0.7 or bool(schema["type_changed"])
    verdict = "SHIFTED" if shifted else ("CHECK" if notes else "SIMILAR")
    return CompareReport(rows=(len(reference), len(current)), schema=schema, drift=drift, unseen=unseen,
                         duplicates=duplicates, adversarial=adv, verdict=verdict, notes=notes)


def _wasserstein(x: Any, y: Any) -> float:
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(x, y))


def _jensen_shannon(p: Any, q: Any) -> float:
    from scipy.spatial.distance import jensenshannon

    value = float(jensenshannon(p, q, base=2))
    return 0.0 if math.isnan(value) else value


def _psi(x: Any, y: Any, bins: int = 10) -> float | None:
    """Population stability index with reference-decile bins and 0.5-count smoothing."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) + 0.5
    b = np.bincount(np.searchsorted(edges, y, side="right"), minlength=len(edges) + 1) + 0.5
    a, b = a / a.sum(), b / b.sum()
    return round(float(np.sum((b - a) * np.log(b / a))), 4)


def _adversarial(ref: Any, cur: Any, numeric: list[str], categorical: list[str], seed: int,
                 group: str | None = None, identifier_like: list[str] | None = None) -> dict[str, Any]:
    """How well a model tells reference from current rows (0.5 = indistinguishable).

    Fix wave 5 (KC10 Part 2 — the adversarial typing bug, the campaign's
    widest-impact finding): the lake hands ``compare()`` STRING-typed rows for
    anonymous continuous data (Otto/DOI-style), so every >100-distinct float
    column is classified ``identifier_like_skipped`` by the shared
    classification loop and the screen used to receive an empty feature set:
    all 300 DOI columns dropped -> empty matrix -> AUC=None with NO note,
    while the float-typed rows of the same data compute AUC 0.4736 (Otto
    dodged it only because its count features have <= 100 distinct values —
    itself a typing artifact). A column whose values are numeric-parseable is
    a numeric FEATURE here, not an identifier: the identifier-skipped columns
    are re-parsed (>= 90% of non-null values must parse, the same bar
    ``_as_epoch`` uses) and the recovered columns join the matrix. When the
    screen still degrades to unavailable/too-few-columns it now EMITS A NOTE
    — never silent.
    """
    import pandas as pd

    origin = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    both = pd.concat([ref, cur], ignore_index=True)
    # Numeric feature values by column: natively-typed columns plus the
    # numeric-parseable recoveries from the identifier-like skip list
    # (the KC10 Part 2 typing fix — see the docstring).
    numeric_values: dict[str, Any] = {column: both[column] for column in numeric}
    for column in identifier_like or []:
        values = both[column]
        non_null = int(values.notna().sum())
        if non_null < 2:
            continue
        coerced = pd.to_numeric(values, errors="coerce")
        if float(coerced.notna().sum()) >= 0.9 * non_null:
            numeric_values[column] = coerced
    per_feature = []
    for column, values in numeric_values.items():
        mask = values.notna().to_numpy()
        if mask.sum() < 50:
            continue
        ys = origin[mask].tolist()
        xs = values[mask].astype(float).tolist()
        score = max(abs((_mann_whitney_auroc(xs, ys) or 0.5) - 0.5),
                    abs((_grouped_auroc(_quantile_bins(xs), ys) or 0.5) - 0.5)) + 0.5
        per_feature.append({"column": column, "auc": round(float(score), 4)})
    for column in categorical:
        values = both[column]
        mask = values.notna().to_numpy()
        if mask.sum() < 50:
            continue
        ys = origin[mask].tolist()
        keys = values[mask].astype(str).tolist()
        if len(set(keys)) > 200:
            continue
        score = _grouped_auroc(keys, ys) or 0.5
        per_feature.append({"column": column, "auc": round(float(score), 4)})
    per_feature.sort(key=lambda f: -f["auc"])
    result: dict[str, Any] = {"auc": None, "top_features": per_feature[:10]}
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
    except ImportError:
        result["note"] = "install scikit-learn for the multivariate adversarial AUC"
        return result
    matrix = pd.DataFrame({c: values.astype(float) for c, values in numeric_values.items()})
    for column in categorical:
        matrix[column] = both[column].astype("category").cat.codes.replace(-1, np.nan).astype(float)
    if matrix.shape[1] == 0:
        # Fix wave 5 (KC10 Part 2): never degrade silently — AUC=None with no
        # note reads as "validated, nothing found", which is exactly how the
        # typing bug hid. An empty matrix means the screen did not run.
        skipped = len(identifier_like or [])
        detail = (
            f"{skipped} identifier-like column(s) skipped, none numeric-parseable"
            if skipped
            else "no shared feature columns survived classification"
        )
        result["note"] = f"no usable feature columns for the multivariate model ({detail})"
        return result
    model = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    if group is not None:
        from sklearn.model_selection import GroupKFold

        groups = both[group].astype(str).to_numpy()
        proba = cross_val_predict(model, matrix, origin, cv=GroupKFold(n_splits=5), groups=groups,
                                  method="predict_proba")[:, 1]
    else:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        proba = cross_val_predict(model, matrix, origin, cv=folds, method="predict_proba")[:, 1]
    result["auc"] = round(float(roc_auc_score(origin, proba)), 4)
    return result


def _as_epoch(series: Any) -> Any:
    """Seconds since epoch when >= 90% of non-null text values parse as dates, else None."""
    import pandas as pd

    values = series.dropna()
    if values.empty or pd.api.types.is_numeric_dtype(series):
        return None
    sample = values.astype(str).head(500)
    if not sample.str.contains(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}", regex=True).mean() >= 0.9:
        return None
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    if parsed.notna().sum() < 0.9 * len(values):
        return None
    return (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
