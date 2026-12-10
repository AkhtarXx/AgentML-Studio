"""Understand a dataset before modelling it: grain, keys, time span, column health, target links.

    from studio import explore
    explore(df, target="churned")      # rich summary in Jupyter, plain text elsewhere

Everything is computed from the data (values, not column names) on an evenly spaced
sample of at most ``SAMPLE_ROWS`` rows; the summary says when it sampled.
"""

from __future__ import annotations

import html
import math
import statistics
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from libs.harness_core.profiler import parse_dirty_numeric, profile_tabular_data
from libs.harness_core.training_split import normalize_timestamp
from libs.harness_core.sota_stats import _grouped_auroc, _mann_whitney_auroc, _quantile_bins

SAMPLE_ROWS = 50_000
_NULLS = {"", "na", "n/a", "null", "none", "nan", "?", "-"}


def _is_null(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or (
        isinstance(value, str) and value.strip().lower() in _NULLS)


@dataclass
class ExploreReport:
    rows: int
    analysed_rows: int
    target: str | None
    grain: str
    primary_key: list[str] | None
    entity: dict[str, Any] | None
    time: dict[str, Any] | None
    columns: list[dict[str, Any]]
    target_summary: dict[str, Any] | None
    signals: list[dict[str, Any]]
    redundant: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)
    missingness: dict[str, Any] = field(default_factory=dict)
    over_time: list[dict[str, Any]] = field(default_factory=list)
    conflicting_labels: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in (
            "rows", "analysed_rows", "target", "grain", "primary_key", "entity", "time", "columns",
            "target_summary", "signals", "redundant", "notes", "missingness", "over_time",
            "conflicting_labels")}

    def __str__(self) -> str:
        sampled = f" (explored {self.analysed_rows:,})" if self.analysed_rows < self.rows else ""
        out = [f"{self.rows:,} rows x {len(self.columns)} columns{sampled}", f"Grain: {self.grain}"]
        if self.time:
            out.append(f"Time: {self.time['column']} from {self.time['min']} to {self.time['max']}"
                       f" ({self.time['days']} days)")
        if self.target_summary:
            out.append(f"Target: {self.target_summary['description']}")
        if self.notes:
            out.append("Look at:")
            out += [f"  - {note}" for note in self.notes]
        if self.signals:
            out.append("Strongest links to the target (alone):")
            out += [f"  {s['column']:<24} {s['strength']:.3f}  {s['kind']}{'  <- too strong: leak?' if s['suspicious'] else ''}"
                    for s in self.signals[:10]]
        if self.redundant:
            out.append("Redundant pairs: " + "; ".join(f"{r['a']} ~ {r['b']} ({r['how']})" for r in self.redundant[:6]))
        out.append("Columns:")
        for c in self.columns:
            extra = ", ".join(c["flags"])
            stats = (f"min {c['min']:g} / median {c['median']:g} / max {c['max']:g}" if c.get("median") is not None
                     else "top " + ", ".join(f"{v} ({n})" for v, n in c.get("top", [])[:3]))
            out.append(f"  {c['name']:<24} {c['kind']:<11} {c['missing_pct']:5.1f}% missing  "
                       f"{c['distinct']:>7,} distinct  {stats}{'  [' + extra + ']' if extra else ''}")
        return "\n".join(out)

    __repr__ = __str__

    def _repr_html_(self) -> str:
        e = html.escape
        rows = "".join(
            f"<tr><td><code>{e(c['name'])}</code></td><td>{e(c['kind'])}</td><td>{c['missing_pct']:.1f}%</td>"
            f"<td>{c['distinct']:,}</td><td>{e(', '.join(c['flags']))}</td></tr>" for c in self.columns)
        signals = "".join(
            f"<tr><td><code>{e(s['column'])}</code></td><td>{s['strength']:.3f}</td><td>{e(s['kind'])}</td>"
            f"<td>{'leak?' if s['suspicious'] else ''}</td></tr>" for s in self.signals[:12])
        notes = "".join(f"<li>{e(n)}</li>" for n in self.notes)
        return (f"<div><p><b>{self.rows:,} rows</b> x {len(self.columns)} columns. <b>Grain</b>: {e(self.grain)}</p>"
                + (f"<p><b>Target</b>: {e(self.target_summary['description'])}</p>" if self.target_summary else "")
                + (f"<p><b>Look at</b></p><ul>{notes}</ul>" if notes else "")
                + (f"<p><b>Links to target</b></p><table><tr><th>column</th><th>strength</th><th>kind</th><th></th>"
                   f"</tr>{signals}</table>" if signals else "")
                + f"<p><b>Columns</b></p><table><tr><th>column</th><th>kind</th><th>missing</th><th>distinct</th>"
                  f"<th>flags</th></tr>{rows}</table></div>")


def explore(data: Any, target: str | None = None, *, sample_rows: int = SAMPLE_ROWS) -> ExploreReport:
    from studio.notebook import _records

    rows, total = _records(data, sample_rows)
    if not rows:
        raise ValueError("no rows to explore")
    names = list(rows[0].keys())
    if target is not None and target not in names:
        raise ValueError(f"target {target!r} is not a column")
    profile = {c.name: c for c in profile_tabular_data("data", rows, metadata={"target_column": target} if target else None).columns}
    n = len(rows)

    columns, numeric, text = [], {}, {}
    for name in names:
        raw = [row.get(name) for row in rows]
        present = [v for v in raw if not _is_null(v)]
        values = [str(v).strip() for v in present]
        counts: dict[str, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        parsed = [parse_dirty_numeric(v) for v in present]
        is_numeric = bool(present) and sum(p is not None for p in parsed) >= 0.95 * len(present)
        info: dict[str, Any] = {"name": name, "missing_pct": round(100 * (n - len(present)) / n, 2),
                                "distinct": len(counts), "flags": []}
        dtype = getattr(profile.get(name), "dtype", "")
        if is_numeric and dtype != "identifier":
            nums = sorted(p for p in parsed if p is not None and math.isfinite(p))
            numeric[name] = {i: p for i, p in enumerate(parse_dirty_numeric(v) if not _is_null(v) else None for v in raw) if p is not None}
            info.update(kind="numeric", min=nums[0], median=statistics.median(nums), max=nums[-1])
            texts = [v for v in present[:500] if isinstance(v, str)]
            if texts and any(not _plain_number(v) for v in texts):
                info["flags"].append("numbers stored as text (e.g. currency, commas)")
            q1, q3 = nums[len(nums) // 4], nums[(3 * len(nums)) // 4]
            spread = q3 - q1
            outliers = sum(1 for x in nums if spread and (x < q1 - 3 * spread or x > q3 + 3 * spread))
            if outliers:
                info["flags"].append(f"{outliers} extreme outliers")
        else:
            kind = "time" if dtype == "datetime" else ("identifier" if dtype == "identifier" else "categorical")
            info.update(kind=kind, top=sorted(counts.items(), key=lambda kv: -kv[1])[:5])
            if kind == "categorical":
                text[name] = {i: str(v).strip() for i, v in enumerate(raw) if not _is_null(v)}
        if info["kind"] == "categorical" and values:
            parsed_share = sum(p is not None for p in parsed) / len(present)
            if 0.9 <= parsed_share < 1.0 or (parsed_share == 1.0 and any(not str(v).replace(".", "", 1).lstrip("-").isdigit() for v in values[:200])):
                info["flags"].append(f"numbers stored as text ({parsed_share:.0%} parse)")
            if len(counts) >= 2:
                shares = [v / len(values) for v in counts.values()]
                entropy = -sum(q * math.log2(q) for q in shares if q > 0)
                imbalance = 1 - entropy / math.log2(len(counts))
                info["imbalance"] = round(imbalance, 3)
                if imbalance > 0.5:  # ydata-profiling's alert level
                    info["flags"].append(f"imbalanced ({imbalance:.2f})")
        top_share = max(counts.values()) / len(values) if values else 1.0
        if len(counts) <= 1:
            info["flags"].append("constant")
        elif top_share >= 0.99:
            info["flags"].append(f"near-constant ({top_share:.1%} one value)")
        if info["missing_pct"] >= 50:
            info["flags"].append("mostly missing")
        if info["kind"] == "categorical" and len(counts) > 0.5 * len(values) and len(counts) > 50:
            info["flags"].append("high cardinality")
        hidden = sum(1 for v in raw if isinstance(v, str) and v.strip().lower() in _NULLS - {""})
        if hidden:
            info["flags"].append(f"{hidden} null-like strings ('NA', '?', ...)")
        columns.append(info)

    by_name = {c["name"]: c for c in columns}
    key = _primary_key(rows, names, n)
    entity = _entity(by_name, profile, n, key)
    time_info = _time_span(rows, by_name)
    grain = _grain(key, entity, time_info, n)
    if n < total:
        grain += f" (counts from an even sample of {n:,} rows)"
    target_summary, signals = _target_links(rows, target, numeric, text, names) if target else (None, [])
    redundant = _redundant(numeric, text, n)

    missingness = _missingness(rows, names, target)
    over_time = _over_time(rows, time_info, numeric) if time_info else []
    conflicts = _conflicting_labels(rows, names, target) if target else 0

    notes = []
    for combo in missingness.get("co_missing", [])[:2]:
        notes.append(f"{' + '.join(combo['columns'])} go missing together in {combo['rows']:,} rows: "
                     "likely one upstream source or join")
    for column, auc in missingness.get("predicts_target", {}).items():
        notes.append(f"whether {column} is missing predicts the target (AUROC {auc:.2f}): "
                     "missing-not-at-random; keep a missing flag and check it is not a leak")
    for period in over_time:
        notes.append(f"{period['period']}: {period['what']} jumps ({period['detail']}) - outage, backfill or logging change?")
    if conflicts:
        notes.append(f"{conflicts} groups of identical feature rows carry different labels: label noise or missing features")
    for c in columns:
        if "constant" in c["flags"] or any(f.startswith("near-constant") for f in c["flags"]):
            notes.append(f"{c['name']} barely varies: it carries almost no information")
        if any(f.startswith("numbers stored as text") for f in c["flags"]):
            notes.append(f"{c['name']} holds numbers as text: parse it (parse_dirty_numeric) before using it")
        if "mostly missing" in c["flags"]:
            notes.append(f"{c['name']} is {c['missing_pct']:.0f}% missing: decide drop vs a missing-indicator")
    if entity:
        notes.append(f"{entity['column']} repeats (~{entity['rows_per_entity']:.1f} rows each): split and build "
                     f"history features per {entity['column']}")
    for s in signals:
        if s["suspicious"]:
            notes.append(f"{s['column']} alone predicts the target almost perfectly: check it exists at prediction time")
    if target_summary and target_summary.get("minority_share", 1) < 0.05:
        notes.append(f"target is rare ({target_summary['minority_share']:.1%}): use AUC/PR-AUC, not accuracy")
    return ExploreReport(rows=total, analysed_rows=n, target=target, grain=grain, primary_key=key,
                         entity=entity, time=time_info, columns=columns, target_summary=target_summary,
                         signals=signals, redundant=redundant, notes=notes, missingness=missingness,
                         over_time=over_time, conflicting_labels=conflicts)


def _primary_key(rows, names, n) -> list[str] | None:
    def unique(cols):
        return len({tuple(str(r.get(c)) for c in cols) for r in rows}) == n
    singles = [c for c in names if unique([c])]
    if singles:
        return [singles[0]]
    for pair in combinations(names[:30], 2):
        if unique(list(pair)):
            return list(pair)
    return None


def _entity(by_name, profile, n, key) -> dict[str, Any] | None:
    best = None
    for name, info in by_name.items():
        tag = getattr(profile.get(name), "dtype", "") == "identifier" or "identifier" in getattr(profile.get(name), "semantic_tags", [])
        # An entity has many distinct values that still repeat (customers); a code with a
        # handful of values (region_code) is a category, not an entity.
        if not tag or (key and key == [name]) or not 20 <= info["distinct"] < n:
            continue
        if best is None or info["distinct"] > best["entities"]:
            best = {"column": name, "entities": info["distinct"], "rows_per_entity": round(n / info["distinct"], 2)}
    return best


def _time_span(rows, by_name) -> dict[str, Any] | None:
    for name, info in by_name.items():
        if info["kind"] != "time":
            continue
        stamps = sorted(t for r in rows if (t := normalize_timestamp(r.get(name))) is not None)
        if stamps:
            return {"column": name, "min": stamps[0].isoformat(), "max": stamps[-1].isoformat(),
                    "days": (stamps[-1] - stamps[0]).days}
    return None


def _grain(key, entity, time_info, n) -> str:
    if key and len(key) == 1:
        base = f"one row per {key[0]} (unique)"
    elif key:
        base = f"one row per ({', '.join(key)})"
    else:
        base = "no unique key found: duplicates or event rows"
    if entity:
        base += f"; {entity['entities']:,} distinct {entity['column']} values"
    if time_info:
        base += f"; dated by {time_info['column']}"
    return base


def _target_links(rows, target, numeric, text, names):
    raw = [rows[i].get(target) for i in range(len(rows))]
    labels = {str(v).strip() for v in raw if not _is_null(v)}
    signals = []
    if len(labels) == 2:
        positive = sorted(labels)[-1]
        ys = {i: 1.0 if str(v).strip() == positive else 0.0 for i, v in enumerate(raw) if not _is_null(v)}
        share = sum(ys.values()) / len(ys)
        summary = {"description": f"binary, {share:.1%} are {positive!r}", "kind": "binary",
                   "minority_share": min(share, 1 - share)}
        for name in names:
            if name == target:
                continue
            source = numeric.get(name) or text.get(name)
            if not source:
                continue
            idx = [i for i in ys if i in source]
            if len(idx) < 50:
                continue
            y = [ys[i] for i in idx]
            if name in numeric:
                xs = [source[i] for i in idx]
                rank = _mann_whitney_auroc(xs, y) or 0.5
                grouped = _grouped_auroc(_quantile_bins(xs), y) or 0.5
                strength, kind = max(abs(rank - 0.5), abs(grouped - 0.5)) + 0.5, "numeric (AUROC)"
            else:
                if len(set(source[i] for i in idx)) > 50:
                    continue
                grouped = _grouped_auroc([source[i] for i in idx], y)
                if grouped is None:
                    continue
                strength, kind = grouped, "category (AUROC of level rates)"
            signals.append({"column": name, "strength": round(strength, 4), "kind": kind, "suspicious": strength > 0.95})
    else:
        ys = {i: v for i, v in ((i, parse_dirty_numeric(v)) for i, v in enumerate(raw)) if v is not None}
        if not ys:
            return {"description": f"{len(labels)} classes", "kind": "multiclass"}, []
        values = sorted(ys.values())
        summary = {"description": f"numeric, median {statistics.median(values):g}, range {values[0]:g}..{values[-1]:g}",
                   "kind": "numeric"}
        for name, source in numeric.items():
            if name == target:
                continue
            idx = [i for i in ys if i in source]
            if len(idx) < 50:
                continue
            rho = _spearman([source[i] for i in idx], [ys[i] for i in idx])
            if rho is not None:
                signals.append({"column": name, "strength": round(abs(rho), 4), "kind": "numeric (|Spearman|)",
                                "suspicious": abs(rho) > 0.98})
    signals.sort(key=lambda s: -s["strength"])
    return summary, signals


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def _spearman(xs, ys) -> float | None:
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return cov / var if var else None


def _redundant(numeric, text, n) -> list[dict[str, Any]]:
    found = []
    names = list(numeric)[:40]
    for a, b in combinations(names, 2):
        idx = [i for i in numeric[a] if i in numeric[b]]
        if len(idx) < 50:
            continue
        rho = _spearman([numeric[a][i] for i in idx], [numeric[b][i] for i in idx])
        if rho is not None and abs(rho) >= 0.98:
            found.append({"a": a, "b": b, "how": f"rank correlation {rho:.3f}"})
    texts = list(text)[:40]
    for a, b in combinations(texts, 2):
        pairs = {(text[a].get(i), text[b].get(i)) for i in range(n)}
        if len({p[0] for p in pairs}) == len(pairs) == len({p[1] for p in pairs}):
            found.append({"a": a, "b": b, "how": "one-to-one mapping (same information)"})
    return found


def _missingness(rows, names, target) -> dict[str, Any]:
    """Columns that go missing together, and missing-indicators that predict the target (MNAR)."""
    n = len(rows)
    holes = {c: [i for i, r in enumerate(rows) if _is_null(r.get(c))] for c in names if c != target}
    holes = {c: set(v) for c, v in holes.items() if 0.01 * n <= len(v) <= 0.99 * n}
    co = []
    for a, b in combinations(sorted(holes), 2):
        both = len(holes[a] & holes[b])
        union = len(holes[a] | holes[b])
        if union and both / union >= 0.9:
            co.append({"columns": [a, b], "rows": both})
    co.sort(key=lambda x: -x["rows"])
    predicts = {}
    if target:
        labels = [rows[i].get(target) for i in range(n)]
        present = {str(v).strip() for v in labels if not _is_null(v)}
        if len(present) == 2:
            positive = sorted(present)[-1]
            idx = [i for i, v in enumerate(labels) if not _is_null(v)]
            ys = [1.0 if str(labels[i]).strip() == positive else 0.0 for i in idx]
            for column, missing in holes.items():
                auc = _grouped_auroc([i in missing for i in idx], ys)
                if auc is not None and auc >= 0.6:
                    predicts[column] = round(auc, 3)
    return {"co_missing": co, "predicts_target": predicts}


def _over_time(rows, time_info, numeric) -> list[dict[str, Any]]:
    """Per-month row counts and numeric means; flag months beyond 3 sigma of the others (Deequ-style)."""
    column = time_info["column"]
    months: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        stamp = normalize_timestamp(row.get(column))
        if stamp is not None:
            months.setdefault(stamp.strftime("%Y-%m"), []).append(i)
    if len(months) < 6:
        return []
    found = []
    ordered = sorted(months)

    def outliers(series: dict[str, float], what: str, unit: str) -> None:
        for period in ordered[1:-1]:  # first/last months are often partial
            others = [series[p] for p in ordered[1:-1] if p != period and p in series]
            if len(others) < 4 or period not in series:
                continue
            mean, sd = statistics.fmean(others), statistics.pstdev(others)
            # 3 sigma, but never tighter than 10% of the mean (flat series have sigma ~ 0).
            if abs(series[period] - mean) > max(3 * sd, 0.1 * abs(mean)):
                found.append({"period": period, "what": what,
                              "detail": f"{series[period]:.4g}{unit} vs typical {mean:.4g}{unit}"})

    outliers({p: float(len(ix)) for p, ix in months.items()}, "row count", " rows")
    for name in list(numeric)[:20]:
        means = {p: statistics.fmean(v) for p, ix in months.items()
                 if (v := [numeric[name][i] for i in ix if i in numeric[name]])}
        outliers(means, f"mean of {name}", "")
    return found[:10]


def _conflicting_labels(rows, names, target) -> int:
    groups: dict[tuple, set] = {}
    features = [c for c in names if c != target]
    for row in rows:
        label = row.get(target)
        if _is_null(label):
            continue
        groups.setdefault(tuple(str(row.get(c)) for c in features), set()).add(str(label))
    return sum(1 for labels in groups.values() if len(labels) > 1)


def _plain_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False
