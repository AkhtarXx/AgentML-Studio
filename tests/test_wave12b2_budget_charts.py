"""Wave-12 B2 tests (agent: w12b2-budget-charts) — the budget-honest default
+ the chart wiring (Panel-3 blockers #3/#7/#8).

Fix 1 (blocker #7 — budget default honesty):
* the fixed 10s default is retired: ``budget_seconds`` defaults to ``None``
  and ``train_baseline`` resolves it to the deterministic row-scaled ladder
  (``default_budget_seconds``), disclosed as the first warnings item and
  recorded in the config dump — KC3 measured the fixed 10 starving the pool
  so the naive constant won at AUC 0.500 with zero headline warnings;
* EXPLICIT budgets are honored exactly as before (the byte-identity pin:
  an explicit-600 run and a defaulted 600-ladder run agree on every score
  and differ ONLY by the ladder disclosure);
* ANY refit capacity downgrade becomes the report's FIRST block
  (``capacity_notice`` — "CAPACITY NOTICE: ...") in addition to the existing
  warnings: KC12b measured the silent 20/15 cell-tier cost at −0.036 AUC on
  the Criteo 1M/2M rungs. Full-capacity runs (including the time-headroom
  KEEP — fix 8's success) carry no notice: byte-identical reports.

Fix 2 (blocker #3 — charts wired in): the profile dashboard auto-emits as a
per-version HTML sidecar at save/run-card time (deterministic filename,
sha256 recorded on the card, regeneration byte-identical) and every harness
finding's affected_columns carry chart links on the card.

Fix 3 (blockers #2/#8 — the three kinds on the sample/aggregate path):
feature_vs_target (the sentinel spike the analyst caught live), compare
(the v1/v2 −1→null overlay), agg_time_series (monthly mean+count, never raw
rows) — all on the bounded ≤50k strided analysis sample (KC12b: get_rows
materializing 45.8M rows was the ~178GB wall), all disclosure-suppressed
like the existing kinds.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

import studio.trainer as trainer_module
from libs.harness_core.training_split import build_split_manifest
from studio import run_card
from studio.charts import (
    CHART_KINDS,
    CHART_SAMPLE_ROWS,
    ascii_preview,
    make_chart,
    render_html,
)
from studio.datalake import ANALYSIS_SAMPLE_ROWS, DataLake
from studio.trainer import (
    TrainingConfig,
    train_baseline,
    verify_training_run,
    default_budget_seconds,
    resolve_default_budget,
)

# ---------------------------------------------------------------------------
# Fix 1a — the row-scaled budget ladder
# ---------------------------------------------------------------------------


def test_budget_default_is_unset_and_the_ladder_is_deterministic() -> None:
    """The 10s trap is retired: unset -> None, resolved by the row-scaled
    ladder (disclosed), explicit values pass through untouched."""
    config = TrainingConfig(task="classification", features=["x"])
    assert config.budget_seconds is None  # the old silent default 10 is GONE
    # the ladder (deterministic in the row count, disclosed in the report)
    assert default_budget_seconds(80) == 600.0
    assert default_budget_seconds(100_000) == 600.0
    assert default_budget_seconds(100_001) == 1800.0
    assert default_budget_seconds(1_000_000) == 1800.0
    assert default_budget_seconds(2_000_000) == 3600.0
    assert default_budget_seconds(5_000_001) == 7200.0
    assert default_budget_seconds(45_840_617) == 14400.0  # Criteo's full size: the cap
    # explicit budgets pass through byte-for-byte
    explicit = TrainingConfig(task="classification", features=["x"], budget_seconds=30)
    assert resolve_default_budget(explicit, 80).budget_seconds == 30
    assert resolve_default_budget(explicit, 80) is explicit  # untouched object
    # unset resolves (a copy; the caller's config is never mutated)
    resolved = resolve_default_budget(config, 80)
    assert resolved.budget_seconds == 600.0
    assert config.budget_seconds is None
    # the cap still bounds explicit values (wave-10 contract)
    with pytest.raises(ValueError):
        TrainingConfig(task="classification", features=["x"], budget_seconds=14400.5)
    with pytest.raises(ValueError):
        TrainingConfig(task="classification", features=["x"], budget_seconds=0)


def _bank_rows(count: int = 80) -> list[dict]:
    return [
        {"quality": float(i % 10), "area": 900.0 + 11.0 * (i % 13),
         "is_default": 1 if i % 6 == 0 else 0}
        for i in range(count)
    ]


def test_defaulted_budget_disclosed_and_recorded() -> None:
    """A defaulted run: the resolved 600 lands in the config dump, the ladder
    note leads the warnings, and everything else is the honest explicit run."""
    rows = _bank_rows()
    manifest = build_split_manifest("w12b2_default_budget", 1, rows, target="is_default")
    defaulted = train_baseline(rows, manifest, TrainingConfig(task="classification",
                                                              features=["quality", "area"]))
    assert defaulted["config"]["budget_seconds"] == 600.0  # recorded, never silent
    assert defaulted["warnings"][0].startswith("budget_seconds defaulted to 600 by the row-scaled default ladder")
    assert defaulted["warnings"][0].endswith("pin it (KC3: the old fixed default 10 starved 'linear' so the naive constant won at AUC 0.500)")
    # the rest of the report is exactly the explicit-600 run (byte-identity
    # pin); the holdout-ledger consultation counter is per-run-order by
    # design (the second scoring of the same manifest draws its own note)
    # and is filtered on both sides.
    explicit = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["quality", "area"], budget_seconds=600))
    assert defaulted["test"] == explicit["test"]
    assert defaulted["validation"] == explicit["validation"]
    assert defaulted["selected"] == explicit["selected"]
    assert set(defaulted) == set(explicit)

    def _ledger_free(report):
        return [w for w in report["warnings"]
                if "sealed test partition has now been scored" not in w]

    assert _ledger_free(defaulted)[1:] == _ledger_free(explicit)
    assert len(_ledger_free(defaulted)) == len(_ledger_free(explicit)) + 1  # exactly the ladder note
    assert "capacity_notice" not in defaulted  # no downgrade on a healthy run
    verify_training_run(rows, manifest, defaulted)


def test_explicit_budget_runs_carry_no_ladder_note() -> None:
    """The byte-identity pin: explicit configs are honored exactly as today —
    no ladder note, no new keys, the value echoed verbatim."""
    rows = _bank_rows(60)
    manifest = build_split_manifest("w12b2_explicit_budget", 1, rows, target="is_default")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["quality", "area"], budget_seconds=120))
    assert report["config"]["budget_seconds"] == 120
    assert not any("row-scaled default ladder" in warning for warning in report["warnings"])
    assert "capacity_notice" not in report
    verify_training_run(rows, manifest, report)


def test_starved_default_budget_names_the_resolved_ladder_value(monkeypatch) -> None:
    """The starvation warning (KC3 §3.4) still fires under the new default and
    names the RESOLVED budget — the mechanism is unchanged, the honest number
    moved from the silent 10 to the disclosed 600."""
    def _starved(*_args, **_kwargs):
        raise TimeoutError("candidate exceeded the training budget")

    monkeypatch.setattr("studio.trainer._fit", _starved)
    rows = _bank_rows()
    manifest = build_split_manifest("w12b2_starved", 1, rows, target="is_default")
    report = train_baseline(rows, manifest, TrainingConfig(task="classification",
                                                           features=["quality", "area"]))
    warning = next(w for w in report["warnings"] if "timed out at budget_seconds=" in w)
    assert "budget_seconds=600" in warning  # the ladder's value for 80 rows
    assert report["config"]["budget_seconds"] == 600.0
    # a defaulted run that starved ships the naive fallback AND the notice:
    # the refit never happened — the severest capacity event of all.
    assert report["selected"] == "naive"


# ---------------------------------------------------------------------------
# Fix 1b — the CAPACITY NOTICE (top-of-report on any downgrade)
# ---------------------------------------------------------------------------


def _nonlinear_rows() -> list[dict]:
    """The wave-7 refit fixture shape (lightgbm wins; reused so the downgrade
    paths trip exactly as the wave-7/8 acceptances set them up)."""
    rng = random.Random(11)
    rows = []
    for i in range(400):
        f0, f1, f2 = rng.random(), rng.random(), rng.random()
        y = (f0 * 3.0 + f1 * f1 * 4.0 + abs(f2 - 0.5) * 2.0
             + rng.random() * 0.1)
        rows.append({"f0": f0, "f1": f1, "f2": f2, "f3": f2 * f0, "f4": f1 * f2,
                     "f5": abs(f0 - f1), "y": y})
    return rows


_FVT_FEATURES = ["f0", "f1", "f2", "f3", "f4", "f5"]


def test_capacity_notice_is_first_block_on_cell_tier_and_fallback() -> None:
    """The two downgrade shapes share one contract: the notice is the report's
    FIRST key, names the ran-vs-configured capacity and the reason, and rides
    in addition to the existing warnings (KC12b: −0.036 AUC, never silent)."""
    pytest.importorskip("lightgbm")
    rows = _nonlinear_rows()
    manifest = build_split_manifest("w12b2_notice_fallback", 1, rows, target="y")
    config = TrainingConfig(task="regression", features=_FVT_FEATURES,
                            boosting=True, budget_seconds=900)

    trainer_module._REFIT_SCALE_CELLS = 1000  # trip the tier (the wave-7 fixture trick)
    trainer_module._REFIT_ESTIMATE_FACTOR = 1e9  # ... and blow the estimate: fallback
    try:
        fell = train_baseline(rows, manifest, config)
    finally:
        trainer_module._REFIT_ESTIMATE_FACTOR = 1.5
        trainer_module._REFIT_SCALE_CELLS = 20_000_000

    assert list(fell)[0] == "capacity_notice"  # the FIRST block, before everything
    notice = fell["capacity_notice"]
    assert notice.startswith("CAPACITY NOTICE:")
    assert "ran 40/15" in notice and "instead of the configured 120/31" in notice
    assert "−0.036 AUC" in notice  # the KC12b lesson, quoted in the notice itself
    assert "the final refit was SKIPPED" in notice
    assert notice.endswith("— raise budget_seconds (or reduce features) to restore full capacity")
    # in addition to — not instead of — the existing warnings channel
    assert any("budget-scaled" in warning for warning in fell["warnings"])
    assert fell["artifact"]["refit"] == {"mode": "inner_fit_fallback"}
    verify_training_run(rows, manifest, fell)


def test_capacity_notice_absent_on_the_time_headroom_keep() -> None:
    """Fix 8's SUCCESS case (cells over the tier, budget with headroom ->
    full capacity kept) is not a downgrade: no notice, byte-identical report
    shape (W4-B Porto: the wave-7 regression this exact decision fixed)."""
    pytest.importorskip("lightgbm")
    rows = _nonlinear_rows()
    manifest = build_split_manifest("w12b2_notice_headroom", 1, rows, target="y")
    config = TrainingConfig(task="regression", features=_FVT_FEATURES,
                            boosting=True, budget_seconds=900)
    trainer_module._REFIT_SCALE_CELLS = 1000
    try:
        kept = train_baseline(rows, manifest, config)
    finally:
        trainer_module._REFIT_SCALE_CELLS = 20_000_000
    assert kept["refit"]["decision"] == "time_headroom"
    assert "capacity_notice" not in kept  # full capacity ran — nothing to disclose up top
    assert any("kept full capacity" in warning for warning in kept["warnings"])
    verify_training_run(rows, manifest, kept)


def test_capacity_notice_names_archived_members_on_the_joint_plan() -> None:
    """The wave-11 joint member plan's archives are a capacity event too
    (KC12c: under a binding budget members archive — the notice says which)."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    from tests.test_wave11_trainer_fixes import _KC12C_CONFIG, _kc12c_shape_rows

    rows = _kc12c_shape_rows()
    manifest = build_split_manifest("w12b2_notice_joint", 1, rows, target="y")
    trainer_module._REFIT_ESTIMATE_FACTOR = 1e9  # the wave-11 binding-plan trick
    try:
        tight = train_baseline(rows, manifest, TrainingConfig(**_KC12C_CONFIG))
    finally:
        trainer_module._REFIT_ESTIMATE_FACTOR = 1.5
    notice = tight.get("capacity_notice")
    assert notice is not None
    assert notice.startswith("CAPACITY NOTICE:")
    assert "planned jointly" in notice
    assert "archived member(s) [" in notice and "linear" in notice
    assert any("planned jointly" in warning for warning in tight["warnings"])  # both channels


def test_capacity_notice_on_refit_timeout_shipped_constant(monkeypatch) -> None:
    """The final-refit timeout ships the naive constant — the severest
    downgrade; the notice says so (fallback_warning path). The candidates
    fit normally (inner partitions are smaller); only the FULL-partition
    refit raises, exactly as the wall-clock deadline would."""
    rows = _nonlinear_rows()
    manifest = build_split_manifest("w12b2_notice_timeout", 1, rows, target="y")
    train_size = len([rows[index] for index in manifest.train_indices])
    config = TrainingConfig(task="regression", features=_FVT_FEATURES,
                            boosting=True, budget_seconds=900)
    original = trainer_module._fit_model

    def _raise_on_full_partition(partition, *args, **kwargs):
        if len(partition) >= train_size:
            raise TimeoutError("final refit exceeded the remaining budget")
        return original(partition, *args, **kwargs)

    monkeypatch.setattr(trainer_module, "_fit_model", _raise_on_full_partition)
    report = train_baseline(rows, manifest, config)
    assert report["selected"] == "naive"
    notice = report.get("capacity_notice")
    assert notice is not None and notice.startswith("CAPACITY NOTICE:")
    assert "final refit TIMED OUT" in notice
    assert "naive constant" in notice
    assert any("timed out on its final refit" in warning for warning in report["warnings"])


# ---------------------------------------------------------------------------
# Fix 2 — auto-emit + finding->chart links on the run card
# ---------------------------------------------------------------------------


def _flawed_rows() -> list[dict]:
    """The wave-0 banking shape: a sentinel '?' in a numeric column + a 0/1
    target (findings guaranteed to carry affected_columns)."""
    rows = []
    for i in range(12):
        rows.append(
            {
                "customer_id": f"CUST-{i:03d}",
                "loan_amnt": 5000 + 250 * i,
                "int_rate": 5.1 + 0.7 * i,
                "credit_score": "?" if i % 4 == 3 else 600 + 10 * i,
                "recovery_amount": 1200.50 if i % 3 == 0 else 0.0,
                "default": 1 if i % 3 == 0 else 0,
            }
        )
    return rows


@pytest.fixture()
def lake(tmp_path: Path) -> DataLake:
    return DataLake(root=tmp_path / "lake")


def test_save_auto_emits_dashboard_sidecar_and_card_links(lake: DataLake) -> None:
    """The wiring: _store_version -> run card -> the charts_v<N>.html sidecar
    exists, the card records file+sha256+chart count, and every finding's
    affected_columns carry 'see chart:' links (the sentinel finding points at
    the very column the screens flagged)."""
    lake.register_rows("flawed", _flawed_rows(), target="default")

    sidecar = lake.datasets_dir / "flawed" / "charts_v1.html"
    assert sidecar.is_file()
    html = sidecar.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net/npm/vega-embed@6" in html
    assert "profile dashboard" in html

    card = run_card.build_run_card(lake, "flawed", 1)
    section = card["charts"]["dashboard"]
    assert section["file"] == "charts_v1.html"
    assert section["sha256"] == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert section["chart_count"] >= 1
    assert section["version_rows"] == 12
    assert section["basis"] == "analysis_sample"

    # findings carry their links (deterministic kind by profile dtype: the
    # '?'-sentinel column is MIXED, so the profiler calls it categorical and
    # the link is a bar chart — the kind follows the version's profile)
    findings = card["findings"]
    assert findings, "the flawed fixture must produce findings"
    linked = {link for finding in findings for link in finding.get("chart_links") or []}
    assert "bar/credit_score" in linked  # the sentinel column, chartable
    assert "missingness/customer_id" in linked  # identifier dtype: the any-column fallback
    for finding in findings:
        for column in finding.get("affected_columns") or []:
            assert f"{column}" in " ".join(linked)  # every affected column is charted or absent
    md = run_card.render_markdown(card)
    assert "- profile dashboard: `charts_v1.html`" in md
    assert "see chart: " in md


def test_card_regeneration_is_byte_identical_including_the_sidecar(lake: DataLake) -> None:
    """Same stored state -> same card bytes AND same sidecar bytes (the
    determinism contract extended to the chart wiring)."""
    lake.register_rows("flawed", _flawed_rows(), target="default")
    v1_json = (lake.datasets_dir / "flawed" / "runcard_v1.json").read_text(encoding="utf-8")
    v1_html = (lake.datasets_dir / "flawed" / "charts_v1.html").read_text(encoding="utf-8")

    rebuilt = run_card.build_run_card(lake, "flawed", 1)
    assert run_card.render_markdown(rebuilt) == (lake.datasets_dir / "flawed" / "runcard_v1.md").read_text(encoding="utf-8")
    assert json.dumps(rebuilt, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n" == v1_json
    assert (lake.datasets_dir / "flawed" / "charts_v1.html").read_text(encoding="utf-8") == v1_html


def test_emit_failure_degrades_to_the_pre_wave_card(lake: DataLake) -> None:
    """The byproduct discipline: a chart emission failure never fails the
    save/card — the section is absent, everything else unchanged."""
    lake.register_rows("flawed", _flawed_rows(), target="default")
    card = run_card.build_run_card(lake, "flawed", 1)
    assert "charts" in card
    # a broken lake (unknown dataset inside the emitter) degrades cleanly
    assert run_card.emit_chart_sidecars(lake, "flawed", version=99) is None
    card_before = dict(card)
    assert run_card.emit_chart_sidecars(lake, "flawed", version=1, card=card) is not None
    assert set(card) == set(card_before) | {"charts"}


def test_column_chart_links_kind_by_dtype(lake: DataLake) -> None:
    from studio.charts import column_chart_links

    lake.register_rows("flawed", _flawed_rows(), target="default")
    links = column_chart_links(lake, "flawed",
                               ["credit_score", "customer_id", "default", "nope"])
    # the '?'-sentinel column is mixed -> categorical dtype -> bar; numeric
    # columns -> histogram; identifier dtype -> the missingness fallback
    assert links["credit_score"] == "bar/credit_score"
    assert links["default"] == "histogram/default"
    assert links["customer_id"] == "missingness/customer_id"
    assert "nope" not in links  # absent columns never dangle


# ---------------------------------------------------------------------------
# Fix 3 — the three kinds on the Porto-shaped fixture
# ---------------------------------------------------------------------------


def _porto_rows(count: int = 360) -> list[dict]:
    """Porto shape: int-coded categorical with a heavy −1 sentinel family, a
    continuous feature, monthly dates, and a target the sentinel predicts
    (the analyst's live catch: the sentinel family the screens missed)."""
    rng = random.Random(7)
    rows = []
    for i in range(count):
        code = -1 if i % 3 == 0 else rng.choice([0, 1, 2])
        rows.append(
            {
                "ps_car_03_cat": code,
                "ps_car_03_str": ["neg", "zero", "one", "two"][code + 1],
                "ps_reg_01": round(rng.random() * 5, 2),
                "date": f"2016-{(i % 6) + 1:02d}-15",
                "target": 1 if code == -1 else (1 if i % 11 == 0 else 0),
            }
        )
    return rows


@pytest.fixture(scope="module")
def porto_lake(tmp_path_factory: pytest.TempPathFactory) -> DataLake:
    """v1 = the sentinel family present; v2 = the sentinel_to_null repair."""
    lake = DataLake(root=tmp_path_factory.mktemp("w12b2_porto") / "lake")
    rows = _porto_rows()
    lake.register_rows("porto", rows, target="target")
    repaired = [{**row, "ps_car_03_cat": None if row["ps_car_03_cat"] == -1
                 else row["ps_car_03_cat"]} for row in rows]
    lake.save_version("porto", repaired)  # v2 (direct save — the chart layer doesn't care)
    return lake


def test_feature_vs_target_numeric_shows_the_sentinel_spike(porto_lake: DataLake) -> None:
    spec = make_chart(porto_lake, "porto", "feature_vs_target",
                      columns=["ps_car_03_cat"], version=1)
    rate_panel, box_panel = spec["vconcat"]
    bins = rate_panel["data"]["values"]
    sentinel = next(b for b in bins if b["bin_start"] <= -1.0 <= b["bin_end"])
    others = [b for b in bins if b is not sentinel and b["count"]]
    # THE acceptance: the sentinel bin's target rate towers over the real codes
    assert sentinel["count"] >= 100
    assert sentinel["target_rate"] > 0.9
    assert all(b["target_rate"] < 0.2 for b in others)
    # the box-by-class panel: the target-1 class's feature MASS sits at the
    # sentinel (min = median = -1; only the i%11 tail reaches the real codes)
    classes = {row["cls"]: row for row in box_panel["data"]["values"]}
    assert classes["1"]["min"] == -1.0 and classes["1"]["median"] == -1.0
    assert classes["0"]["min"] >= 0.0
    assert "approximate box plot" in spec["description"]
    assert spec["description"].startswith("agentml studio: porto feature_vs_target")
    json.dumps(spec, allow_nan=False)  # strict JSON


def test_feature_vs_target_categorical_generalizes_target_rate(porto_lake: DataLake) -> None:
    spec = make_chart(porto_lake, "porto", "feature_vs_target",
                      columns=["ps_car_03_str"], version=1)
    values = spec["data"]["values"]
    rates = {row["value"]: row["target_rate"] for row in values}
    assert rates["neg"] > 0.9  # the sentinel category, still spiking
    assert all(rates[name] < 0.2 for name in ("zero", "one", "two"))
    assert "group mean of 'target'" in spec["description"]


def test_feature_vs_target_requires_a_target() -> None:
    # A dataset with no resolved target anywhere (no target= registration, no
    # target-like column name for the profiler's own inference) fails loudly
    # with the remedy. (The porto fixture's column is literally named
    # 'target', so the profiler resolves it on every version — the happy
    # path the other tests pin.)
    import tempfile

    lake = DataLake(root=Path(tempfile.mkdtemp()) / "bare_lake")
    lake.register_rows("bare", [{"a": float(i), "b": float(i % 3)} for i in range(30)])
    with pytest.raises(ValueError, match="needs a target"):
        make_chart(lake, "bare", "feature_vs_target", columns=["a"])


def test_compare_overlay_shows_the_sentinel_mass_vanishing(porto_lake: DataLake) -> None:
    """The Porto 'does −1→null help?' chart: v2 (repaired) vs v1 (sentinel
    present) — the −1 bin carries v1's mass and 0 in v2."""
    spec = make_chart(porto_lake, "porto", "compare", columns=["ps_car_03_cat"], version=2)
    assert "v2 vs v1" in spec["description"]
    values = spec["data"]["values"]
    versions = {row["version"] for row in values}
    assert versions == {"v1", "v2"}
    by_version = {}
    for row in values:
        if row["bin_start"] <= -1.0 <= row["bin_end"]:
            by_version[row["version"]] = row["count"]
    assert by_version["v1"] > 0          # the −1 mass is visible in v1
    assert by_version["v2"] == 0         # ... and gone in v2 (moved to null)
    assert "null/unparsable skipped" in spec["description"] or "skipped" in spec["description"]
    # explicit compare_version overrides the default previous-version pick
    flipped = make_chart(porto_lake, "porto", "compare", columns=["ps_car_03_cat"],
                         version=1, compare_version=2)
    assert "v1 vs v2" in flipped["description"]
    with pytest.raises(ValueError, match="second stored version"):
        make_chart(porto_lake, "porto", "compare", version=1, compare_version=9)


def test_compare_categorical_overlays_union_top_n(porto_lake: DataLake) -> None:
    spec = make_chart(porto_lake, "porto", "compare", columns=["ps_car_03_str"], version=2)
    values = spec["data"]["values"]
    labels = {row["value"] for row in values}
    assert {"neg", "zero", "one", "two"} <= labels  # the union set — nothing hidden
    per_version = {}
    for row in values:
        per_version.setdefault(row["value"], {})[row["version"]] = row["count"]
    assert per_version["neg"]["v1"] > 0 and per_version["neg"]["v2"] > 0


def test_agg_time_series_monthly_means_never_raw_rows(porto_lake: DataLake) -> None:
    spec = make_chart(porto_lake, "porto", "agg_time_series",
                      columns=["date", "ps_reg_01"], version=1)
    mean_panel, count_panel = spec["vconcat"]
    values = mean_panel["data"]["values"]
    periods = [row["period"] for row in values]
    assert periods == sorted(periods)
    assert periods == [f"2016-{month:02d}-01" for month in range(1, 7)]  # monthly means
    assert all(row["count"] == 60 for row in values)  # 360 rows / 6 months
    assert count_panel["encoding"]["y"]["field"] == "count"
    assert "never raw rows" in spec["description"]
    assert "aggregated monthly server-side" in spec["description"]
    # weekly/daily freqs are honest too
    weekly = make_chart(porto_lake, "porto", "agg_time_series",
                        columns=["date", "ps_reg_01"], freq="weekly")
    assert len(weekly["vconcat"][0]["data"]["values"]) >= len(values)
    with pytest.raises(ValueError, match="opts\\['freq'\\]"):
        make_chart(porto_lake, "porto", "agg_time_series",
                   columns=["date", "ps_reg_01"], freq="yearly")


def test_raw_time_series_points_at_the_aggregate_kind(porto_lake: DataLake) -> None:
    """The raw kind keeps its contract and, past 1,000 points, honestly
    recommends its aggregate replacement (blocker #8's nudge)."""
    small = make_chart(porto_lake, "porto", "time_series", version=1)
    assert "agg_time_series" not in small["description"]  # 360 rows: no nudge
    big_rows = [{"date": f"2016-{(i % 300) + 1:02d}-15", "v": float(i)} for i in range(1500)]
    big = DataLake(root=porto_lake.root / "bigts")
    big.register_rows("bigts", big_rows)
    spec = make_chart(big, "bigts", "time_series")
    assert "agg_time_series" in spec["description"]


# ---------------------------------------------------------------------------
# The analysis-sample path (blocker #8 — bounded by construction)
# ---------------------------------------------------------------------------


class _FakeLake:
    """A lake-shaped object: streams 10x the cap in chunks; counts what the
    fetch could ever hold (the memory pin's observable)."""

    def __init__(self, total: int, chunk: int = 1000) -> None:
        self.total = total
        self.chunk = chunk

    def latest_version(self, name: str) -> int:
        return 1

    def _version_exists(self, name: str, version: int) -> bool:
        return version == 1

    def _available_versions(self, name: str) -> list[int]:
        return [1]

    def _version_row_counts(self, name: str, version: int) -> tuple[int, int]:
        return (self.total, 2)

    def _iter_version_row_chunks(self, name: str, version: int):
        emitted = 0
        while emitted < self.total:
            size = min(self.chunk, self.total - emitted)
            yield [{"x": float(emitted + i), "y": float((emitted + i) % 2)}
                   for i in range(size)]
            emitted += size

    def get_profile(self, name: str):
        from libs.harness_core.profiler import profile_tabular_data

        return profile_tabular_data(name, [{"x": 1.0, "y": 0.0}])

    def list_datasets(self):
        return []


def test_sample_path_is_bounded_and_disclosed() -> None:
    """The memory pin: 10x the cap in, exactly the cap out — the fetch can
    never hold more than CHART_SAMPLE_ROWS rows, and every kind's
    description discloses the sampling when it bites (never when it
    doesn't — small-data charts stay byte-identical)."""
    from studio.charts import _chart_rows

    fake = _FakeLake(10 * CHART_SAMPLE_ROWS)
    rows, total, stride = _chart_rows(fake, "big")
    assert total == 10 * CHART_SAMPLE_ROWS
    assert stride == 10
    assert len(rows) == CHART_SAMPLE_ROWS  # <= cap, always
    assert rows[0]["x"] == 0.0 and rows[1]["x"] == 10.0  # the systematic stride
    assert CHART_SAMPLE_ROWS == ANALYSIS_SAMPLE_ROWS  # one sampling discipline with the harness

    spec = make_chart(fake, "big", "histogram", columns=["x"])
    assert "rendered on the strided analysis sample of 50,000 of 500,000 rows" in spec["description"]
    assert "178GB wall" in spec["description"]
    dashboard = make_chart(fake, "big", "profile_dashboard")
    assert "strided analysis sample" in dashboard["description"]

    small = _FakeLake(120)
    rows_small, total_small, stride_small = _chart_rows(small, "small")
    assert stride_small == 1 and len(rows_small) == 120
    spec_small = make_chart(small, "small", "histogram", columns=["x"])
    assert "strided analysis sample" not in spec_small["description"]  # full read-back


def test_sample_path_on_a_real_over_cap_version(tmp_path: Path) -> None:
    """End-to-end on a real lake: a 50,001-row version strides to 25,001
    sampled rows, disclosed on the spec (the registry row count stays the
    honest total)."""
    rows = [{"amount": float(i % 997), "flag": i % 2} for i in range(ANALYSIS_SAMPLE_ROWS + 1)]
    lake = DataLake(root=tmp_path / "lake")
    lake.register_rows("overcap", rows)
    spec = make_chart(lake, "overcap", "histogram", columns=["amount"])
    assert "strided analysis sample of 25,001 of 50,001 rows" in spec["description"]
    assert sum(v["count"] for v in spec["data"]["values"]) == 25_001


# ---------------------------------------------------------------------------
# The kind registry + ascii previews
# ---------------------------------------------------------------------------


def test_kind_registry_carries_the_three_new_kinds() -> None:
    assert CHART_KINDS == (
        "histogram",
        "bar",
        "time_series",
        "scatter",
        "box",
        "correlation",
        "missingness",
        "feature_vs_target",
        "compare",
        "agg_time_series",
        "profile_dashboard",
    )


def test_ascii_previews_for_the_new_kinds(porto_lake: DataLake) -> None:
    """--ascii where the engine supports it: the feature_vs_target rate
    ladder and the agg_time_series monthly table, both on the sample path;
    kind=None keeps the historical histogram byte-identical."""
    fvt = ascii_preview(porto_lake, "porto", "ps_car_03_cat", bins=4, width=24,
                        kind="feature_vs_target", version=1)
    assert "vs target target" in fvt
    assert "rate 1 (n=" in fvt  # the sentinel bin's rate ladder
    agg = ascii_preview(porto_lake, "porto", "date", bins=6, width=24,
                        kind="agg_time_series", version=1)
    assert "per month" in agg and "2016-01-01" in agg
    assert "never raw rows" in agg
    # kind=None / "histogram" keep the historical behavior byte-identical
    plain = ascii_preview(porto_lake, "porto", "ps_reg_01", bins=8, width=24, version=1)
    assert ascii_preview(porto_lake, "porto", "ps_reg_01", bins=8, width=24,
                         kind="histogram", version=1) == plain
    assert "n=360 numeric" in plain
    with pytest.raises(ValueError, match="ascii_preview kind"):
        ascii_preview(porto_lake, "porto", "ps_reg_01", kind="compare")


def test_new_kinds_render_into_html(porto_lake: DataLake, tmp_path: Path) -> None:
    """The three kinds are ordinary specs: render_html embeds them (the
    analyst's browser surface, no new machinery)."""
    specs = [
        make_chart(porto_lake, "porto", "feature_vs_target", columns=["ps_car_03_cat"], version=1),
        make_chart(porto_lake, "porto", "compare", columns=["ps_car_03_cat"], version=2),
        make_chart(porto_lake, "porto", "agg_time_series", columns=["date", "ps_reg_01"], version=1),
    ]
    for spec in specs:
        json.dumps(spec, allow_nan=False)
    out = tmp_path / "see.html"
    assert render_html(specs, "Porto see step", out) == str(out)
    html = out.read_text(encoding="utf-8")
    assert html.count('class="card"') == 3


# ---------------------------------------------------------------------------
# The forced-by-type-change hunks (workflow.py / scarcity.py) — None never crashes
# ---------------------------------------------------------------------------


def test_scarcity_resolves_an_unset_budget() -> None:
    """run_scarcity_experiment reads training.budget_seconds arithmetically;
    an unset (None) budget must resolve to the ladder, not crash."""
    from studio.scarcity import ScarcityConfig, run_scarcity_experiment

    rows = [
        {"f": float(i % 4), "is_default": 1 if i % 5 == 0 else 0}
        for i in range(60)
    ]
    manifest = build_split_manifest("w12b2_scarcity", 1, rows, target="is_default")
    report = run_scarcity_experiment(rows, manifest,
                                     TrainingConfig(task="classification", features=["f"]),
                                     ScarcityConfig(scenario="few_labels", generated_rows=2))
    assert report["comparisons"]  # the arms ran under the resolved 600s budget
