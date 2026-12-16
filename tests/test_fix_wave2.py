"""Fix wave 2 — the two KC3 bugs that survived wave 1 (R10 §4, §6 items 1-2).

Evidence anchors (both reports measured on the real mirrors, 2026-12-12):

* KC3 §3.5b (Santander, real 76,020-row mirror): 4,940 duplicated rows
  (6.5%, above the 2% screen threshold) excluding ID/TARGET stayed
  invisible because ``core_stat_duplicate_rows`` hashed the full row
  INCLUDING the unique 'ID' column — an identifier differing across
  otherwise-identical rows hid every duplicate. The same blindness kept
  133 groups (2,544 rows) with identical features and CONFLICTING labels
  invisible (the target sat in the key, so the pairs never collided), while
  1,157 test rows kept exact train-side twins and inflated the sealed test
  AUC ~0.4pp. R10 §4 reproduced the silence on a 184-row replica (0/60
  ID-modulo duplicates detected, both conflicting-label groups invisible)
  and prescribed the fix (R10 §6 item 1): key the screen's rows EXCLUDING
  profiler-identifier columns (dtype or tag) and the target, and count keyed
  groups carrying more than one distinct label as the most dangerous class.
* KC3 §3.4 / R10 §4 bug 3: the default ``budget_seconds=10`` starves wide
  data — KC3's sanctioned-config run had 'linear' TIMED OUT, the trainer
  selected the naive constant and shipped test AUC 0.5000 with ZERO
  warnings in the report headline (R10's 2,000x220 replica: 'linear'
  timed_out, naive selected at AUC 0.500, wall clock 3.6x the budget, the
  per-candidate ``timed_out`` status never surfaced). The fix (R10 §6 item
  2) is honesty, not intervention: a prominent deterministic warning naming
  the starved candidate(s) and the budget — never a block, never an
  automatic budget raise (that is the operator's choice).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from libs.harness_core.training_split import build_split_manifest
from studio.trainer import TrainingConfig, train_baseline, verify_training_run


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


# ---------------------------------------------------------------------------
# Fix 1 — the duplicate-row screen's key ignores identifier/target columns
# ---------------------------------------------------------------------------

def _santander_style_rows(n_base: int = 124, n_dups: int = 60) -> list[dict[str, Any]]:
    """KC3 §3.5b's blindness at R10's 184-row replica scale.

    Base rows vary in three numeric feature columns with a rare binary
    TARGET; the duplicated rows copy base rows verbatim EXCEPT for a fresh
    unique 'ID' — exact twins modulo the identifier, invisible to a
    full-row hash (R10 measured 0/60 detected pre-fix, 60/184 with the
    identifier excluded from the key).
    """
    rows = []
    for i in range(n_base + n_dups):
        base = i if i < n_base else i - n_base
        rows.append({
            "ID": i + 1,
            "var15": 23.0 + (base * 7 % 60),
            "saldo_var30": 1000.0 * ((base * 11 % 17) + 1),
            "num_var45": float(base % 12),
            "TARGET": 1 if (base * 13 % 25) == 0 else 0,
        })
    return rows


def test_duplicate_screen_detects_rows_duplicated_modulo_unique_id() -> None:
    rows = _santander_style_rows()
    profile = profile_tabular_data("santander_dup_probe", rows, metadata={"target_column": "TARGET"})
    finding = _findings_by_id(profile, rows)["core_stat_duplicate_rows"]
    assert finding.severity == "warning"
    # The 60 ID-modulo twins R10 measured as 0/60 detected pre-fix.
    assert finding.metric_value["duplicate_rows"] == 60
    assert finding.metric_value["total_rows"] == 184
    assert finding.metric_value["ratio"] == pytest.approx(60 / 184, abs=1e-4)
    # The key ignored exactly the profiler-identifier column and the target.
    assert finding.metric_value["key_excluded_columns"] == ["ID", "TARGET"]
    # The twins share their labels: no conflicting-label groups.
    assert finding.metric_value["conflicting_label_groups"] == 0
    assert "row key ignores ['ID', 'TARGET']" in finding.interpretation
    # KC3 §3.5b's measured leakage citation survives on the renamed scope.
    assert ("duplicates inflate metrics (up to +1.5pp AUC, arXiv 2611.18598 preprint)"
            in finding.interpretation)


def test_duplicate_screen_counts_conflicting_label_groups() -> None:
    # KC3's 133-group class at fixture scale: 20 unique base rows plus 20
    # feature-identical copies carrying the OPPOSITE label (and fresh IDs).
    # The target leaves the row key, so the pairs collide as duplicates AND
    # the label conflict is counted instead of hidden.
    rows = []
    for i in range(20):
        rows.append({"ID": 2 * i + 1, "var15": 23.0 + (i * 7 % 60),
                     "num_var45": float(i % 12), "TARGET": i % 2})
    for i in range(20):
        rows.append({"ID": 2 * i + 2, "var15": 23.0 + (i * 7 % 60),
                     "num_var45": float(i % 12), "TARGET": 1 - i % 2})
    profile = profile_tabular_data("conflict_dup_probe", rows, metadata={"target_column": "TARGET"})
    finding = _findings_by_id(profile, rows)["core_stat_duplicate_rows"]
    assert finding.metric_value["duplicate_rows"] == 20
    assert finding.metric_value["conflicting_label_groups"] == 20
    assert "20 duplicate group(s) carry conflicting labels" in finding.interpretation
    assert "label noise" in finding.interpretation
    # The dedupe recommendation warns that keep='first' would settle a
    # conflicting label by row order alone.
    assert "Resolve the conflicting labels first" in finding.recommended_action


def test_duplicate_screen_full_row_behavior_without_identifiers_or_target() -> None:
    # The no-identifier, no-target shape keys on the full row exactly as
    # before (the swarm-suite fixture: 50 rows, 40 exact duplicates).
    base = [{"k": i, "v": float(i * 3)} for i in range(10)]
    rows = base * 5
    profile = profile_tabular_data("dup_plain_probe", rows)
    finding = _findings_by_id(profile, rows)["core_stat_duplicate_rows"]
    assert finding.metric_value["duplicate_rows"] == 40
    assert finding.metric_value["ratio"] == 0.8
    assert finding.metric_value["key_excluded_columns"] == []
    assert finding.metric_value["conflicting_label_groups"] == 0
    assert "exact duplicates across all columns" in finding.interpretation


def test_duplicate_screen_silent_when_only_identifiers_vary() -> None:
    # A unique 'ID' over constant feature columns is a degenerate table: the
    # keyed columns carry no variance, so the screen stays silent (the
    # pre-wave-2 full-row key was silent here too — the unique ID made
    # every full-row key distinct).
    rows = [{"ID": i, "flag": 1, "code": "A"} for i in range(30)]
    assert "core_stat_duplicate_rows" not in _findings_by_id(
        profile_tabular_data("id_only_probe", rows), rows
    )


def test_gmsc_and_ames_shapes_stay_silent() -> None:
    # GMSC: 'row_id' unique with exactly one feature-identical twin (the
    # mirror's famous single duplicate) — 1/200 stays far below the 2%
    # threshold, silent before the fix and after it.
    gmsc = [
        {"row_id": i, "age": 21.0 + (i * 7 % 40), "debt_ratio": 0.1 * (i % 13),
         "late_days": float(i % 6), "SeriousDlqin2yrs": 1 if i % 25 == 0 else 0}
        for i in range(199)
    ]
    gmsc.append(dict(gmsc[3], row_id=199))
    profile = profile_tabular_data("gmsc_single_dup_probe", gmsc,
                                  metadata={"target_column": "SeriousDlqin2yrs"})
    assert "core_stat_duplicate_rows" not in _findings_by_id(profile, gmsc)

    # Ames: unique 'Id', no duplicates at all — the ingest-side screen keeps
    # its silence (R10 verified the same on the real 1,460-row mirror).
    ames = [
        {"Id": i + 1, "lot_area": 8000.0 + 137.0 * (i * 7 % 900),
         "overall_qual": float(i % 10 + 1), "SalePrice": 50000.0 + 900.0 * (i % 17)}
        for i in range(60)
    ]
    profile = profile_tabular_data("ames_dup_probe", ames, metadata={"target_column": "SalePrice"})
    assert "core_stat_duplicate_rows" not in _findings_by_id(profile, ames)


# ---------------------------------------------------------------------------
# Fix 2 — budget starvation is loud in the training report
# ---------------------------------------------------------------------------

def _bank_rows(count: int = 80) -> list[dict[str, Any]]:
    """The wave-1 classification fixture shape (proven to train cleanly)."""
    return [
        {"quality": float(i % 10), "area": 900.0 + 11.0 * (i % 13),
         "is_default": 1 if i % 6 == 0 else 0}
        for i in range(count)
    ]


_STARVATION_WARNING = (
    # Wave 12 (B2, Panel-3 blocker #7): the DEFAULT budget now resolves to the
    # row-scaled ladder — 600s for this 80-row fixture — so the starvation
    # warning names the RESOLVED value. The mechanism is unchanged (KC3 §3.4:
    # starved candidate named, never silent); the honest number moved.
    "candidate(s) timed out at budget_seconds=600 (linear) — the selected model may be a "
    "budget artifact; raise budget_seconds or reduce features"
)


def test_budget_starvation_warning_names_timed_out_candidate(monkeypatch) -> None:
    # KC3 §3.4's headline: the default budget starves 'linear' (the timeout
    # is simulated exactly as _fit raises it — the real wall-clock path is
    # probed below — so the pin is deterministic), the naive constant gets
    # selected and the report said NOTHING before the fix. The default now
    # resolves to the row-scaled ladder (600s at 80 rows), disclosed as the
    # first warnings item.
    def _starved(*_args, **_kwargs):
        raise TimeoutError("candidate exceeded the training budget")

    monkeypatch.setattr("studio.trainer._fit", _starved)
    rows = _bank_rows()
    manifest = build_split_manifest("starved_probe", 1, rows, target="is_default")
    config = TrainingConfig(task="classification", features=["quality", "area"])
    report = train_baseline(rows, manifest, config)
    candidates = {entry["candidate"]: entry for entry in report["validation"]}
    assert candidates["linear"]["status"] == "timed_out"
    # The pool starved down to the constant: the naive fallback selection is
    # the budget artifact the warning names.
    assert report["selected"] == "naive"
    assert _STARVATION_WARNING in report["warnings"]
    # Exactly one STARVATION warning (the wave-12 ladder note is a separate
    # disclosure — the defaulted budget itself — not a starvation event), and
    # it never blocks: the report completes with test scores and replays as a
    # constant artifact.
    assert len([warning for warning in report["warnings"]
                if "timed out at budget_seconds=" in warning]) == 1
    assert report["warnings"][0].startswith("budget_seconds defaulted to 600")
    assert report["test"]["scores"]["auc"] == pytest.approx(0.5)
    verify_training_run(rows, manifest, report)


def test_raised_budget_completes_without_starvation_warning() -> None:
    # The same fixture with the operator's lever pulled: no timeout, no
    # starvation warning (the fix must not warn on healthy runs).
    rows = _bank_rows()
    manifest = build_split_manifest("fed_probe", 1, rows, target="is_default")
    config = TrainingConfig(task="classification", features=["quality", "area"], budget_seconds=120)
    report = train_baseline(rows, manifest, config)
    candidates = {entry["candidate"]: entry for entry in report["validation"]}
    assert candidates["linear"]["status"] == "completed"
    assert not any("budget artifact" in warning for warning in report["warnings"])
    assert not any("timed out at budget_seconds" in warning for warning in report["warnings"])


def test_normal_small_run_has_no_starvation_warning() -> None:
    # A normal small fixture at the DEFAULT budget: everything completes,
    # the warnings channel carries no starvation noise (no regression).
    rows = _bank_rows(60)
    manifest = build_split_manifest("small_probe", 1, rows, target="is_default")
    config = TrainingConfig(task="classification", features=["quality", "area"])
    report = train_baseline(rows, manifest, config)
    assert {entry["status"] for entry in report["validation"]} == {"completed"}
    assert not any("budget artifact" in warning for warning in report["warnings"])


def test_real_deadline_expiry_emits_the_warning() -> None:
    # The real wall-clock path (not the simulated contract above): a
    # microsecond budget is certainly expired by the time _fit first checks
    # it — KC3's starved wide run, only reached faster.
    rows = _bank_rows()
    manifest = build_split_manifest("micro_budget_probe", 1, rows, target="is_default")
    config = TrainingConfig(task="classification", features=["quality", "area"], budget_seconds=1e-6)
    report = train_baseline(rows, manifest, config)
    candidates = {entry["candidate"]: entry for entry in report["validation"]}
    assert candidates["linear"]["status"] == "timed_out"
    assert any(warning.startswith("candidate(s) timed out at budget_seconds=")
               and "(linear)" in warning for warning in report["warnings"])


def test_cli_train_prints_the_starvation_warning(monkeypatch, tmp_path, capsys) -> None:
    # The warning must surface in the CLI output, not only the report JSON:
    # _cmd_train prints every report warning to stderr.
    from studio.cli import main
    from studio.datalake import DataLake

    def _starved(*_args, **_kwargs):
        raise TimeoutError("candidate exceeded the training budget")

    monkeypatch.setattr("studio.trainer._fit", _starved)
    lake_root = tmp_path / "lake"
    lake = DataLake(lake_root)
    rows = _bank_rows()
    lake.register_rows("starved_cli", rows)
    lake.save_version("starved_cli", rows)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "task": "classification", "features": ["quality", "area"],
    }), encoding="utf-8")
    manifest = tmp_path / "split.json"
    assert main(["prep", "split", "starved_cli", "--version", "1", "--target", "is_default",
                 "--output", str(manifest), "--root", str(lake_root)]) == 0
    run_path = tmp_path / "run.json"
    assert main(["train", "starved_cli", "--manifest", str(manifest), "--config", str(config_path),
                 "--output", str(run_path), "--root", str(lake_root)]) == 0
    err = capsys.readouterr().err
    assert "warning: candidate(s) timed out at budget_seconds=600 (linear)" in err
    assert "raise budget_seconds or reduce features" in err
    report = json.loads(run_path.read_text())
    assert _STARVATION_WARNING in report["warnings"]
