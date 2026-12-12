"""Fix wave 3 — the confirmed_features policy escape + pre-work budget
accounting (KC5 §3.5 + KC7 §2/§5.3).

Evidence anchors (measured on the real mirrors, 2026-12-12):

* KC5 §3.5 (Amazon): "The trainer cannot use MGR_ID — and the error's own
  remedy doesn't work": ``confirmed_features: ["MGR_ID"]`` returned the
  IDENTICAL ValueError because the escape hatch was implemented only for
  value-based leakage screens, while the block came from a what_to_ignore
  domain rule ("High-cardinality surrogate identifiers memorize rows").
  MGR_ID carries real signal (4,243 managers at 2.90 rows/entity — the
  entity screen priced its memorization at +0.14 AUC on the RAW split),
  so the operator must be able to confirm it into the matrix.
* KC7 §2 (Taxi probe): "budget_seconds gates only candidate fits — the
  embedded harness payload + profile run unbudgeted (default-10 run still
  billed 718.4 s)"; §5.3: "the warning arrives after the bill". The
  candidate deadline has always started at run start, so the pre-work eats
  the candidates' budget invisibly — the fix surfaces the pre-work wall
  time in the report and warns when the pre-work alone exceeded the
  budget, naming it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from libs.harness_core.training_split import build_split_manifest
from studio.trainer import (
    TrainingConfig,
    confirmed_policy_overrides,
    train_baseline,
    verify_training_run,
)


# ---------------------------------------------------------------------------
# Fix 5(a) — confirmed_features overrides the identifier-policy domain rules
# ---------------------------------------------------------------------------

def _mgr_rows(n: int = 1500, seed: int = 37) -> list[dict[str, Any]]:
    """KC5 §3.5's shape: MGR_ID at ~6 rows/manager (17% unique — NOT a
    near-unique row key, so only the what_to_ignore domain rule blocks
    it), real role features, an ACTION target driven by manager + resource
    rates."""
    rng = np.random.default_rng(seed)
    mgr_rate = rng.normal(0, 1.1, size=n // 6)
    res_rate = rng.normal(0, 0.9, size=240)
    rows = []
    for _ in range(n):
        mgr = int(rng.integers(0, n // 6))
        res = int(rng.integers(0, 240))
        logit = -0.6 + mgr_rate[mgr] + res_rate[res]
        rows.append({
            "MGR_ID": 1000 + mgr,
            "RESOURCE": 50000 + res * 37,
            "ROLE_TITLE": 90000 + int(rng.integers(0, 40)) * 613,
            "ACTION": int(rng.random() < 1 / (1 + np.exp(-logit))),
        })
    return rows


def test_confirmed_features_override_identifier_policy_blocks() -> None:
    pytest.importorskip("lightgbm")
    rows = _mgr_rows()
    manifest = build_split_manifest("mgr_escape_probe", 1, rows, target="ACTION")
    features = ["MGR_ID", "RESOURCE", "ROLE_TITLE"]

    # The pre-fix wall, verbatim (KC5 §3.5: the refusal the escape hint
    # could not lift).
    with pytest.raises(ValueError, match="MGR_ID"):
        train_baseline(rows, manifest, TrainingConfig(
            task="classification", features=features, boosting=True, budget_seconds=600))

    # The escape now works at the trainer's intake: MGR_ID trains.
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=features, boosting=True, budget_seconds=600,
        confirmed_features=["MGR_ID"]))
    assert "MGR_ID" in report["config"]["features"]
    assert report["selected"]
    # The report notes the override with the policy's own reason.
    overrides = [w for w in report["warnings"] if "overrode identifier-policy" in w]
    assert overrides, "the override must be recorded in the warnings channel"
    assert "MGR_ID" in overrides[0]
    assert "High-cardinality surrogate identifiers" in overrides[0]
    assert "KC5" in overrides[0]
    assert "check`'s exit-2 policy list is unchanged" in overrides[0]
    verify_training_run(rows, manifest, report)


def test_check_exit_two_list_is_unchanged_by_the_escape(tmp_path) -> None:
    # The gate's own verdict does not honor confirmed_features — KC5 §3.5's
    # fix is the trainer's intake, not the gate: `check` still exits 2.
    from studio.cli import main
    from studio.notebook import check

    rows = _mgr_rows(600, seed=3)
    verdict = check(rows, target="ACTION", name="mgr_escape_probe")
    assert not verdict.ok
    assert "MGR_ID" in verdict.blocked
    assert "High-cardinality surrogate identifiers" in verdict.blocked["MGR_ID"]

    # And through the CLI: exit 2 on the same fixture (the code path the
    # operator actually sees).
    source = tmp_path / "mgr_fixture.csv"
    import csv

    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert main(["check", "--file", str(source), "--target", "ACTION"]) == 2


def test_confirmed_policy_overrides_reports_only_confirmed_rules() -> None:
    class _Guidance:
        def __init__(self, columns, reason):
            self.matched_columns = columns
            self.reason = reason

    class _Payload:
        def __init__(self, guidance):
            self.what_to_ignore = guidance

    payload = _Payload([
        _Guidance(["MGR_ID", "RESOURCE"], "High-cardinality surrogate identifiers memorize rows"),
        _Guidance(["ACTION"], "post-outcome column"),
    ])
    overrides = confirmed_policy_overrides(payload, confirmed=["MGR_ID", "ROLE_CODE"])
    # Only the confirmed columns that actually matched a domain rule.
    assert set(overrides) == {"MGR_ID"}
    assert "High-cardinality surrogate identifiers" in overrides["MGR_ID"]


# ---------------------------------------------------------------------------
# Fix 5(b) — pre-work wall time surfaced + the starvation warning names it
# ---------------------------------------------------------------------------

def _wide_rows(count: int = 300, width: int = 60, seed: int = 53) -> list[dict[str, Any]]:
    """A wide fixture of seeded noise so the embedded screens do real work
    before the fits without tripping any leakage screen."""
    rng = np.random.default_rng(seed)
    values = rng.random((count, width))
    labels = rng.random(count) < 0.15
    return [{**{f"col_{j}": round(float(values[i, j]), 4) for j in range(width)},
             "label": int(labels[i])} for i in range(count)]


def test_report_surfaces_prework_seconds() -> None:
    rows = _wide_rows(120, 12)
    manifest = build_split_manifest("prework_report_probe", 1, rows, target="label")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=[f"col_{j}" for j in range(12)], budget_seconds=120))
    # KC7 §2: the embedded screens' wall time is now a first-class line
    # item in the report (previously invisible; the default-10 taxi run
    # billed 718s with no pre-work number anywhere).
    assert report["prework_seconds"] > 0.0
    assert report["seconds"] >= report["prework_seconds"]


def test_prework_exceeding_the_budget_warns_naming_the_prework() -> None:
    # KC7's 718s-at-budget-10 scenario at small scale: a micro budget is
    # certainly exceeded by the harness payload + profiler + adversarial
    # validation pre-work alone, before any candidate fit — the warning
    # must fire and NAME the pre-work (it previously arrived only after
    # the candidates had also starved, "after the bill").
    rows = _wide_rows()
    manifest = build_split_manifest("prework_starve_probe", 1, rows, target="label")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=[f"col_{j}" for j in range(60)],
        budget_seconds=1e-6))
    prework = [w for w in report["warnings"] if "embedded screen pre-work" in w]
    assert prework
    assert "harness payload + profiler + adversarial validation" in prework[0]
    assert "budget_seconds=1e-06" in prework[0]
    assert "KC7" in prework[0]
    assert report["prework_seconds"] > 1e-6
    # The candidate-timeout warning coexists (both causes are real).
    assert any(w.startswith("candidate(s) timed out at budget_seconds=")
               for w in report["warnings"])


def test_healthy_budget_has_no_prework_warning() -> None:
    # The mirror of the wave-2 discipline: a healthy run must not warn.
    rows = [{"quality": float(i % 10), "area": 900.0 + 11.0 * (i % 13),
             "is_default": 1 if i % 6 == 0 else 0} for i in range(60)]
    manifest = build_split_manifest("prework_quiet_probe", 1, rows, target="is_default")
    report = train_baseline(rows, manifest, TrainingConfig(
        task="classification", features=["quality", "area"], budget_seconds=120))
    assert not any("embedded screen pre-work" in w for w in report["warnings"])
    assert not any("budget artifact" in w for w in report["warnings"])
