"""Routing-confidence-aware gate severity (KC1 fix) — regression and acceptance tests.

Fix under test (``services/orchestrator_service/orchestrator.py``): when the industry
router's confidence in a specialized DOMAIN route falls below
``HarnessOrchestrator.LOW_CONFIDENCE_DEMOTION_THRESHOLD`` (0.50), the route's FAILING
blocker-severity gate results demote to warning with the deterministic reason from
``low_confidence_demotion_reason``; the finding is preserved, only the hard stop is
removed. High-confidence routes are untouched.

Measured evidence (docs/research/2026-practitioner-research/kaggle-reality-check/
KC1_house_prices.md, Phase 3, items 1-3):

* Ames housing data auto-routed to the ACCOUNTING harness at **confidence 0.2** —
  the accounting keyword ``dpo`` (Days Payable Outstanding) substring-matches
  ``EnclosedPorch`` ("closeDPOrch"), reproduced live on the real 81-column
  ``train.csv`` (460,676 B, the exact mirror KC1 verified) before writing this test.
* The accounting gate ``missing_gl_or_voucher_id`` fired at BLOCKER severity:
  "Dataset lacks any recognizable GL Account code, Voucher/JE ID (BELNR), or Invoice
  identifier column." (verbatim, KC1 §3 item 2) → ``studio check --target SalePrice``
  **exited 2** — "the tool's own gate says this dataset must not be modelled" on a
  false domain-routing positive, so a gate-obeying user stopped entirely.
* KC2: GMSC routed banking at **confidence 1.0** — every BNK gate severity must stay
  exactly as-is, including genuinely failing BNK blockers.

The Ames-like fixture below reproduces the measured misroute deterministically
(accounting, confidence 0.2, ``missing_gl_or_voucher_id`` the only failing gate of
nine — exactly the KC1 §3 item 2 harness state).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from libs.harness_core.models import GateCheckResult, IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.banking_harness.harness import BankingHarness
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
    demote_low_confidence_blockers,
    low_confidence_demotion_reason,
)

ORCHESTRATOR = HarnessOrchestrator()
DEMOTION_THRESHOLD = HarnessOrchestrator.LOW_CONFIDENCE_DEMOTION_THRESHOLD


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _ames_like_rows(row_count: int = 40) -> list[dict[str, Any]]:
    """Housing-style rows with NO GL/voucher columns (KC1 Ames shape).

    ``EnclosedPorch`` is included deliberately: it is the column measured to drive
    the real misroute (accounting keyword ``dpo`` substring-matching
    "closeDPOrch"). Values are varied so no single feature predicts the target at
    AUROC >= 0.95 (the value-based leakage screen must stay silent — housing data
    has no leaks, per KC1 §3 item 3's "zero false leakage positives").
    """
    rows: list[dict[str, Any]] = []
    for i in range(row_count):
        rows.append(
            {
                "Id": i + 1,
                "MSSubClass": 20 + (i * 20) % 90,
                "LotFrontage": 50.0 + (i * 7) % 40,
                "LotArea": 5000 + (i * 359) % 12000,
                "OverallQual": 3 + (i * 5) % 8,
                "OverallCond": 2 + (i * 3) % 7,
                "YearBuilt": 1900 + (i * 37) % 110,
                "YearRemodAdd": 1950 + (i * 11) % 55,
                "GrLivArea": 900 + (i * 137) % 1600,
                "FullBath": 1 + (i * 2) % 2,
                "BedroomAbvGr": 1 + (i * 4) % 4,
                "GarageCars": (i * 3) % 4,
                "GarageArea": 0 + (i * 61) % 700,
                # The measured KC1 culprit column (dpo ⊂ closeDPOrch):
                "EnclosedPorch": (i * 29) % 200,
                "MoSold": 1 + (i * 5) % 12,
                "YrSold": 2006 + (i * 7) % 5,
                "SaleType": "WD" if i % 3 else "New",
                "SaleCondition": "Normal" if i % 4 else "Abnorml",
                "SalePrice": 80000 + (i * 1731) % 220000 + (i % 7) * 999,
            }
        )
    return rows


def _gmsc_like_rows(row_count: int = 60, *, negated_limit_index: int | None = None) -> list[dict[str, Any]]:
    """Credit-risk rows in the Give Me Some Credit (KC2) column family.

    ``negated_limit_index`` flips one ``credit_limit`` value negative to fire
    BNK-GATE-02 (non-negative principal/limit) — a genuinely failing banking
    blocker on a HIGH-confidence route, which must NOT be demoted.
    """
    rows: list[dict[str, Any]] = []
    for i in range(row_count):
        limit = 5000.0 + (i * 1100) % 22000
        if negated_limit_index is not None and i == negated_limit_index:
            limit = -limit
        rows.append(
            {
                "customer_id": f"C_{i:04d}",
                "RevolvingUtilizationOfUnsecuredLines": round(0.05 + (i * 13 % 90) / 100.0, 4),
                "age": 23 + (i * 7) % 47,
                "NumberOfTime30-59DaysPastDueNotWorse": i % 4,
                "DebtRatio": round(0.05 + (i * 17 % 60) / 100.0, 4),
                "MonthlyIncome": float(2500 + (i * 977) % 11000),
                "NumberOfOpenCreditLinesAndLoans": 2 + (i * 3) % 11,
                "NumberOfTimes90DaysLate": i % 3,
                "NumberRealEstateLoansOrLines": (i * 2) % 4,
                "NumberOfDependents": i % 5,
                "credit_limit": limit,
                "SeriousDlqin2yrs": 1 if i % 11 == 0 else 0,
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _gate(payload: Any, gate_id: str) -> GateCheckResult:
    return next(g for g in payload.gate_results if g.gate_id == gate_id)


# ---------------------------------------------------------------------------
# Unit tests — the demotion primitive
# ---------------------------------------------------------------------------
def test_low_confidence_demotion_reason_is_deterministic() -> None:
    """The reason string is byte-exact (KC1 example: conf=0.2 route)."""
    assert (
        low_confidence_demotion_reason(0.2)
        == "low-confidence domain routing (conf=0.20) — domain gate demoted"
    )
    assert low_confidence_demotion_reason(0.49) == (
        "low-confidence domain routing (conf=0.49) — domain gate demoted"
    )
    # Formatted width is stable for any float in [0, 1).
    assert len(low_confidence_demotion_reason(1 / 3)) == len(
        low_confidence_demotion_reason(0.2)
    )


def test_demote_low_confidence_blockers_only_touches_failing_blockers() -> None:
    """Below threshold: failing blockers demote; passed blockers and warnings do not."""
    results = [
        GateCheckResult(gate_id="g_fail", passed=False, severity="blocker", details="boom"),
        GateCheckResult(gate_id="g_pass", passed=True, severity="blocker", details="fine"),
        GateCheckResult(gate_id="g_warn", passed=False, severity="warning", details="meh"),
    ]
    demoted = demote_low_confidence_blockers(results, confidence=0.2, threshold=0.5)
    by_id = {r.gate_id: r for r in demoted}
    assert by_id["g_fail"].severity == "warning"
    assert by_id["g_fail"].passed is False
    assert by_id["g_fail"].details == (
        "boom — low-confidence domain routing (conf=0.20) — domain gate demoted."
    )
    assert by_id["g_fail"].evidence is not None
    assert by_id["g_fail"].evidence["demoted_from_severity"] == "blocker"
    assert by_id["g_fail"].evidence["demotion_reason"] == low_confidence_demotion_reason(0.2)
    assert by_id["g_fail"].evidence["routing_confidence"] == 0.2
    assert by_id["g_fail"].evidence["demotion_threshold"] == 0.5
    # Untouched entries keep their severity and identity.
    assert by_id["g_pass"].severity == "blocker"
    assert by_id["g_warn"].severity == "warning"


def test_demote_low_confidence_blockers_at_or_above_threshold_is_identity() -> None:
    """At/above threshold the input list is returned unchanged (KC2 invariant)."""
    results = [
        GateCheckResult(gate_id="g_fail", passed=False, severity="blocker", details="boom")
    ]
    assert demote_low_confidence_blockers(results, confidence=0.5, threshold=0.5) is results
    assert demote_low_confidence_blockers(results, confidence=1.0, threshold=0.5) is results


def test_demote_low_confidence_blockers_preserves_existing_evidence() -> None:
    """Structured evidence merges — demotion never clobbers gate-owned evidence."""
    results = [
        GateCheckResult(
            gate_id="g_fail",
            passed=False,
            severity="blocker",
            details="boom",
            evidence={"offenders": ["col_a"], "count": 3},
        )
    ]
    demoted = demote_low_confidence_blockers(results, confidence=0.2, threshold=0.5)
    assert demoted[0].evidence is not None
    assert demoted[0].evidence["offenders"] == ["col_a"]
    assert demoted[0].evidence["count"] == 3
    assert demoted[0].evidence["demoted_from_severity"] == "blocker"


# ---------------------------------------------------------------------------
# Acceptance 1 — Ames-like low-confidence route (KC1): blocker -> warning
# ---------------------------------------------------------------------------
def test_ames_like_low_confidence_route_demotes_domain_blocker() -> None:
    """KC1 acceptance: housing data misrouted to accounting at conf 0.2 no longer hard-stops.

    Measured before the fix (KC1 §3 item 2, verbatim): ``missing_gl_or_voucher_id``
    failed at BLOCKER severity with "Dataset lacks any recognizable GL Account code,
    Voucher/JE ID (BELNR), or Invoice identifier column." and blocked modelling.
    """
    rows = _ames_like_rows()
    resp = ORCHESTRATOR.orchestrate(OrchestrationRequest(dataset_name="ames_like", rows=rows))

    # The measured misroute reproduces exactly: accounting, confidence 0.2.
    assert resp.routing_decision.primary_industry == IndustryType.ACCOUNTING
    assert resp.routing_decision.confidence == 0.2
    assert resp.routing_decision.confidence < DEMOTION_THRESHOLD

    missing = _gate(resp.primary_harness, "missing_gl_or_voucher_id")
    reason = low_confidence_demotion_reason(0.2)
    assert missing.passed is False  # the finding is preserved
    assert missing.severity == "warning"  # the hard stop is removed
    assert missing.details.startswith(
        "Dataset lacks any recognizable GL Account code, Voucher/JE ID (BELNR), "
        "or Invoice identifier column."
    )
    assert reason in missing.details
    assert missing.evidence is not None
    assert missing.evidence["demoted_from_severity"] == "blocker"
    assert missing.evidence["demotion_reason"] == reason
    assert missing.evidence["routing_confidence"] == 0.2
    assert missing.evidence["demotion_threshold"] == DEMOTION_THRESHOLD

    # No failing gate remains at blocker severity on this low-confidence route.
    assert not any(
        not g.passed and g.severity == "blocker"
        for g in resp.primary_harness.gate_results
    )

    # The gate CATALOG definition is untouched (blocker stays the domain's law;
    # only this low-confidence live result is demoted).
    catalog = {g.gate_id: g for g in resp.primary_harness.quality_gates}
    assert catalog["missing_gl_or_voucher_id"].severity == "blocker"

    # Derived artifacts stay in sync with the demoted results: the machine
    # checklist item and the rendered system prompt both carry the demotion.
    chk = next(
        i for i in resp.primary_harness.agent_checklist
        if i.item_id == "chk_gate_missing_gl_or_voucher_id"
    )
    assert chk.severity == "warning"
    assert reason in resp.primary_harness.system_prompt_directive
    assert "[FAILED] [WARNING]" in resp.primary_harness.system_prompt_directive


def test_ames_like_studio_check_exits_zero() -> None:
    """KC1 acceptance: ``studio check`` on the Ames-like CSV exits 0 (was 2).

    KC1 §3 item 3 measured EXIT CODE 2 (BLOCKED) on the real Ames data pre-fix.
    Post-fix the demoted gate keeps the dataset modellable, so the CLI gate
    returns 0 and the report still surfaces the demoted finding + reason.
    """
    from studio import cli
    from studio.notebook import CheckReport, check

    rows = _ames_like_rows()
    report = check(list(rows), target="SalePrice", name="ames_like")
    assert isinstance(report, CheckReport)
    assert report.ok is True
    issue = next(i for i in report.issues if i["id"] == "missing_gl_or_voucher_id")
    assert issue["severity"] == "warning"
    assert low_confidence_demotion_reason(0.2) in issue["title"]


def test_ames_like_check_cli_exit_code(tmp_path: Path) -> None:
    """End-to-end CLI: ``python -m studio.cli check --file ... --target SalePrice`` -> 0."""
    from studio import cli

    csv_path = _write_csv(tmp_path / "ames_like.csv", _ames_like_rows())
    rc = cli.main(["check", "--file", str(csv_path), "--target", "SalePrice"])
    assert rc == 0


def test_low_confidence_demotion_applies_to_forced_industry_routes() -> None:
    """Uniform rule: a forced industry takes its score as confidence (orchestrator policy).

    Forcing accounting on housing-like rows keeps confidence = scores['accounting'] = 0.2,
    so the demotion fires identically — the domain premise of a forced gate inherits
    the same measured uncertainty as an auto-routed one.
    """
    rows = _ames_like_rows()
    resp = ORCHESTRATOR.orchestrate(
        OrchestrationRequest(
            dataset_name="ames_like",
            rows=rows,
            force_industry=IndustryType.ACCOUNTING,
            include_secondary_perspectives=False,
        )
    )
    assert resp.routing_decision.confidence == 0.2
    missing = _gate(resp.primary_harness, "missing_gl_or_voucher_id")
    assert missing.passed is False
    assert missing.severity == "warning"
    assert low_confidence_demotion_reason(0.2) in missing.details


# ---------------------------------------------------------------------------
# Acceptance 2 — GMSC-like high-confidence route (KC2): NOTHING changes
# ---------------------------------------------------------------------------
def test_gmsc_like_high_confidence_route_is_completely_unchanged() -> None:
    """KC2 pin: banking at confidence 1.0 — every BNK severity identical before/after.

    "Before" is the raw harness build (the orchestrator adds nothing to it on
    high-confidence routes; the demotion proxy is never constructed), so the
    orchestrated payload's gate and finding severities must equal the raw build's
    tuple-for-tuple.
    """
    rows = _gmsc_like_rows()
    resp = ORCHESTRATOR.orchestrate(
        OrchestrationRequest(dataset_name="gmsc_credit", rows=rows)
    )
    assert resp.routing_decision.primary_industry == IndustryType.BANKING
    assert resp.routing_decision.confidence == 1.0  # KC2's measured confidence
    assert resp.routing_decision.confidence >= DEMOTION_THRESHOLD

    # Catalog severities pinned to the banking playbooks.
    expected_catalog_severity = {
        "BNK-GATE-01": "blocker",
        "BNK-GATE-02": "blocker",
        "BNK-GATE-03": "warning",
        "BNK-GATE-04": "warning",
        "BNK-GATE-05": "warning",
        "BNK-GATE-06": "info",
        "BNK-GATE-07": "warning",
    }
    assert {g.gate_id: g.severity for g in resp.primary_harness.quality_gates} == (
        expected_catalog_severity
    )
    # Frozen live results for this fixture (n/a gates report info, by harness
    # design) — every severity identical to the raw harness build below.
    assert [(g.gate_id, g.passed, g.severity) for g in resp.primary_harness.gate_results] == [
        ("BNK-GATE-01", True, "blocker"),
        ("BNK-GATE-02", True, "blocker"),
        ("BNK-GATE-03", True, "warning"),
        ("BNK-GATE-04", True, "warning"),
        ("BNK-GATE-05", True, "warning"),
        ("BNK-GATE-06", True, "info"),
        ("BNK-GATE-07", True, "info"),
    ]
    for gate in resp.primary_harness.gate_results:
        assert gate.evidence is None or "demotion_reason" not in gate.evidence

    # Before/after identity: orchestrated == raw harness build (KC2).
    raw_payload = BankingHarness().build_harness_payload(
        profile_tabular_data("gmsc_credit", rows), rows
    )
    assert [
        (g.gate_id, g.passed, g.severity) for g in resp.primary_harness.gate_results
    ] == [(g.gate_id, g.passed, g.severity) for g in raw_payload.gate_results]
    assert [
        (f.finding_id, f.severity) for f in resp.primary_harness.real_data_findings
    ] == [(f.finding_id, f.severity) for f in raw_payload.real_data_findings]


def test_gmsc_like_failing_banking_blocker_stays_blocker() -> None:
    """KC2 pin, strong form: a GENUINELY failing BNK blocker at conf 1.0 is NOT demoted.

    A negated credit_limit fires BNK-GATE-02 (non-negative principal/limit) on the
    high-confidence banking route; the demotion machinery must leave it exactly as
    the raw harness produced it, and ``studio check`` must still exit 2 — real
    blockers on confident routes keep their modelling-halt power.
    """
    from studio import cli

    rows = _gmsc_like_rows(negated_limit_index=17)
    resp = ORCHESTRATOR.orchestrate(
        OrchestrationRequest(dataset_name="gmsc_credit_flaw", rows=rows)
    )
    assert resp.routing_decision.primary_industry == IndustryType.BANKING
    assert resp.routing_decision.confidence >= DEMOTION_THRESHOLD

    gate02 = _gate(resp.primary_harness, "BNK-GATE-02")
    assert gate02.passed is False
    assert gate02.severity == "blocker"
    assert gate02.evidence is None or "demotion_reason" not in gate02.evidence

    raw_payload = BankingHarness().build_harness_payload(
        profile_tabular_data("gmsc_credit_flaw", rows), rows
    )
    raw_gate02 = next(g for g in raw_payload.gate_results if g.gate_id == "BNK-GATE-02")
    assert (gate02.passed, gate02.severity, gate02.details) == (
        raw_gate02.passed,
        raw_gate02.severity,
        raw_gate02.details,
    )

    # The CLI gate still reports a data problem (exit 2) on confident routes.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = _write_csv(Path(tmp) / "gmsc_credit_flaw.csv", rows)
        rc = cli.main(["check", "--file", str(csv_path), "--target", "SeriousDlqin2yrs"])
    assert rc == 2


# ---------------------------------------------------------------------------
# Edge — GENERAL fallback routes never demote
# ---------------------------------------------------------------------------
def test_general_fallback_route_is_never_demoted() -> None:
    """GENERAL is not a domain harness: its generic fallback gates keep their severities.

    The GENERAL fallback only fires when the router declines to claim a domain
    (all scores < min_confidence 0.20); its gates are generic data-quality checks,
    not domain-presupposed ones, so the demotion machinery must not touch them.
    """
    rows = [
        {"respondent_uid": "R1", "satisfaction_score": 4, "city_tier": "Tier1"},
        {"respondent_uid": "R2", "satisfaction_score": 5, "city_tier": "Tier2"},
    ]
    resp = ORCHESTRATOR.orchestrate(
        OrchestrationRequest(dataset_name="generic_survey_data", rows=rows)
    )
    assert resp.routing_decision.primary_industry == IndustryType.GENERAL
    for gate in resp.primary_harness.gate_results:
        assert gate.evidence is None or "demotion_reason" not in gate.evidence
        assert "domain gate demoted" not in gate.details
