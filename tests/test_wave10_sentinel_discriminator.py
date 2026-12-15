"""Wave 10 batch B, fix 3 — the dominant-value lint's 0-sentinel vs
legitimate-mode discriminator: two measured faces of ONE bug.

Face (a), KC14b Result 6 (docs/research/2026-practitioner-research/
kaggle-reality-check/KC14b_porto_sentinel_rerun.md): Porto's ps_car_12
carries 0.316 = sqrt(0.1) as its legitimate irrational modal value, and
``prep suggest`` proposed sentinel_to_null {"sentinals": [0.316227766],
"columns": ["ps_car_12"]} — a false positive. "The wave-3 lint's small-set
rule doesn't recognize 'continuous-looking' modes (it suppressed
ps_reg_01=0.9 correctly)."

Face (b), KC16 finding 2 (KC16_drivendata_pump_it_up.md): the 0-sentinel
REPAIR GAP — construction_year=0 / gps_height=0 / population=0 (~35% each
on Pump it Up) are 0-coded missingness the winners median-repaired
(matthew_brown_iowa [V]), yet ``prep suggest`` proposed nothing.

The fix: the route-(a) lint suppresses any flagged MODE that sits IN BAND
by the wave-8-B convention definition (in-band modes are never sentinels —
Porto's 0.316 case), with the closed documented-marker values exempt; and
a 0-dominant value on SEMANTIC-PRIOR columns (year/date, gps/lat/long,
population/count/amount) is a sentinel CANDIDATE that skips the lint and
proposes with the KC16 winners-repair citation.
"""

from __future__ import annotations

import math

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from studio.datalake import DataLake
from studio.prep_session import (
    PrepSession,
    _dominant_value_is_legit_code,
    _zero_sentinel_semantic_prior,
)

#: sqrt(0.1) — Porto's ps_car_12 modal value (KC14b Result 6), plus the
#: column's other sqrt-family support values (0.4 = sqrt(0.16), 0.5477 =
#: sqrt(0.3), ...): off every coarse code grid, yet a real measurement
#: scale, with the mode sitting INSIDE the support.
_SQRT_01 = math.sqrt(0.1)
_SQRT_SUPPORT = [
    0.1,
    0.4,
    math.sqrt(0.3),
    0.6,
    0.7,
    math.sqrt(0.7),
    0.9,
    1.0,
    math.sqrt(1.1),
]


def _ps_car_12_rows(n: int = 100) -> list[dict]:
    """Porto's ps_car_12 shape: the sqrt(0.1) mode on ~30% of rows (KC14b:
    the screen fired at >20% share) inside the sqrt-family support."""
    return [
        {
            "ps_car_12": _SQRT_01 if i % 10 < 3 else _SQRT_SUPPORT[(i * 7) % len(_SQRT_SUPPORT)],
            "target": i % 2,
        }
        for i in range(n)
    ]


def _pump_rows(n: int = 60) -> list[dict]:
    """The KC16 0-sentinel trio at the measured ~1/3 shares:
    construction_year = 0 on ~35% + real years 1960-2015; gps_height = 0 on
    ~35% (Tanzania's below-sea-level range included); population = 0 on
    ~35% + village sizes. Deterministic modular arithmetic only."""
    return [
        {
            "construction_year": 0 if i % 3 == 0 else 1960 + (i * 7 % 56),
            "gps_height": 0 if i % 3 == 1 else -63 + (i * 11 % 2823),
            "population": 0 if i % 3 == 2 else 1 + (i * 13 % 5000),
            "status_group": ["functional", "non functional", "functional needs repair"][i % 3],
        }
        for i in range(n)
    ]


def _findings_by_id(profile, rows):
    return {finding.finding_id: finding for finding in compute_sota_statistical_findings(profile, rows)}


def _sentinel_proposals(suggestions, value=None):
    return [
        suggestion
        for suggestion in suggestions
        if suggestion.get("action_id") == "sentinel_to_null"
        and (value is None or value in suggestion["params"]["sentinals"])
    ]


class TestSemanticPriorPredicate:
    def test_kc16_columns_qualify_and_porto_columns_do_not(self):
        assert _zero_sentinel_semantic_prior("construction_year")
        assert _zero_sentinel_semantic_prior("gps_height")
        assert _zero_sentinel_semantic_prior("population")
        assert _zero_sentinel_semantic_prior("amount_tsh")
        assert _zero_sentinel_semantic_prior("latitude")
        assert _zero_sentinel_semantic_prior("yr_built")
        # Porto's ps_* family and the campaign's legit-mode columns match nothing
        assert not _zero_sentinel_semantic_prior("ps_car_12")
        assert not _zero_sentinel_semantic_prior("role_rollup1")
        assert not _zero_sentinel_semantic_prior("num_mosquitos")
        # 'parameter' is not 'meter' — whole-token matching only
        assert not _zero_sentinel_semantic_prior("model_parameter")


class TestInBandModeLint:
    """The route-(a) lint's new in-band branch (KC14b face) + the pinned
    campaign evidence that must not move."""

    def test_ps_car_12_sqrt_mode_is_suppressed(self):
        """THE KC14b pin: 0.316 = sqrt(0.1) is the column's legitimate
        modal value INSIDE the support — the old small-set/grid rule let it
        through to a wrong proposal; the in-band convention band now
        recognizes it as a legit mode (True = the proposal is suppressed)."""
        rows = _ps_car_12_rows()
        assert _dominant_value_is_legit_code(rows, "ps_car_12", _SQRT_01)

    def test_ps_reg_01_grid_mode_still_suppressed(self):
        """KC14b's control: ps_reg_01's 0.9 mode on the 0.1 grid was
        correctly suppressed before and stays suppressed (the wave-3 path
        is untouched)."""
        rows = [
            {"ps_reg_01": 0.9 if i % 10 < 3 else round(0.1 * (i % 10), 1), "y": i % 2}
            for i in range(40)
        ]
        assert _dominant_value_is_legit_code(rows, "ps_reg_01", 0.9)

    def test_out_of_band_999_family_keeps_firing(self):
        """The wave-3 pins under the NEW branch order: 999.99 / capped 999
        sit OUT of band by the convention definition (>= 2 steps above the
        support top) and keep firing."""
        rows = [
            {"hpsa": 999.99 if i % 3 == 0 else 4.0 + i, "y": i % 2} for i in range(30)
        ]
        assert not _dominant_value_is_legit_code(rows, "hpsa", 999.99)
        rows = [
            {"rate": 999 if i < 9 else float(i % 31), "y": i % 2} for i in range(30)
        ]
        assert not _dominant_value_is_legit_code(rows, "rate", 999.0)

    def test_wide_support_out_of_band_keeps_firing(self):
        rows = [
            {"v": 5000.0 if i < 8 else float(i * 137), "y": i % 2} for i in range(30)
        ]
        assert not _dominant_value_is_legit_code(rows, "v", 5000.0)

    def test_amazon_like_in_band_code_mode_still_suppressed(self):
        """KC5 3.4's measured suppression: ROLE_ROLLUP_1=117961 at 65.7%
        is the mode inside the code support — suppressed under BOTH paths."""
        others = [117862, 118230, 290001, 300404]
        rows = [
            {
                "role_rollup1": 117961 if i < 20 else others[i % 4],
                "action": i % 2,
            }
            for i in range(30)
        ]
        assert _dominant_value_is_legit_code(rows, "role_rollup1", 117961.0)

    def test_documented_marker_in_band_keeps_firing(self):
        """The closed documented-marker exemption: a −1 marker sitting IN
        BAND on an off-grid continuous negative support (inside the
        convention band, where the new branch would otherwise suppress)
        keeps firing — Porto's −1 is exactly the convention the wave-7/8-B
        screen exists to catch."""
        support = [-math.sqrt(2.0), -math.sqrt(0.3), -math.sqrt(0.02), math.sqrt(0.2), math.sqrt(0.8)]
        rows = [
            {"ps_reg_03": -1.0 if i % 10 < 4 else support[i % len(support)], "y": i % 2}
            for i in range(40)
        ]
        assert not _dominant_value_is_legit_code(rows, "ps_reg_03", -1.0)


class TestKc14bFalsePositive:
    def test_real_flow_ps_car_12_gets_no_sentinel_proposal(self, tmp_path):
        """THE acceptance, real flow: on the ps_car_12-shaped data the CORE
        screen still FIRES (transparency — a >20% dominant value on a
        continuous column is worth a "confirm with the data owner" warning)
        but ``prep suggest`` proposes NO sentinel_to_null for it — the live
        KC14b false positive is dead."""
        lake = DataLake(root=tmp_path / "lake")
        rows = _ps_car_12_rows()
        lake.register_rows("porto_probe", rows, target="target")

        findings = _findings_by_id(*[profile_tabular_data("porto_probe", rows), rows])
        sentinel = findings.get("core_stat_sentinel_numeric_columns")
        assert sentinel is not None, "the screen keeps flagging (warning-level)"
        assert sentinel.metric_value["columns"][0]["column"] == "ps_car_12"

        suggestions = PrepSession(lake).suggest("porto_probe", limit=50)
        assert not _sentinel_proposals(suggestions), suggestions

    def test_crafted_kc14b_finding_yields_no_proposal(self, tmp_path):
        """The exact live shape KC14b recorded —
        sentinel_to_null {"sentinals": [0.316227766], ["ps_car_12"]} —
        must no longer be proposed even when the finding claims it."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("porto_probe", _ps_car_12_rows(), target="target")
        crafted = {
            "findings": [
                {
                    "finding_id": "core_stat_sentinel_numeric_columns",
                    "severity": "warning",
                    "metric_name": "sentinel_numeric_share",
                    "metric_value": {
                        "columns": [
                            {
                                "column": "ps_car_12",
                                "value": 0.31622776601683794,
                                "share": 0.3,
                                "rows": 100,
                                "evidence": "continuous-looking stats",
                            }
                        ],
                        "threshold": 0.2,
                        "worst_sentinel_ratio": 0.3,
                    },
                    "recommended_action": (
                        "Confirm with the data owner whether the dominant value encodes "
                        "'unknown'; if so, recode it to an explicit null."
                    ),
                }
            ],
            "gates": [],
            "primary_harness": {},
        }
        original = lake.run_harness
        lake.run_harness = lambda name, **kwargs: crafted
        try:
            suggestions = PrepSession(lake).suggest("porto_probe", limit=50)
        finally:
            lake.run_harness = original
        assert not _sentinel_proposals(suggestions), suggestions


class TestKc16ZeroSentinelRepairGap:
    def test_screen_flags_the_kc16_trio_with_zero_sentinel_evidence(self):
        """The sota_stats 9b extension: the 0-dominant semantic-prior trio
        is flagged with the zero-sentinel evidence string (before the fix,
        exact zeros were skipped by construction — "the repair gap")."""
        rows = _pump_rows()
        profile = profile_tabular_data(
            "pump_it_up", rows, metadata={"target_column": "status_group"}
        )
        findings = _findings_by_id(profile, rows)
        sentinel = findings["core_stat_sentinel_numeric_columns"]
        flagged = {entry["column"]: entry for entry in sentinel.metric_value["columns"]}
        assert set(flagged) == {"construction_year", "gps_height", "population"}
        for entry in flagged.values():
            assert entry["value"] == 0.0
            assert entry["evidence"] == "zero-sentinel on semantic-prior column"

    def test_prep_suggest_proposes_the_zero_repair_with_the_citation(self, tmp_path):
        """THE acceptance: a KC16-shaped construction_year (0 on ~35% + years
        1960-2015) — with gps_height and population beside it — now gets the
        sentinel_to_null proposal WITH the measured KC16 winners-repair
        citation; before the fix `prep suggest` proposed nothing."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("pump_it_up", _pump_rows(), target="status_group")

        suggestions = PrepSession(lake).suggest("pump_it_up", limit=50)
        proposals = _sentinel_proposals(suggestions, 0)
        assert len(proposals) == 1, "one grouped zero-repair proposal (the KC2 grouping contract)"
        proposal = proposals[0]
        assert set(proposal["params"]["columns"]) == {
            "construction_year",
            "gps_height",
            "population",
        }
        assert proposal["params"]["sentinals"] == [0]
        reason = proposal["reason"]
        assert "KC16" in reason
        assert "matthew_brown_iowa" in reason, "the measured winners-repair citation"
        assert "core_stat_sentinel_numeric_columns" in reason

        # determinism: the same suggestion on a re-run
        again = PrepSession(lake).suggest("pump_it_up", limit=50)
        assert _sentinel_proposals(again, 0) == [proposal]

    def test_zero_mode_on_bounded_scale_is_not_flagged(self):
        """The KC1 ordinal-mode guard holds INSIDE the new route: a bounded
        count scale's 0-mode (bedroom_count 0-8) is an ordinal mode whatever
        the name promises — the KC16 columns are all WIDE-range columns."""
        rows = [
            {
                "bedroom_count": 0 if i % 3 == 0 else i % 8,
                "year_built": 1900 + (i % 100),
            }
            for i in range(40)
        ]
        profile = profile_tabular_data("housing_probe", rows)
        findings = _findings_by_id(profile, rows)
        sentinel = findings.get("core_stat_sentinel_numeric_columns")
        flagged = {
            entry["column"] for entry in (sentinel.metric_value["columns"] if sentinel else [])
        }
        assert "bedroom_count" not in flagged

    def test_zero_mode_without_semantic_prior_stays_with_zero_inflation(self):
        """A 0-dominant column WITHOUT the semantic prior keeps the old
        contract: exact zeros stay with the zero-inflation screen — the
        prior is the only thing that qualifies a 0 as a sentinel candidate."""
        rows = [
            {"ps_car_12": 0.0 if i % 10 < 7 else float(i % 17), "y": i % 2}
            for i in range(60)
        ]
        profile = profile_tabular_data("porto_zeros", rows)
        findings = _findings_by_id(profile, rows)
        assert "core_stat_sentinel_numeric_columns" not in findings
        assert "core_stat_zero_inflation" in findings
