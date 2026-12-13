"""Fix wave 7 — the SCREENS batch: two measured gaps from the competition
campaign (KC14 Porto / Santander CTP), closed as deterministic screens with a
positive control AND a negative control each — KC12's two-sided calibration
rule (a screen that fires must fire on the measured positive and stay silent
on the measured control; KC3's kill-test discipline: "Santander-2016 as the
control (measured: passes), 2019 CTP as the positive").

1. Convention-aware sentinel detection (KC14 Porto: "the famous −1=missing
   convention — 13 carrier columns, 846,458 cells, one at 69.1% — the
   sentinel screen flagged 2 columns (1 real −1 cell + 1 zero-cell), MISSING
   12/13 carriers"), REWORKED in wave 8 batch B after the W4-B real-Porto
   re-run measured the wave-7 form FAIL on real data: only 2 of 13 real
   carriers clear a >20% per-column bar (ps_car_03_cat 69.09%, ps_car_05_cat
   44.78%), ps_reg_03 misses at 18.10%, and the remaining 10 sit below 20%
   each — the wave-7 screen fired on NOTHING, and its unit fixture ("8
   carriers at 30-70% each") encoded a Porto that does not exist. The
   wave-8 rule is VALUE-CENTRIC: the SAME out-of-band marker value present
   at >=1% share in >=3 columns — the VALUE's cross-column presence, not
   each column's dominance — and once a value fires, EVERY out-of-band
   carrier joins the finding down to a single cell (Porto's ps_car_12
   carries exactly one −1 cell). ``core_stat_sentinel_convention`` fires ONE
   warning per convention value naming the value, every carrier and the
   total affected-cell share, and prep suggest wires it into
   sentinel_to_null with the value pre-filled on all carriers (after the
   documented-family route, so KC2's [96, 98] recovery never degrades to
   the single extreme marker). Negative controls pin the FP discipline:
   below-1% scattered sentinels never convene 3 witnesses, scattered
   1-2-column sentinels stay below the >=3-column bar, agreeing ordinal
   modes (KC1: OverallCond=5 / BedroomAbvGr=3 never agree on one value),
   binary high levels, bipolar scale extremes and zero modes all stay
   silent — and the existing per-column sentinel screens keep their
   measured behavior byte-for-byte (on the Porto shape they stay silent:
   the bounded-integer-scale guard that produced the 12/13 miss is
   deliberately untouched).

2. Row-level synthetic-row detection (KC14 CTP: "50.00% of test rows have
   ZERO unique values; perfectly separable at AUROC 1.0000 by a row-level
   unique-hit count ... invisible to every column-based screen"; KC3: the
   panel rejected a COLUMN-level uniqueness screen — this is the ROW-level
   form, and psilogram's confession is the deployment warning). Per row,
   count how many of its values are unique within their column; >=5% of rows
   at <=1 hits on uniqueness-carrying terrain -> WARNING; a declared
   train/test partition (profile.metadata['train_test_partition_column'])
   adds the distributional-shift mode (>=10pp low-hit-share delta between
   the sides). The 2016-control shape — many zero-hit rows but no
   uniqueness-carrying cluster (KC3 measured 22.82% zero-hit rows at mean
   2.64 unique-hits per row, train 2.64 vs test 2.65) — stays silent: the
   terrain guard encodes the measured control.
"""

from __future__ import annotations

from typing import Any

import pytest

from libs.harness_core.profiler import profile_tabular_data
from libs.harness_core.sota_stats import compute_sota_statistical_findings
from studio.datalake import DataLake
from studio.prep_session import PrepSession


def _findings_by_id(profile, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {f.finding_id: f for f in compute_sota_statistical_findings(profile, rows)}


# ---------------------------------------------------------------------------
# Fixtures — the measured shapes, deterministically (modular arithmetic only)
# ---------------------------------------------------------------------------

#: The 13 REAL Porto Seguro −1 carriers, in dataset column order (W4-B Porto
#: re-run on the real mirror measured exactly these columns carrying the
#: −1=missing convention), with the MEASURED per-carrier −1 cell counts per
#: 10,000 rows: ps_car_03_cat 69.09%, ps_car_05_cat 44.78%, ps_reg_03
#: 18.10%, ps_car_14 7.17%, ps_car_07_cat 1.93%, ps_car_09_cat 1.56%,
#: ps_ind_05_cat 0.98%, ps_ind_02_cat 0.04%, ps_car_01_cat 0.02%,
#: ps_ind_04_cat / ps_car_02_cat / ps_car_11 0.01% each, and ps_car_12
#: exactly ONE cell — the measured profile the wave-7 fixture ("8 carriers
#: at 30-70% each") invented away: 2 high, 1 mid (18.10%, just under the
#: old >20% bar), 10 low. Only 2 of 13 clear >20% — the W4-B FAIL.
PORTO_CARRIER_COLUMNS = (
    "ps_ind_02_cat",
    "ps_ind_04_cat",
    "ps_ind_05_cat",
    "ps_reg_03",
    "ps_car_01_cat",
    "ps_car_02_cat",
    "ps_car_03_cat",
    "ps_car_05_cat",
    "ps_car_07_cat",
    "ps_car_09_cat",
    "ps_car_11",
    "ps_car_12",
    "ps_car_14",
)
#: −1 cells per carrier per 10,000 rows (the measured shares above).
PORTO_CARRIER_COUNTS = (4, 1, 98, 1810, 2, 1, 6909, 4478, 193, 156, 1, 1, 717)
#: Multiplicative scatter strides (odd, not divisible by 5 — coprime to
#: 10,000/1,000/200/20 alike): (i + j) * stride mod n is a bijection, so each
#: carrier gets EXACTLY its measured cell count with the sentinels scattered
#: across the rows instead of stacked on row 0 (a prefix block puts every
#: single-cell carrier on row 0 and fakes a uniqueness-carrying "normal
#: cluster" for the 9f screen).
PORTO_CARRIER_STRIDES = (7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37)


def _porto_rows(n: int = 10000) -> list[dict[str, Any]]:
    """Porto Seguro's MEASURED shape (W4-B re-run): the 13 real carrier
    columns holding the −1=missing convention at the real share profile —
    2 high (69.09%, 44.78%), 1 mid (ps_reg_03 at 18.10%, the carrier that
    missed the old >20% bar by 1.9 points), 10 low (7.17% down to
    ps_car_12's single cell) — next to a clean age column and the target.
    The carriers are bounded-integer code columns (values 1-20 here;
    Porto's real cat codes are 0-100 small ints), exactly the terrain
    inside every per-column sentinel guard, which is how the real run
    missed 12/13 of them. Cell counts scale linearly with n (never below
    one cell, so all 13 carriers exist at every n); at the default n=10,000
    the per-carrier counts are the measured profile exactly. Deterministic
    modular arithmetic only, no RNG."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {"target": 1 if i % 7 == 0 else 0}
        for j, column in enumerate(PORTO_CARRIER_COLUMNS):
            sentinel_count = max(1, PORTO_CARRIER_COUNTS[j] * n // 10000)
            row[column] = (
                -1
                if ((i + j) * PORTO_CARRIER_STRIDES[j]) % n < sentinel_count
                else 1 + ((i + 3 * j) % 20)
            )
        row["age_years"] = 21.0 + (i % 1009)
        rows.append(row)
    return rows


def _low_share_carrier_rows(n: int = 200) -> list[dict[str, Any]]:
    """The W4-B regression core in miniature: three columns sharing an
    out-of-band −1 at just 2% each — far below every per-column dominance
    bar (11 of the 13 real Porto carriers sit below 20%) but comfortably
    above the 1% presence bar. Under the wave-7 rule this shape fired on
    NOTHING; the value-centric rule must fire on it."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "low_a": -1 if (i * 7) % n < 4 else 1 + (i % 9),
                "low_b": -1 if (i * 9) % n < 4 else 1 + ((i + 1) % 9),
                "low_c": -1 if (i * 11) % n < 4 else 1 + ((i + 2) % 9),
                "clean_rate": 5.0 + (i % 97) / 7.0,
                "target": i % 3,
            }
        )
    return rows


def _below_min_share_rows(n: int = 200) -> list[dict[str, Any]]:
    """The bar is still a bar: three columns sharing an out-of-band −1 at
    0.5% each (a single cell in 200 rows) never convene the >=3 witnesses
    the convention needs — scattered single-cell coincidences stay out (a
    lower bar would let noise convene conventions; 1% is the measured
    floor). The +j offset scatters each column's single cell onto its own
    row (a shared row would hand the 9f screen a fake 'normal cluster')."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "tiny_a": -1 if ((i + 0) * 7) % n < 1 else 1 + (i % 9),
                "tiny_b": -1 if ((i + 1) * 9) % n < 1 else 1 + ((i + 1) % 9),
                "tiny_c": -1 if ((i + 2) * 11) % n < 1 else 1 + ((i + 2) % 9),
                "clean_rate": 5.0 + (i % 97) / 7.0,
                "target": i % 3,
            }
        )
    return rows


def _rational_mode_rows(n: int = 60) -> list[dict[str, Any]]:
    """KC13/KC14's rational-fraction mode control (W4-A Prudential terrain):
    three columns dominated by the SAME in-band fraction 3/13 — a real
    mode of a real fraction scale, not a marker. The marker qualification
    (out-of-band only) is share-independent, so the value-centric rule must
    stay silent on it no matter how dominant the mode is."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "frac_alpha": 3 / 13 if i % 13 < 8 else (i % 12) / 13.0,
                "frac_beta": 3 / 13 if i % 13 < 8 else ((i + 1) % 12) / 13.0,
                "frac_gamma": 3 / 13 if i % 13 < 8 else ((i + 2) % 12) / 13.0,
                "target": i % 5,
            }
        )
    return rows


#: 17 carrier columns at 2% each — above the 16-entry naming cap. Strides all
#: coprime to 200 (odd, not divisible by 5), so each column keeps exactly
#: its 4 sentinel cells.
WIDE_CONVENTION_STRIDES = (7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39, 41, 43, 47)


def _wide_convention_rows(n: int = 200) -> list[dict[str, Any]]:
    """Scope-discipline shape: 17 columns sharing one out-of-band −1 at 2%
    each — one more than the 16-entry metric_value naming cap. The finding
    must name 16 and count the rest in the message (a 13-carrier Porto fits
    the cap whole)."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {"target": i % 3}
        for j, stride in enumerate(WIDE_CONVENTION_STRIDES):
            row[f"carrier_{j:02d}"] = -1 if (i * stride) % n < 4 else 1 + ((i + j) % 9)
        rows.append(row)
    return rows


GMSC_DELINQUENCY_COLUMNS = (
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
)


def _gmsc_rows(n: int = 60) -> list[dict[str, Any]]:
    """GMSC-shaped: the documented 96/98 delinquency-marker family as the
    DOMINANT out-of-band value in all three count columns (98 at 30%, 96 at
    10%, real counts 0-13 elsewhere) — the same cross-column pattern as
    Porto's −1, which is why the convention screen treats the family as one
    mechanism."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {"target": 1 if i % 15 == 0 else 0}
        for j, column in enumerate(GMSC_DELINQUENCY_COLUMNS):
            if (i + j) % 10 < 3:
                row[column] = 98
            elif (i + j) % 10 == 3:
                row[column] = 96
            else:
                row[column] = (i + 2 * j) % 14
        row["age"] = 21 + (i % 40)
        row["monthly_income"] = 2000.0 + 37.0 * (i % 50)
        rows.append(row)
    return rows


def _hpsa_rows(n: int = 60) -> list[dict[str, Any]]:
    """The HPSA 999.99 default family in three columns — the fixture where
    the OLD per-column sentinel screen and the NEW convention screen must
    fire together (independently)."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "hpsa_score": 999.99 if i % 3 == 0 else 4.0 + i,
                "air_hpsa": 999.99 if i % 4 == 0 else 2.0 + i,
                "water_hpsa": 999.99 if i % 5 < 2 else 3.0 + i,
                "target": i % 2,
            }
        )
    return rows


def _scattered_rows(n: int = 40) -> list[dict[str, Any]]:
    """Scattered UNRELATED sentinels in 1-2 columns (a 999 cap, a −7 marker)
    next to clean columns — below the >=3-column bar, no convention."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "capped_rate": 999.0 if i % 5 < 2 else float((i * 7) % 101),
                "negative_marker": -7.0 if i % 4 == 0 else float(1 + i % 9),
                "unit_price": 5.0 + (i * 37 % 100) / 7.0,
            }
        )
    return rows


def _agreeing_modes_rows(n: int = 60) -> list[dict[str, Any]]:
    """The FP-discipline control: ordinal modes that DO agree on one value
    across >=3 columns — three 3-level flags dominated by their top step,
    three Likert scales dominated by 5, three bipolar scales dominated by
    −2 — every one of them in-band/adjacent by construction, none a
    convention candidate."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                # top-step 2 at 60% in all three flags: adjacent (gap 1) -> out
                "flag_alpha": 2 if i % 5 < 3 else i % 2,
                "flag_beta": 2 if i % 5 < 3 else (i + 1) % 2,
                "flag_gamma": 2 if i % 5 < 3 else i % 2,
                # Likert top 5 at 30% in all three scales: adjacent (gap 1)
                "satisfaction_scale": 5 if i % 10 < 3 else 1 + (i % 4),
                "service_scale": 5 if i % 10 < 3 else 1 + ((i + 1) % 4),
                "value_scale": 5 if i % 10 < 3 else 1 + ((i + 2) % 4),
                # bipolar floor −2 at 30%: support contains −1 (negative) and
                # the marker is adjacent -> not a negative-below-support marker
                "agreement_a": -2.0 if i % 10 < 3 else -1.0 + (i % 4),
                "agreement_b": -2.0 if i % 10 < 3 else -1.0 + ((i + 1) % 4),
                "agreement_c": -2.0 if i % 10 < 3 else -1.0 + ((i + 2) % 4),
            }
        )
    return rows


def _zero_mode_rows(n: int = 60) -> list[dict[str, Any]]:
    """Three count columns dominated by exact 0 at 64% — zeros stay with the
    zero-inflation screen (as in the per-column sentinel screen), never a
    convention candidate."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "claims_count": 0 if i % 25 < 16 else 1 + (i % 3),
                "tickets_count": 0 if i % 25 < 16 else 1 + ((i + 1) % 3),
                "visits_count": 0 if i % 25 < 16 else 1 + ((i + 2) % 3),
            }
        )
    return rows


def _ctp_rows(n_rows: int = 30, n_synthetic: int = 6, n_features: int = 10) -> list[dict[str, Any]]:
    """KC14 CTP's measured shape: a block of rows whose every value is drawn
    from shared per-column pools (so no value is ever unique within its
    column) next to real rows whose float values are unique per column — the
    row-level unique-hit count separates them exactly (the AUROC 1.0000
    feature). The pool pattern ((i%3) + (i//3)*2j) % 3 gives each pool value
    exactly two carriers per column while keeping all synthetic rows
    distinct (the real fake block was pool-sampled, not duplicated)."""
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        row: dict[str, Any] = {"target": 1 if i % 9 == 0 else 0}
        for j in range(n_features):
            name = f"var_{j + 1}"
            if i < n_synthetic:
                row[name] = 1000.0 + j + ((i % 3) + (i // 3) * 2 * j) % 3
            else:
                row[name] = (i - n_synthetic) * n_features + j + 0.5
        rows.append(row)
    return rows


def _ctp_partition_rows(n_per_side: int = 30, n_synthetic: int = 9) -> list[dict[str, Any]]:
    """The CTP shape WITH declared train/test partitions (KC14: the fake
    block lives in the TEST half): 9 of the 30 test rows are pool-sampled,
    the train side is clean."""
    rows: list[dict[str, Any]] = []
    for i in range(2 * n_per_side):
        side = "test" if i < n_per_side else "train"
        row: dict[str, Any] = {"sample_split": side, "target": 1 if i % 9 == 0 else 0}
        for j in range(10):
            if side == "test" and i < n_synthetic:
                row[f"var_{j + 1}"] = 1000.0 + j + ((i % 3) + (i // 3) * 2 * j) % 3
            else:
                row[f"var_{j + 1}"] = float(i * 10 + j) + 0.5
        rows.append(row)
    return rows


def _santander_2016_control_rows(n: int = 60) -> list[dict[str, Any]]:
    """KC3 §3.5b's measured 2016 Santander control, scaled: mostly-repeat
    count columns (every value repeats within its column) plus two columns
    whose values are unique for only a quarter of the rows — 75% of rows sit
    at ZERO unique hits, but the 'normal cluster' carries only 2 hits (the
    real 2016 data measured 22.82% zero-hit rows at 2.64 mean hits per row,
    train 2.64 vs test 2.65). No uniqueness-carrying terrain -> the screen
    must stay silent on exactly the dataset the panel's kill test named."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {"target": 1 if i % 11 == 0 else 0}
        for j in range(18):
            row[f"saldo_var_{j + 1}"] = float((i + j) % 6)
        for j in (18, 19):
            # unique only on rows i%4==0 (15 of 60): the 'normal' cluster
            # tops out at 2 hits — far below the terrain bar (max(3, 25% of
            # 20 columns) = 5).
            row[f"saldo_var_{j + 1}"] = float(i * 13 + j) if i % 4 == 0 else float((i + j) % 5)
        rows.append(row)
    return rows


# ===========================================================================
# Fix 1 — convention-aware sentinel detection (core_stat_sentinel_convention)
# ===========================================================================


def test_sentinel_convention_fires_on_porto_shaped_fixture() -> None:
    """The W4-B Porto acceptance: the 13 REAL carrier columns at the MEASURED
    share profile (69.09%, 44.78%, 18.10%, then 10 low carriers down to
    ps_car_12's single cell — only 2 of 13 clear a >20% bar, the shape the
    wave-7 screen whiffed on) produce ONE warning naming the value −1, all
    13 carriers, and the total affected-cell share — the value-centric
    rework closes the real-data FAIL the 30-70% fixture hid."""
    rows = _porto_rows()  # n=10,000: the measured counts exactly
    profile = profile_tabular_data("porto_conv", rows, metadata={"target_column": "target"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_sentinel_convention"]
    assert finding.severity == "warning"
    metric = finding.metric_value
    assert metric["convention_value"] == -1.0
    assert metric["column_count"] == 13
    # 6 carriers clear the 1% presence bar as witnesses; the other 7 join
    # as members at any nonzero share (Porto's real 0.98%-and-below tier).
    assert metric["witness_column_count"] == 6
    assert metric["min_share"] == pytest.approx(0.01)
    assert metric["min_columns"] == 3
    flagged = {entry["column"]: entry for entry in metric["columns"]}
    assert set(flagged) == set(PORTO_CARRIER_COLUMNS)
    # The MEASURED share profile, carrier by carrier (W4-B re-run).
    assert flagged["ps_car_03_cat"]["share"] == pytest.approx(0.6909)
    assert flagged["ps_car_05_cat"]["share"] == pytest.approx(0.4478)
    assert flagged["ps_reg_03"]["share"] == pytest.approx(0.1810)
    assert flagged["ps_car_14"]["share"] == pytest.approx(0.0717)
    assert flagged["ps_car_07_cat"]["share"] == pytest.approx(0.0193)
    assert flagged["ps_car_09_cat"]["share"] == pytest.approx(0.0156)
    assert flagged["ps_ind_05_cat"]["share"] == pytest.approx(0.0098)  # below the bar, still a member
    assert flagged["ps_car_12"]["share"] == pytest.approx(0.0001)  # the single measured cell
    # Total affected-cell share: 14,371 sentinel cells of 130,000 carrier
    # values (11.05%, stored rounded to 4dp as everywhere else).
    assert metric["affected_cells"] == 14371
    assert metric["affected_cell_share"] == pytest.approx(round(14371 / 130000, 4))
    # The finding names the value, every carrier and the measured citations.
    assert "-1" in finding.interpretation
    for column in PORTO_CARRIER_COLUMNS:
        assert column in finding.interpretation
    assert "846,458" in finding.interpretation  # the KC14 measured shape
    assert "12/13" in finding.interpretation
    assert "69.09%" in finding.interpretation  # the W4-B measured FAIL
    assert "44.78%" in finding.interpretation
    assert "18.10%" in finding.interpretation
    assert set(finding.affected_columns) == set(PORTO_CARRIER_COLUMNS)


def test_sentinel_convention_fires_on_gmsc_shaped_96_98_family() -> None:
    """The GMSC acceptance: the 96/98 family is the same pattern — the
    extreme out-of-band marker (98) shared by >=3 columns fires the
    convention screen. 96 never convenes its own convention: within these
    columns it sits IN BAND relative to 98 (the support of the other values
    includes 98), so the marker-qualification guard — which is
    share-independent — keeps it out at any bar; the family fires as one
    convention through its extreme value, and the documented-family prep
    route is what recovers the full [96, 98] pair (see the wiring tests)."""
    rows = _gmsc_rows(60)
    profile = profile_tabular_data("gmsc_conv", rows, metadata={"target_column": "target"})
    conventions = [
        finding
        for finding in compute_sota_statistical_findings(profile, rows)
        if finding.finding_id == "core_stat_sentinel_convention"
    ]
    assert len(conventions) == 1  # exactly one convention: the 98 family
    finding = conventions[0]
    assert finding.metric_value["convention_value"] == 98.0
    # Carriers sort by share desc then name (the 9b convention), all three
    # share 0.3: the sorted-by-name delinquency trio.
    assert set(entry["column"] for entry in finding.metric_value["columns"]) == set(
        GMSC_DELINQUENCY_COLUMNS
    )
    assert finding.metric_value["column_count"] == 3
    assert finding.metric_value["witness_column_count"] == 3


def test_sentinel_convention_fires_on_low_share_carriers_without_dominance() -> None:
    """The W4-B regression core: three columns sharing an out-of-band −1 at
    2% each — no column is dominant, none would clear any per-column
    dominance bar (11 of 13 real Porto carriers sit below 20%) — fire the
    value-centric convention. Presence, not dominance, is the signal."""
    rows = _low_share_carrier_rows(200)
    profile = profile_tabular_data("low_share", rows, metadata={"target_column": "target"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_sentinel_convention"]
    assert finding.metric_value["convention_value"] == -1.0
    assert finding.metric_value["column_count"] == 3
    assert finding.metric_value["witness_column_count"] == 3
    assert {entry["column"] for entry in finding.metric_value["columns"]} == {
        "low_a",
        "low_b",
        "low_c",
    }
    # The per-column screens stay silent on the very same rows: 2% clears
    # none of their dominance bars — the value-centric rule is the only
    # witness for the real Porto tier the wave-7 screen missed.
    assert "core_stat_sentinel_numeric_columns" not in findings
    assert "core_stat_sentinel_string_columns" not in findings


def test_sentinel_convention_silent_below_the_one_percent_bar() -> None:
    """The presence bar is a floor, not a formality: the same three-column
    out-of-band shape at 0.5% each (single cells) never convenes the >=3
    witnesses — the 1% bar keeps scattered single-cell coincidences out
    while Porto's real mid-tier carriers (1.56% and up) still qualify."""
    rows = _below_min_share_rows(200)
    profile = profile_tabular_data("tiny_share", rows, metadata={"target_column": "target"})
    assert "core_stat_sentinel_convention" not in _findings_by_id(profile, rows)


def test_sentinel_convention_names_sixteen_and_counts_the_rest() -> None:
    """Scope discipline: a 17-carrier convention — one above the 16-entry
    metric_value naming cap — lists 16 carriers in the columns field and
    counts the rest in the interpretation ('+1 more'), while a 13-carrier
    Porto (the flagship test above) fits the cap whole."""
    rows = _wide_convention_rows(200)
    profile = profile_tabular_data("wide_conv", rows, metadata={"target_column": "target"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_sentinel_convention"]
    metric = finding.metric_value
    assert metric["column_count"] == 17
    assert len(metric["columns"]) == 16  # the existing naming cap, held at 16
    assert metric["witness_column_count"] == 17
    assert metric["convention_value"] == -1.0
    assert "+1 more" in finding.interpretation
    assert len(finding.affected_columns) == 17  # the full carrier list, uncapped


def test_sentinel_convention_is_deterministic() -> None:
    """Byte-identical on recompute (the wave-3/5 determinism convention) —
    the wide fixture exercises every tiebreak: 17 carriers all at the same
    2% share sort by column name."""
    rows = _wide_convention_rows(200)
    profile = profile_tabular_data("wide_det", rows, metadata={"target_column": "target"})
    first = compute_sota_statistical_findings(profile, rows)
    second = compute_sota_statistical_findings(profile, rows)
    assert first == second


def test_sentinel_convention_silent_on_in_band_rational_fraction_modes() -> None:
    """KC13/KC14's 3/13 rational-fraction mode: three columns dominated by
    the same IN-BAND fraction (a mode of a real fraction scale) never fire —
    the marker qualification (out-of-band only) is share-independent, so the
    wave-8 low bar does not change the answer (W4-A's Prudential re-run
    measured these guards holding)."""
    rows = _rational_mode_rows(60)
    profile = profile_tabular_data("rational_modes", rows, metadata={"target_column": "target"})
    assert "core_stat_sentinel_convention" not in _findings_by_id(profile, rows)


def test_sentinel_convention_silent_below_the_three_column_bar() -> None:
    """Scattered unrelated sentinels in 1-2 columns stay below the
    >=3-column bar: no convention finding (the per-column screen still fires
    on its own — the two screens are independent)."""
    rows = _scattered_rows(40)
    profile = profile_tabular_data("scattered", rows)
    findings = _findings_by_id(profile, rows)
    assert "core_stat_sentinel_convention" not in findings
    # Independence control: the OLD per-column screen still catches the
    # single-column 999 cap on the very same rows.
    assert "core_stat_sentinel_numeric_columns" in findings


def test_sentinel_convention_silent_on_agreeing_ordinal_modes() -> None:
    """FP discipline: three flags agreeing on their top step, three Likert
    scales agreeing on 5 and three bipolar scales agreeing on −2 are ordinal
    modes, not conventions — adjacency (gap < 2) and the negative-support
    rule keep them all out."""
    rows = _agreeing_modes_rows(60)
    profile = profile_tabular_data("agreeing_modes", rows)
    assert "core_stat_sentinel_convention" not in _findings_by_id(profile, rows)


def test_sentinel_convention_silent_on_zero_modes_zero_inflation_unchanged() -> None:
    """Exact zeros stay with the zero-inflation screen: three 0-dominated
    count columns produce no convention finding, and the zero-inflation
    screen fires exactly as before (existing screens unchanged)."""
    rows = _zero_mode_rows(60)
    profile = profile_tabular_data("zero_modes", rows)
    findings = _findings_by_id(profile, rows)
    assert "core_stat_sentinel_convention" not in findings
    assert "core_stat_zero_inflation" in findings


def test_numeric_sentinel_screen_unchanged_convention_fires_independently() -> None:
    """The 999.99 family in three columns fires BOTH the old per-column
    screen (unchanged, fractional magnitude) and the new convention screen —
    and on the Porto shape the old screen stays silent exactly as measured
    (the bounded-integer-scale guard that produced the 12/13 miss is
    deliberately untouched)."""
    hpsa = _hpsa_rows(60)
    hpsa_profile = profile_tabular_data("hpsa_both", hpsa, metadata={"target_column": "target"})
    hpsa_findings = _findings_by_id(hpsa_profile, hpsa)
    assert "core_stat_sentinel_numeric_columns" in hpsa_findings
    convention = hpsa_findings["core_stat_sentinel_convention"]
    assert convention.metric_value["convention_value"] == pytest.approx(999.99)
    assert convention.metric_value["column_count"] == 3

    porto = _porto_rows(1000)
    porto_profile = profile_tabular_data("porto_only", porto, metadata={"target_column": "target"})
    porto_findings = _findings_by_id(porto_profile, porto)
    # The measured miss mechanism, preserved: the per-column screen is
    # silent on the bounded-integer Porto carriers while the convention
    # screen catches all 13.
    assert "core_stat_sentinel_numeric_columns" not in porto_findings
    assert "core_stat_sentinel_convention" in porto_findings


def test_sentinel_convention_row_guard_keeps_small_fixtures_silent() -> None:
    """The usual 25-row guard tier: a 20-row Porto-shaped fixture (and a
    20-row CTP-shaped one) never reaches either new screen."""
    porto = _porto_rows(20)
    profile = profile_tabular_data("porto_small", porto, metadata={"target_column": "target"})
    assert "core_stat_sentinel_convention" not in _findings_by_id(profile, porto)
    ctp = _ctp_rows(20, n_synthetic=4)
    ctp_profile = profile_tabular_data("ctp_small", ctp, metadata={"target_column": "target"})
    assert "core_stat_synthetic_row_signature" not in _findings_by_id(ctp_profile, ctp)


# ===========================================================================
# Fix 2 — row-level synthetic-row detection (core_stat_synthetic_row_signature)
# ===========================================================================


def test_synthetic_row_signature_fires_on_ctp_shaped_fixture() -> None:
    """The KC14 CTP acceptance: 20% of rows with all-repeated values fire
    the screen with the correct share and the measured citations."""
    rows = _ctp_rows(30, n_synthetic=6)
    profile = profile_tabular_data("ctp_conv", rows, metadata={"target_column": "target"})
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_synthetic_row_signature"]
    assert finding.severity == "warning"
    metric = finding.metric_value
    assert metric["low_hit_rows"] == 6
    assert metric["low_hit_share"] == pytest.approx(0.2)
    assert metric["modes"] == ["single_table"]
    assert metric["partition_analysis"] is None
    assert "20.0%" in finding.interpretation
    assert "50.00%" in finding.interpretation
    assert "AUROC 1.0000" in finding.interpretation
    assert "psilogram" in finding.interpretation
    assert "2.64" in finding.interpretation  # the KC3 2016-control citation


def test_synthetic_row_signature_silent_on_clean_rows() -> None:
    """A clean fixture with no synthetic rows: every row uniqueness-rich ->
    silent."""
    rows = _ctp_rows(30, n_synthetic=0)
    profile = profile_tabular_data("ctp_clean", rows, metadata={"target_column": "target"})
    assert "core_stat_synthetic_row_signature" not in _findings_by_id(profile, rows)


def test_synthetic_row_signature_silent_on_low_uniqueness_terrain() -> None:
    """KC3's 2016 Santander control: 75% of rows sit at zero unique hits,
    but there is no uniqueness-carrying normal cluster (2 hits << the
    max(3, 25% of columns) bar) — the terrain guard encodes the measured
    control and the screen stays silent. The same rows also hold the
    convention screen's silence (the wave-7 sentinel/synthetic terrain
    guard precedent, re-pinned for the wave-8 low bar: the 2016 control
    carries no out-of-band marker value convening >=3 columns)."""
    rows = _santander_2016_control_rows(60)
    profile = profile_tabular_data("santander_2016", rows, metadata={"target_column": "target"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_synthetic_row_signature" not in findings
    assert "core_stat_sentinel_convention" not in findings


def test_synthetic_row_signature_partition_shift_mode() -> None:
    """Mode (b): a declared train/test partition (the metadata channel) with
    the fake block concentrated on the test side (30% vs 0% low-hit rows)
    fires the distributional-shift mode naming the suspect side."""
    rows = _ctp_partition_rows(30, n_synthetic=9)
    profile = profile_tabular_data(
        "ctp_partition",
        rows,
        metadata={
            "target_column": "target",
            "train_test_partition_column": "sample_split",
        },
    )
    findings = _findings_by_id(profile, rows)
    finding = findings["core_stat_synthetic_row_signature"]
    metric = finding.metric_value
    assert "partition_shift" in metric["modes"]
    assert "single_table" in metric["modes"]  # the pooled signature fires too (15%)
    partition = metric["partition_analysis"]
    assert partition["partition_column"] == "sample_split"
    assert partition["suspect_partition"] == "test"
    assert partition["test"]["low_hit_share"] == pytest.approx(0.3)
    assert partition["train"]["low_hit_share"] == 0.0
    assert partition["low_share_shift"] == pytest.approx(0.3)
    assert "test side carries 30.0%" in finding.interpretation


def test_synthetic_row_signature_silent_on_clean_partitions() -> None:
    """Declared partitions without the artifact: silent (the 2016 control's
    train 2.64 vs test 2.65 shape)."""
    rows = _ctp_partition_rows(30, n_synthetic=0)
    profile = profile_tabular_data(
        "ctp_partition_clean",
        rows,
        metadata={
            "target_column": "target",
            "train_test_partition_column": "sample_split",
        },
    )
    assert "core_stat_synthetic_row_signature" not in _findings_by_id(profile, rows)


def test_synthetic_row_signature_is_deterministic() -> None:
    """Byte-identical on recompute (the wave-3/5 determinism convention)."""
    rows = _ctp_rows(30, n_synthetic=6)
    profile = profile_tabular_data("ctp_det", rows, metadata={"target_column": "target"})
    first = compute_sota_statistical_findings(profile, rows)
    second = compute_sota_statistical_findings(profile, rows)
    assert first == second


def test_synthetic_row_signature_column_screens_unchanged() -> None:
    """On the CTP fixture the column-level screens keep their measured
    behavior: no sentinel finding fires (no dominant value >20%, the max
    column-wise deviation was +0.0096 on the real data), the always-on
    insight screens stay present — the row-level screen only ADDS itself."""
    rows = _ctp_rows(30, n_synthetic=6)
    profile = profile_tabular_data("ctp_cols", rows, metadata={"target_column": "target"})
    findings = _findings_by_id(profile, rows)
    assert "core_stat_sentinel_numeric_columns" not in findings
    assert "core_stat_sentinel_string_columns" not in findings
    assert "core_stat_sentinel_convention" not in findings
    assert "sota_stat_collinearity_and_target_leakage" in findings
    assert "sota_stat_entropy_and_cardinality_audit" in findings
    assert "core_stat_synthetic_row_signature" in findings


# ===========================================================================
# Wiring — prep suggest proposes sentinel_to_null on ALL convention columns
# ===========================================================================


def _convention_suggestion(suggestions: list[dict[str, Any]], value: Any) -> dict[str, Any] | None:
    return next(
        (
            suggestion
            for suggestion in suggestions
            if suggestion.get("action_id") == "sentinel_to_null"
            and (suggestion.get("params") or {}).get("sentinals") == [value]
        ),
        None,
    )


def test_prep_suggest_wires_porto_convention_into_sentinel_to_null(tmp_path) -> None:
    """The acceptance, real flow: `prep suggest` on the Porto-shaped dataset
    (the measured 13-carrier profile) proposes sentinel_to_null with the
    DETECTED value (−1) pre-filled on ALL 13 convention columns — down to
    the single-cell ps_car_12 carrier — and the proposal is deterministic
    across runs."""
    lake = DataLake(tmp_path)
    lake.register_rows("porto_conv", _porto_rows(1000), target="target")

    harness = lake.run_harness("porto_conv")
    finding_ids = {f.get("finding_id") for f in harness.get("findings") or []}
    assert "core_stat_sentinel_convention" in finding_ids

    suggestions = PrepSession(lake).suggest("porto_conv", limit=50)
    sentinel = _convention_suggestion(suggestions, -1)
    assert sentinel is not None, "the convention finding must wire into sentinel_to_null"
    assert set(sentinel["params"]["columns"]) == set(PORTO_CARRIER_COLUMNS)
    assert len(sentinel["params"]["columns"]) == 13
    assert "core_stat_sentinel_convention" in sentinel["reason"]
    assert "12/13" in sentinel["reason"]
    assert "W4-B" in sentinel["reason"]  # the measured FAIL the rework answers

    again = PrepSession(lake).suggest("porto_conv", limit=50)
    repeat = _convention_suggestion(again, -1)
    assert repeat is not None
    assert repeat["params"] == sentinel["params"]


def test_convention_route_merges_with_core_numeric_flags(tmp_path, monkeypatch) -> None:
    """Route (c) merges with route (a): a core numeric-sentinel finding and
    a convention finding sharing the same value collapse into ONE
    sentinel_to_null suggestion covering every flagged column (the KC2
    grouping contract), and the reason cites both findings."""
    lake = DataLake(tmp_path)
    lake.register_rows("hpsa_conv", _hpsa_rows(60), target="target")
    crafted = {
        "findings": [
            {
                "finding_id": "core_stat_sentinel_numeric_columns",
                "severity": "warning",
                "metric_name": "sentinel_numeric_share",
                "metric_value": {
                    "columns": [
                        {
                            "column": "hpsa_score",
                            "value": -1.0,
                            "share": 0.4,
                            "rows": 60,
                            "evidence": "continuous-looking stats",
                        }
                    ],
                    "threshold": 0.2,
                    "worst_sentinel_ratio": 0.4,
                },
                "recommended_action": "Confirm with the data owner; recode it to an explicit null.",
            },
            {
                "finding_id": "core_stat_sentinel_convention",
                "severity": "warning",
                "metric_name": "sentinel_convention_columns",
                "metric_value": {
                    "convention_value": -1.0,
                    "columns": [
                        {"column": "hpsa_score", "share": 0.4, "rows": 60, "cells": 24},
                        {"column": "air_hpsa", "share": 0.35, "rows": 60, "cells": 21},
                        {"column": "water_hpsa", "share": 0.3, "rows": 60, "cells": 18},
                    ],
                    "column_count": 3,
                    "witness_column_count": 3,
                    "affected_cells": 63,
                    "affected_cell_share": 0.35,
                    "min_share": 0.01,
                    "min_columns": 3,
                },
                "recommended_action": "Confirm the -1 convention with the data dictionary.",
            },
        ],
        "gates": [],
        "primary_harness": {},
    }
    monkeypatch.setattr(lake, "run_harness", lambda name, **kwargs: crafted)
    suggestions = PrepSession(lake).suggest("hpsa_conv", limit=50)
    sentinel = _convention_suggestion(suggestions, -1)
    assert sentinel is not None
    assert sentinel["params"] == {
        "sentinals": [-1],
        "columns": ["hpsa_score", "air_hpsa", "water_hpsa"],
    }
    assert "core_stat_sentinel_convention" in sentinel["reason"]
    assert "core_stat_sentinel_numeric_columns" in sentinel["reason"]
