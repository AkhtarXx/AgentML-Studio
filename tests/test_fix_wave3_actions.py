"""Fix Wave 3 ACTIONS batch — acceptance tests.

Evidence (docs/research/2026-practitioner-research/kaggle-reality-check/):

* KC4_hhp_wnv.md 3.3 — the log-transform trap: the skew gate recommends
  log_transform, the registered action was log(x) ("non-positive cells
  become null"), and DaysInHospital is 0 for 84.52% of members, so the
  tool's own recommendation nulled 64,269/76,038 targets while check stayed
  green; "the RMSLE convention log(1+x) is inexpressible".
* KC4_hhp_wnv.md 3.1 — "No join, no distinct-count, no ordinal decode":
  groupby_aggregate had sum/mean/count/min/max only; providers_nunique had
  to be built externally.
* KC7_scale_probes.md 3 — "+0.112 RMSLE is feature vocabulary ALONE
  (haversine + hour-of-day)": 0.55616 -> 0.44395 on the 1.46M-row NYC Taxi
  probe from just those two derived features.
* KC5_amazon_otto.md 3.4 — "three sentinel_to_null suggestions recoding
  legit dominant category codes (117961, 290919, 117906) to null;
  parse_dates on ROLE_TITLE/ROLE_CODE (the profiler typed 6-digit integer
  codes as dtype datetime/tag temporal) — following the suggestions as
  emitted would corrupt this dataset". KC4 WNV 3.2: sentinel_to_null on
  NumMosquitos mode=1 "would erase 21.9% of real counts".
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

import studio.actions as registry
from studio.actions import get_action
from studio.actions.derive import EARTH_RADIUS_KM, haversine_km
from studio.datalake import DataLake
from studio.prep_session import PrepSession

KC4 = "docs/research/2026-practitioner-research/kaggle-reality-check/KC4_hhp_wnv.md"
KC5 = "docs/research/2026-practitioner-research/kaggle-reality-check/KC5_amazon_otto.md"
KC7 = "docs/research/2026-practitioner-research/kaggle-reality-check/KC7_scale_probes.md"


def run(action_id: str, rows: list[dict], params: dict) -> list[dict]:
    """Apply one registered action directly (the pure apply_fn path)."""
    _, apply_fn, _ = get_action(action_id)
    return apply_fn(rows, params)


def code_of(action_id: str, params: dict) -> str:
    _, _, code_fn = get_action(action_id)
    return code_fn(params, {"dataset": "fixture", "columns": ["a"]})


# ===========================================================================
# FIX 1 — log_transform offset (KC4 3.3)
# ===========================================================================


def _kansas_city_rows() -> list[dict]:
    """KC4 3.3's exact scenario shape: a zero-inflated count target with
    ~85% zeros (HHP DaysInHospital measured 84.52%)."""
    rows = []
    for i in range(100):
        rows.append(
            {
                "member_id": f"M{i:03d}",
                "age": 40 + (i % 20),
                "DaysInHospital": 0 if i < 85 else (i - 84),  # 85 zeros, 1..15
            }
        )
    return rows


class TestLogTransformOffset:
    def test_kc4_zero_inflated_target_offset1_creates_zero_nulls(self):
        """KC4 3.3 acceptance: offset=1 on an 85%-zero count target creates
        ZERO nulls and every value is exactly log1p — the RMSLE convention
        log(1+x) the entire HHP field used, previously inexpressible."""
        rows = _kansas_city_rows()
        out = run("log_transform", rows, {"column": "DaysInHospital", "offset": 1})
        nulls = [row for row in out if row["DaysInHospital"] is None]
        assert not nulls, f"offset=1 must not null anything; {len(nulls)} nulls"
        for original, transformed in zip(rows, out):
            assert transformed["DaysInHospital"] == pytest.approx(
                math.log1p(original["DaysInHospital"]), abs=1e-15
            )
        # zeros survive as log(1) = 0
        assert out[0]["DaysInHospital"] == 0.0

    def test_default_offset_zero_preserves_legacy_null_behavior(self):
        """Byte-identical regression: with no offset (or explicit offset=0)
        the action still behaves exactly as before — non-positive and
        non-numeric cells become null, positives take log(x)."""
        rows = [
            {"v": 0},
            {"v": 5},
            {"v": -3},
            {"v": "not numeric"},
            {"v": None},
            {"v": 7},
            {},  # row lacking the column is unchanged
        ]
        expected = [
            {"v": None},
            {"v": math.log(5)},
            {"v": None},
            {"v": None},
            {"v": None},
            {"v": math.log(7)},
            {},
        ]
        assert run("log_transform", rows, {"column": "v"}) == expected
        assert run("log_transform", rows, {"column": "v", "offset": 0}) == expected
        # the KC4 trap itself, reproduced at the action level: plain log(x)
        # nulls the zero-inflated target (the pre-fix behavior, preserved
        # byte-identically for operators who ask for it explicitly).
        kc4 = run("log_transform", _kansas_city_rows(), {"column": "DaysInHospital"})
        assert sum(1 for row in kc4 if row["DaysInHospital"] is None) == 85

    def test_offset_with_base_combinations(self):
        rows = [{"v": 3}, {"v": 0}, {"v": 99}]
        assert run("log_transform", rows, {"column": "v", "base": 2, "offset": 1}) == [
            {"v": math.log2(4)},
            {"v": math.log2(1)},
            {"v": math.log2(100)},
        ]
        assert run("log_transform", rows, {"column": "v", "base": 10, "offset": 1}) == [
            {"v": math.log10(4)},
            {"v": math.log10(1)},
            {"v": math.log10(100)},
        ]
        assert run("log_transform", rows, {"column": "v", "base": 3, "offset": 1}) == [
            {"v": math.log(4) / math.log(3)},
            {"v": 0.0},
            {"v": math.log(100) / math.log(3)},
        ]
        # a fractional offset shifts the domain: log(1 + v - 0.5)
        assert run("log_transform", [{"v": 0.5}], {"column": "v", "offset": 0.5}) == [
            {"v": math.log(1.0)}
        ]

    def test_offset_validation(self):
        for bad in (-1, "x", True):
            with pytest.raises(ValueError, match="'offset' must be a number >= 0"):
                run("log_transform", [{"v": 1}], {"column": "v", "offset": bad})

    def test_code_emission_offset_forms(self):
        """The emitted pandas snippet: legacy params emit the legacy
        expressions byte-identically; offset=1 emits np.log1p (the numpy
        name for the RMSLE convention); base+offset emit the shifted form."""
        assert code_of("log_transform", {"column": "v"}).endswith("df['v'] = np.log(df['v'])")
        assert code_of("log_transform", {"column": "v", "base": 10}).endswith(
            "df['v'] = np.log10(df['v'])"
        )
        assert code_of("log_transform", {"column": "v", "offset": 1}).endswith(
            "df['v'] = np.log1p(df['v'])"
        )
        assert code_of("log_transform", {"column": "v", "offset": 1, "base": 2}).endswith(
            "df['v'] = np.log2(df['v'] + 1)"
        )
        assert code_of("log_transform", {"column": "v", "offset": 2.5, "base": 10}).endswith(
            "df['v'] = np.log10(df['v'] + 2.5)"
        )

    def test_apply_is_deterministic_and_does_not_mutate(self):
        rows = _kansas_city_rows()
        snapshot = [dict(row) for row in rows]
        out1 = run("log_transform", rows, {"column": "DaysInHospital", "offset": 1})
        out2 = run("log_transform", rows, {"column": "DaysInHospital", "offset": 1})
        assert out1 == out2
        assert rows == snapshot

    def test_prep_suggest_proposes_offset1_and_apply_keeps_target_intact(
        self, tmp_path: Path
    ):
        """KC4 3.3 acceptance, real flow: `prep suggest` on the zero-inflated
        target proposes log_transform with offset=1 (citing the skew screen's
        target_transform_recommendation), and applying the proposal keeps
        every target cell — no nulls, exact log1p values."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("hhp", _kansas_city_rows(), target="DaysInHospital")
        session = PrepSession(lake)

        proposal = next(
            s
            for s in session.suggest("hhp", limit=50)
            if s["action_id"] == "log_transform"
        )
        assert proposal["params"] == {"column": "DaysInHospital", "offset": 1}
        assert "sota_stat_distribution_skew_and_transforms" in proposal["reason"]
        assert "KC4 3.3" in proposal["reason"]
        assert "log1p" in proposal["reason"]

        result = session.apply("hhp", "log_transform", proposal["params"])
        assert result.blocked is False, result.blocked_reason
        cleaned = lake.get_rows("hhp", version=result.new_version)
        assert all(row["DaysInHospital"] is not None for row in cleaned)
        for original, transformed in zip(_kansas_city_rows(), cleaned):
            assert transformed["DaysInHospital"] == pytest.approx(
                math.log1p(original["DaysInHospital"]), abs=1e-15
            )

    def test_prep_suggest_proposes_offset0_on_strictly_positive_target(
        self, tmp_path: Path
    ):
        """KC1 Ames side: an always-positive skewed target keeps the plain
        log(x) recommendation (offset=0) — the two conventions are mutually
        incompatible exactly on HHP-shaped targets (KC4 3.3)."""
        lake = DataLake(root=tmp_path / "lake")
        rows = [
            {"grlivarea": 1000.0 + 50 * i, "saleprice": 50000.0 * math.exp(i / 8.0)}
            for i in range(60)
        ]
        lake.register_rows("ames", rows, target="saleprice")
        proposal = next(
            s
            for s in PrepSession(lake).suggest("ames", limit=50)
            if s["action_id"] == "log_transform"
        )
        assert proposal["params"] == {"column": "saleprice", "offset": 0}
        assert "KC1 Ames" in proposal["reason"]


# ===========================================================================
# FIX 2 — groupby_aggregate nunique (KC4 3.1)
# ===========================================================================


def _claims_rows() -> list[dict]:
    """HHP-like claims grain (KC4 3.1 ran the real 644,706-row file):
    one row per claim, member + provider + a payable amount."""
    return [
        {"member": "A", "provider": "P1", "paydelay": 15},
        {"member": "A", "provider": "P1", "paydelay": 20},
        {"member": "A", "provider": "P2", "paydelay": 5},
        {"member": "A", "provider": "P3", "paydelay": None},
        {"member": "B", "provider": "P9", "paydelay": 1},
        {"member": "C", "provider": "P4", "paydelay": 8},
        {"member": "C", "provider": None, "paydelay": 9},
        {"member": "C", "provider": "P4", "paydelay": 12},
    ]


class TestGroupbyNunique:
    def test_nunique_hand_computed_on_hhp_like_claims(self):
        """KC4 3.1 acceptance: groupby member with nunique over provider —
        hand-computed distinct counts: A saw {P1, P2, P3} = 3 (P1 repeats),
        B saw {P9} = 1, C saw {P4} = 1 (null provider is not a value)."""
        out = run(
            "groupby_aggregate",
            _claims_rows(),
            {"group_by": "member", "aggs": {"provider": ["nunique", "count"]}},
        )
        by_member = {row["member"]: row for row in out}
        assert by_member["A"]["provider_nunique"] == 3
        assert by_member["B"]["provider_nunique"] == 1
        assert by_member["C"]["provider_nunique"] == 1
        # count keeps its own semantics: non-null cells, duplicates included
        assert by_member["A"]["provider_count"] == 4
        assert by_member["C"]["provider_count"] == 2

    def test_all_existing_aggs_unchanged(self):
        """Every pre-existing op produces exactly its old output next to the
        new nunique (KC4 3.1: 'Keep existing aggs byte-identical')."""
        out = run(
            "groupby_aggregate",
            _claims_rows(),
            {
                "group_by": "member",
                "aggs": {"paydelay": ["sum", "mean", "count", "min", "max", "nunique"]},
            },
        )
        by_member = {row["member"]: row for row in out}
        a = by_member["A"]
        assert a["paydelay_sum"] == 15 + 20 + 5  # None skipped, not zero-filled
        assert a["paydelay_mean"] == 40 / 3
        assert a["paydelay_count"] == 3
        assert a["paydelay_min"] == 5
        assert a["paydelay_max"] == 20
        assert a["paydelay_nunique"] == 3
        b = by_member["B"]
        assert b["paydelay_nunique"] == 1
        assert by_member["C"]["paydelay_nunique"] == 3  # {8, 9, 12}

    def test_nunique_string_values_and_list_group_by(self):
        rows = [
            {"g1": "x", "g2": 1, "code": "beta"},
            {"g1": "x", "g2": 1, "code": "beta"},
            {"g1": "x", "g2": 2, "code": "alpha"},
            {"g1": "y", "g2": 2, "code": "beta"},
        ]
        out = run(
            "groupby_aggregate",
            rows,
            {"group_by": ["g1", "g2"], "aggs": {"code": ["nunique"]}},
        )
        assert out == [
            {"g1": "x", "g2": 1, "code_nunique": 1},
            {"g1": "x", "g2": 2, "code_nunique": 1},
            {"g1": "y", "g2": 2, "code_nunique": 1},
        ]

    def test_unknown_op_message_lists_nunique(self):
        with pytest.raises(ValueError, match="nunique"):
            run(
                "groupby_aggregate",
                _claims_rows(),
                {"group_by": "member", "aggs": {"provider": ["median"]}},
            )

    def test_code_emission_includes_nunique_pair(self):
        snippet = code_of(
            "groupby_aggregate",
            {"group_by": "member", "aggs": {"provider": ["nunique", "count"]}},
        )
        assert "'provider_nunique': ('provider', 'nunique')," in snippet
        assert "'provider_count': ('provider', 'count')," in snippet

    def test_apply_is_deterministic_and_does_not_mutate(self):
        rows = _claims_rows()
        snapshot = [dict(row) for row in rows]
        params = {"group_by": "member", "aggs": {"provider": ["nunique", "sum"]}}
        assert run("groupby_aggregate", rows, params) == run("groupby_aggregate", rows, params)
        assert rows == snapshot


# ===========================================================================
# FIX 3 — derived-feature vocabulary: datetime parts + haversine (KC7 3)
# ===========================================================================


class TestDatetimeParts:
    def test_hand_computed_parts(self):
        """2011-01-15 was a Saturday (weekday()=5); 2011-03-02 a Wednesday
        (weekday()=2). hour-of-day, day-of-week and month all hand-checked;
        year joins the default parts in fix wave 5 (KC9 §gap 1 — −0.039
        RMSLE on Bike Sharing, 41% of the winner gap), and the three
        pre-existing parts keep their exact values."""
        rows = [
            {"d": "2011-01-15 05:30:00"},
            {"d": "2011-03-02 23:00:00"},
        ]
        out = run("datetime_parts", rows, {"column": "d"})
        assert out[0] == {
            "d": "2011-01-15 05:30:00",
            "d_hour": 5,
            "d_dayofweek": 5,
            "d_month": 1,
            "d_year": 2011,
        }
        assert out[1] == {
            "d": "2011-03-02 23:00:00",
            "d_hour": 23,
            "d_dayofweek": 2,
            "d_month": 3,
            "d_year": 2011,
        }

    def test_year_part_honored_and_byte_identical_across_calls(self):
        """The year part derives {column}_year like every other part:
        unparseable cells null, ragged rows unchanged, replay exact — and
        the classic parts are byte-identical with and without year in the
        request (KC9 §gap 1)."""
        rows = [
            {"d": "2011-01-15", "keep": 1},
            {"d": "not a date", "keep": 2},
            {"d": "2012-07-04 12:00:00", "keep": 3},
        ]
        out = run("datetime_parts", rows, {"column": "d", "parts": ["year"]})
        assert out[0]["d_year"] == 2011
        assert out[1]["d_year"] is None
        assert out[2]["d_year"] == 2012
        assert run("datetime_parts", rows, {"column": "d", "parts": ["year"]}) == out
        # the classic parts carry identical values whether year rides along
        classic = run("datetime_parts", rows, {"column": "d", "parts": ["hour", "dayofweek", "month"]})
        full = run("datetime_parts", rows, {"column": "d"})
        keys = ("d", "d_hour", "d_dayofweek", "d_month")
        assert [  # byte-identical: same part values under the 4-part default
            {key: row[key] for key in keys} for row in full
        ] == [{key: row[key] for key in keys} for row in classic]

    def test_part_subset_unparseable_and_ragged_rows(self):
        rows = [
            {"d": "2011-01-15", "keep": 1},
            {"d": "not a date", "keep": 2},
            {"keep": 3},  # row lacking the column is unchanged
        ]
        out = run("datetime_parts", rows, {"column": "d", "parts": ["month", "hour"]})
        assert out[0]["d_month"] == 1 and out[0]["d_hour"] == 0  # date-only: midnight
        assert out[1]["d_month"] is None and out[1]["d_hour"] is None
        assert out[2] == {"keep": 3}

    def test_validations_and_collisions(self):
        rows = [{"d": "2011-01-15"}]
        with pytest.raises(ValueError, match="not found"):
            run("datetime_parts", rows, {"column": "nope"})
        with pytest.raises(ValueError, match="unknown part"):
            run("datetime_parts", rows, {"column": "d", "parts": ["quarter"]})
        with pytest.raises(ValueError, match="duplicates"):
            run("datetime_parts", rows, {"column": "d", "parts": ["hour", "hour"]})
        with pytest.raises(ValueError, match="must be a non-empty list"):
            run("datetime_parts", rows, {"column": "d", "parts": []})
        seeded = [{"d": "2011-01-15", "d_hour": 0}]
        with pytest.raises(ValueError, match="already exist"):
            run("datetime_parts", seeded, {"column": "d"})

    def test_code_emission(self):
        snippet = code_of("datetime_parts", {"column": "d"})
        assert "pd.to_datetime(df['d'])" in snippet
        assert "df['d_hour'] = _dt.dt.hour" in snippet
        assert "df['d_dayofweek'] = _dt.dt.dayofweek" in snippet
        assert "df['d_month'] = _dt.dt.month" in snippet
        assert "df['d_year'] = _dt.dt.year" in snippet  # fix wave 5 (KC9 §gap 1)


class TestHaversineDistance:
    def test_quarter_equator_closed_form(self):
        """Hand-computable closed form: (0,0) -> (0,90) is a quarter of the
        equatorial great circle: 2*R*asin(sqrt(0.5)) = R*pi/2 = 6371*pi/2."""
        assert haversine_km(0.0, 0.0, 0.0, 90.0) == pytest.approx(
            EARTH_RADIUS_KM * math.pi / 2, abs=1e-9
        )

    def test_known_city_pair(self):
        """Times Square (40.7571, -73.9857) -> JFK (40.6413, -73.7781):
        ~21.7 km great-circle (the airport is ~21-22 km from midtown).
        Cross-checked with the numerically-independent atan2 form."""
        d = haversine_km(40.7571, -73.9857, 40.6413, -73.7781)
        assert 21.0 < d < 22.5
        phi_a, phi_b = math.radians(40.7571), math.radians(40.6413)
        d_phi, d_lon = math.radians(-0.1158), math.radians(0.2076)
        a = math.sin(d_phi / 2) ** 2 + math.cos(phi_a) * math.cos(phi_b) * math.sin(d_lon / 2) ** 2
        assert d == pytest.approx(
            2 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(1 - a)), abs=1e-9
        )

    def test_action_apply_nulls_and_ragged_rows(self):
        rows = [
            {"plat": 0.0, "plon": 0.0, "dlat": 0.0, "dlon": 90.0},
            {"plat": 40.0, "plon": -73.0, "dlat": 40.0, "dlon": -73.0},  # same point -> 0
            {"plat": 40.0, "plon": None, "dlat": 41.0, "dlon": -73.0},  # missing coord -> None
            {"plat": 40.0, "plon": -73.0},  # row lacking a source column: unchanged
        ]
        out = run(
            "haversine_distance",
            rows,
            {"lat_a": "plat", "lon_a": "plon", "lat_b": "dlat", "lon_b": "dlon"},
        )
        assert out[0]["haversine_km"] == pytest.approx(EARTH_RADIUS_KM * math.pi / 2, abs=1e-9)
        assert out[1]["haversine_km"] == 0.0
        assert out[2]["haversine_km"] is None
        assert out[3] == {"plat": 40.0, "plon": -73.0}
        # symmetric in pair order
        flipped = run(
            "haversine_distance",
            rows[:1],
            {"lat_a": "dlat", "lon_a": "dlon", "lat_b": "plat", "lon_b": "plon"},
        )
        assert flipped[0]["haversine_km"] == out[0]["haversine_km"]

    def test_validations(self):
        rows = [{"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "haversine_km": 1.0}]
        with pytest.raises(ValueError, match="not found"):
            run(
                "haversine_distance",
                rows,
                {"lat_a": "a", "lon_a": "b", "lat_b": "c", "lon_b": "zz"},
            )
        with pytest.raises(ValueError, match="contains duplicates"):
            run(
                "haversine_distance",
                rows,
                {"lat_a": "a", "lon_a": "a", "lat_b": "c", "lon_b": "d"},
            )
        with pytest.raises(ValueError, match="already exists"):
            run(
                "haversine_distance",
                rows,
                {"lat_a": "a", "lon_a": "b", "lat_b": "c", "lon_b": "d"},
            )
        named = run(
            "haversine_distance",
            [{"a": 0.0, "b": 0.0, "c": 0.0, "d": 90.0}],
            {"lat_a": "a", "lon_a": "b", "lat_b": "c", "lon_b": "d", "name": "trip_dist"},
        )
        assert named[0]["trip_dist"] == pytest.approx(EARTH_RADIUS_KM * math.pi / 2, abs=1e-9)

    def test_code_emission(self):
        snippet = code_of(
            "haversine_distance",
            {"lat_a": "plat", "lon_a": "plon", "lat_b": "dlat", "lon_b": "dlon"},
        )
        assert "np.arcsin" in snippet and "np.radians" in snippet
        assert f"2 * {EARTH_RADIUS_KM} * np.arcsin" in snippet

    def test_apply_is_deterministic_and_does_not_mutate(self):
        rows = [{"plat": 40.7, "plon": -73.9, "dlat": 40.6, "dlon": -73.8}]
        snapshot = [dict(row) for row in rows]
        params = {"lat_a": "plat", "lon_a": "plon", "lat_b": "dlat", "lon_b": "dlon"}
        assert run("haversine_distance", rows, params) == run("haversine_distance", rows, params)
        assert rows == snapshot


class TestDatetimeDifference:
    def test_hand_computed_units(self):
        """2011-01-01 05:00:00 -> 05:15:30 = 930 seconds = 15.5 minutes."""
        rows = [{"a": "2011-01-01 05:00:00", "b": "2011-01-01 05:15:30"}]
        assert run(
            "datetime_difference", rows, {"column_a": "a", "column_b": "b"}
        ) == [{**rows[0], "a_b_diff_seconds": 930.0}]
        assert run(
            "datetime_difference", rows, {"column_a": "a", "column_b": "b", "unit": "minutes"}
        )[0]["a_b_diff_minutes"] == pytest.approx(15.5)
        assert run(
            "datetime_difference", rows, {"column_a": "a", "column_b": "b", "unit": "hours"}
        )[0]["a_b_diff_hours"] == pytest.approx(930.0 / 3600.0)
        days = run(
            "datetime_difference", rows, {"column_a": "a", "column_b": "b", "unit": "days"}
        )[0]["a_b_diff_days"]
        assert days == pytest.approx(930.0 / 86400.0)

    def test_absolute_and_unparseable(self):
        # order-independent (absolute) + unparseable side -> None
        rows = [
            {"a": "2011-01-02 00:00:00", "b": "2011-01-01 00:00:00"},
            {"a": "2011-01-01 00:00:00", "b": "garbage"},
            {"a": "2011-01-01 00:00:00"},  # row lacking column b: unchanged
        ]
        out = run("datetime_difference", rows, {"column_a": "a", "column_b": "b"})
        assert out[0]["a_b_diff_seconds"] == 86400.0
        assert out[1]["a_b_diff_seconds"] is None
        assert out[2] == {"a": "2011-01-01 00:00:00"}

    def test_validations(self):
        rows = [{"a": "2011-01-01", "b": "2011-01-02", "a_b_diff_seconds": 1.0}]
        with pytest.raises(ValueError, match="must be one of"):
            run("datetime_difference", rows, {"column_a": "a", "column_b": "b", "unit": "weeks"})
        with pytest.raises(ValueError, match="must differ"):
            run("datetime_difference", rows, {"column_a": "a", "column_b": "a"})
        with pytest.raises(ValueError, match="already exists"):
            run("datetime_difference", rows, {"column_a": "a", "column_b": "b"})

    def test_code_emission(self):
        snippet = code_of("datetime_difference", {"column_a": "a", "column_b": "b"})
        assert "pd.to_datetime(df['b']) - pd.to_datetime(df['a'])" in snippet
        assert "dt.total_seconds()" in snippet


class TestTrainerDerivedVocabularyUnchanged:
    """The trainer's existing derived ops (log_abs / difference / day_of_week)
    are pinned here so the actions-level vocabulary provably changed nothing
    about them. Fix wave 4 (R11 §4.3) has since wired hour_of_day / month /
    haversine / abs_datetime_difference into trainer.Feature as thin wrappers
    over derive.py's helpers — tested in tests/test_fix_wave4.py; this pin
    stays as the pre-existing-ops byte-identity guard."""

    def test_trainer_derived_ops_still_work(self):
        from studio.trainer import Feature, _derive

        rows = [
            {"d": "2011-01-15 05:00:00", "a": 5, "b": 2},
            {"d": "2011-03-02 23:30:00", "a": 0, "b": 7},
        ]
        specs = [
            Feature(name="dow", operation="day_of_week", columns=["d"]),
            Feature(name="ab", operation="difference", columns=["a", "b"]),
            Feature(name="la", operation="log_abs", columns=["a"]),
        ]
        out = _derive(rows, SimpleNamespace(time_column=None, group_column=None), specs)
        assert [row["dow"] for row in out] == [5, 2]
        assert [row["ab"] for row in out] == [3.0, -7.0]
        assert [row["la"] for row in out] == [math.log1p(5), 0.0]


def _taxi_rows(count: int = 40) -> list[dict]:
    """KC7's NYC Taxi shape: pickup/dropoff datetimes + lat/lon pairs + the
    trip-duration target (1,458,644 x 11 in the probe; 40 rows here — every
    coordinate distinct so the sentinel screen stays quiet)."""
    rows = []
    for i in range(count):
        rows.append(
            {
                "pickup_datetime": f"2011-01-{(i % 28) + 1:02d} {(i % 24):02d}:15:00",
                "dropoff_datetime": f"2011-01-{(i % 28) + 1:02d} {(i % 24):02d}:{(15 + i) % 60:02d}:00",
                "pickup_latitude": 40.70 + 0.013 * i,
                "pickup_longitude": -74.00 - 0.017 * i,
                "dropoff_latitude": 40.90 + 0.011 * i,
                "dropoff_longitude": -73.80 - 0.019 * i,
                "passenger_count": 1 + (i % 4),
                "trip_duration": 300 + 37 * i,
            }
        )
    return rows


class TestDerivedFeatureSuggestions:
    """KC7 3 acceptance: the discover path proposes hour-of-day from
    pickup_datetime and haversine from the pickup/dropoff lat/lon pairs;
    applied values verified hand-computed."""

    def test_suggest_proposes_datetime_parts_and_haversine(self, tmp_path: Path):
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("taxi", _taxi_rows(), target="trip_duration")
        suggestions = PrepSession(lake).suggest("taxi", limit=50)

        parts = [
            s for s in suggestions if s["action_id"] == "datetime_parts"
        ]
        pickup = next(s for s in parts if s["params"]["column"] == "pickup_datetime")
        assert "hour" in pickup["params"]["parts"]
        assert "dayofweek" in pickup["params"]["parts"]
        assert "month" in pickup["params"]["parts"]
        assert "KC7 3" in pickup["reason"]

        haversine = next(s for s in suggestions if s["action_id"] == "haversine_distance")
        assert haversine["params"] == {
            "lat_a": "dropoff_latitude",
            "lon_a": "dropoff_longitude",
            "lat_b": "pickup_latitude",
            "lon_b": "pickup_longitude",
        }
        assert "KC7 3" in haversine["reason"]
        # the trip-duration target-identity op is deliberately NOT proposed
        # (KC7: duration == |dropoff - pickup| is the leak; agent FIX-5's
        # target-identity screen pairs with the action, suggest stays away)
        assert not [s for s in suggestions if s["action_id"] == "datetime_difference"]

    def test_applied_suggestions_are_hand_computed(self, tmp_path: Path):
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("taxi", _taxi_rows(), target="trip_duration")
        session = PrepSession(lake)
        suggestions = session.suggest("taxi", limit=50)
        pickup_parts = next(
            s
            for s in suggestions
            if s["action_id"] == "datetime_parts" and s["params"]["column"] == "pickup_datetime"
        )
        result = session.apply("taxi", "datetime_parts", pickup_parts["params"])
        assert result.blocked is False, result.blocked_reason
        engineered = lake.get_rows("taxi", version=result.new_version)
        # 2011-01-01 was a Saturday (weekday()=5), row 0 picks up at 00:15
        assert engineered[0]["pickup_datetime_hour"] == 0
        assert engineered[0]["pickup_datetime_dayofweek"] == 5
        assert engineered[0]["pickup_datetime_month"] == 1

        haversine = next(s for s in suggestions if s["action_id"] == "haversine_distance")
        result = session.apply("taxi", "haversine_distance", haversine["params"])
        assert result.blocked is False, result.blocked_reason
        engineered = lake.get_rows("taxi", version=result.new_version)
        expected = haversine_km(40.70, -74.00, 40.90, -73.80)
        assert engineered[0]["haversine_km"] == pytest.approx(expected, abs=1e-12)

    def test_date_only_column_gets_parts_without_hour(self, tmp_path: Path):
        """A date-only temporal column carries no time-of-day, so hour would
        be a constant 0 — the parts proposal drops it (the same rule
        studio.features.history_features applies)."""
        lake = DataLake(root=tmp_path / "lake")
        rows = [
            {"signup_day": f"2011-{month:02d}-{day:02d}", "churned": i % 2}
            for i, (month, day) in enumerate([(1, 5), (2, 15), (3, 25), (4, 10)])
        ]
        lake.register_rows("cohort", rows, target="churned")
        suggestion = next(
            s
            for s in PrepSession(lake).suggest("cohort", limit=50)
            if s["action_id"] == "datetime_parts"
        )
        assert suggestion["params"]["parts"] == ["dayofweek", "month"]


# ===========================================================================
# FIX 4 — suggest-engine safety lint (KC5 3.4 / KC4 WNV 3.2)
# ===========================================================================


def _amazon_like_rows() -> list[dict]:
    """KC5 3.4's Amazon employee-access shape: integer category codes whose
    DOMINANT MODE is a legitimate category, not a marker. 30 rows:
    role_rollup1 = 117961 on 66.7% (the real ROLE_ROLLUP_1 mode share was
    65.7%), role_family = 117906 on 70%."""
    others = [117862, 118230, 290001, 300404]
    rows = []
    for i in range(30):
        rows.append(
            {
                "role_rollup1": 117961 if i < 20 else others[i % 4],
                "role_family": 117906 if i < 21 else others[(i + 1) % 4],
                # period-shaped strings: the profiler's YYYYMM/_PERIOD_RE rule
                # types these datetime (KC5: "the profiler typed 6-digit
                # integer codes as dtype datetime/tag temporal")
                "role_title": ["1179Q1", "2909M02", "201101", "3004Q4", "1179M12"][i % 5],
                "mgr_id": f"E{i}",
                "action": i % 2,
            }
        )
    return rows


def _crafted_sentinel_harness(columns: list[dict]) -> dict:
    """A harness snapshot carrying ONLY a core_stat_sentinel_numeric_columns
    finding with the given flagged entries (the pattern of
    tests/test_kc2_intake_fixes.py — the profiler's own dtype calls are
    agent FIX-5's surface, the lint is exercised deterministically)."""
    return {
        "findings": [
            {
                "finding_id": "core_stat_sentinel_numeric_columns",
                "severity": "warning",
                "metric_name": "sentinel_numeric_share",
                "metric_value": {
                    "columns": columns,
                    "threshold": 0.2,
                    "worst_sentinel_ratio": columns[0]["share"] if columns else 0.0,
                },
                "recommended_action": (
                    "Confirm with the data owner whether the dominant value encodes 'unknown'; "
                    "if so, recode it to an explicit null plus a missingness indicator."
                ),
            }
        ],
        "gates": [],
        "primary_harness": {},
    }


class TestSuggestSafetyLintSentinel:
    def test_amazon_like_modes_are_not_recoded_to_null(self, tmp_path: Path):
        """KC5 3.4 acceptance: the sentinel screen flags the dominant
        category codes (117961 @ 65.7%, 117906 @ 70%) — following the emitted
        suggestion would corrupt the dataset; the lint suppresses them."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("amz", _amazon_like_rows(), target="action")
        original = lake.run_harness
        lake.run_harness = lambda name, **kwargs: _crafted_sentinel_harness(
            [
                {"column": "role_rollup1", "value": 117961, "share": 0.6667, "rows": 30,
                 "evidence": "continuous-looking stats"},
                {"column": "role_family", "value": 117906, "share": 0.7, "rows": 30,
                 "evidence": "continuous-looking stats"},
            ]
        )
        try:
            suggestions = PrepSession(lake).suggest("amz", limit=50)
        finally:
            lake.run_harness = original
        sentinel = [
            s
            for s in suggestions
            if s["action_id"] == "sentinel_to_null"
            and any(c in s["params"]["columns"] for c in ("role_rollup1", "role_family"))
        ]
        assert not sentinel, sentinel

    def test_wnv_like_mode_count_is_not_erased(self, tmp_path: Path):
        """KC4 WNV 3.2 acceptance: NumMosquitos is capped at 50 with mode=1
        on 21.9% of rows — a sentinel_to_null proposal would erase 21.9% of
        real counts. The counts run 1..46 contiguously (in-band), so the lint
        suppresses the recode."""
        rows = [
            {
                "num_mosquitos": 1 if i < 7 else 2 + ((i - 7) % 45),
                "species": f"S{i % 3}",
                "wnvpresent": i % 5,
            }
            for i in range(30)
        ]
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("wnv", rows, target="wnvpresent")
        original = lake.run_harness
        lake.run_harness = lambda name, **kwargs: _crafted_sentinel_harness(
            [{"column": "num_mosquitos", "value": 1.0, "share": 0.2333, "rows": 30,
              "evidence": "continuous-looking stats"}]
        )
        try:
            suggestions = PrepSession(lake).suggest("wnv", limit=50)
        finally:
            lake.run_harness = original
        erasures = [
            s
            for s in suggestions
            if s["action_id"] == "sentinel_to_null" and "num_mosquitos" in s["params"]["columns"]
        ]
        assert not erasures, erasures

    def test_hhp_like_half_integer_ordinal_mode_is_not_erased(self, tmp_path: Path):
        """KC4's other measured misfire: the sentinel screen flagged
        dsfs_recent=0.5, the MODE of a half-step ordinal recency scale, and
        'prep suggest #1 would erase a real recency feature'. The 0.5-step
        code grid keeps the lint's small-set/ordinal shape rule."""
        rows = [
            {
                "dsfs": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5][i % 10]
                if i >= 9
                else 0.5,
                "y": i % 2,
            }
            for i in range(30)
        ]
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("hhp_dsfs", rows, target="y")
        original = lake.run_harness
        lake.run_harness = lambda name, **kwargs: _crafted_sentinel_harness(
            [{"column": "dsfs", "value": 0.5, "share": 0.3, "rows": 30,
              "evidence": "continuous-looking stats"}]
        )
        try:
            suggestions = PrepSession(lake).suggest("hhp_dsfs", limit=50)
        finally:
            lake.run_harness = original
        assert not [
            s for s in suggestions if s["action_id"] == "sentinel_to_null"
        ]

    @pytest.mark.parametrize(
        "column,rows_value,share",
        [
            # capped-rate 999 default: in-family value, OUT of band -> fires
            ("rate", 999, 0.3333),
            # -999 negative marker: below the support -> fires
            ("score", -999, 0.3),
            # 999.99 fractional default: off every code grid -> fires
            ("hpsa", 999.99, 0.4),
        ],
    )
    def test_out_of_band_and_fractional_markers_keep_firing(
        self, tmp_path: Path, column: str, rows_value: float, share: float
    ):
        """The lint reserves sentinel_to_null for missing-marker shapes
        (KC5's list: out-of-range extremes 999.99 / -999 / capped 999) — the
        GMSC-side documented families fire through the domain route and the
        CORE route's real sentinels must keep firing too."""
        rows = []
        for i in range(30):
            rows.append(
                {
                    column: rows_value if i < 9 else float(i % 31),
                    "y": i % 2,
                }
            )
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("marker", rows, target="y")
        original = lake.run_harness
        lake.run_harness = lambda name, **kwargs: _crafted_sentinel_harness(
            [{"column": column, "value": rows_value, "share": share, "rows": 30,
              "evidence": "continuous-looking stats"}]
        )
        try:
            suggestions = PrepSession(lake).suggest("marker", limit=50)
        finally:
            lake.run_harness = original
        proposal = next(
            s for s in suggestions if s["action_id"] == "sentinel_to_null"
        )
        assert proposal["params"]["columns"] == [column]

    def test_wide_support_column_keeps_firing(self, tmp_path: Path):
        """A dominant value on a column with hundreds of distinct values is a
        measurement default, not a category mode — the small-set clause
        refuses to suppress (999-class within a spread column)."""
        rows = [
            {"v": 5000.0 if i < 8 else float(i * 137), "y": i % 2} for i in range(30)
        ]
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("wide", rows, target="y")
        original = lake.run_harness
        lake.run_harness = lambda name, **kwargs: _crafted_sentinel_harness(
            [{"column": "v", "value": 5000.0, "share": 0.2667, "rows": 30,
              "evidence": "continuous-looking stats"}]
        )
        try:
            suggestions = PrepSession(lake).suggest("wide", limit=50)
        finally:
            lake.run_harness = original
        assert next(s for s in suggestions if s["action_id"] == "sentinel_to_null")

    def test_gmsc_documented_96_98_family_still_fires(self, tmp_path: Path):
        """The wave-2 win, pinned: BNK-FIND-07's documented 96/98 sentinel
        pair keeps producing the sentinel_to_null suggestion with the
        DETECTED values pre-filled (route (b) is never linted)."""
        lake = DataLake(root=tmp_path / "lake")
        rows = []
        for i in range(60):
            rows.append(
                {
                    "NumberOfTime30-59DaysPastDueNotWorse": [0, 0, 0, 0, 0, 1, 98, 0, 0, 96][i % 10],
                    "SeriousDlqin2yrs": i % 2,
                }
            )
        lake.register_rows("gmsc", rows, target="SeriousDlqin2yrs")
        crafted = {
            "findings": [
                {
                    "finding_id": "BNK-FIND-07",
                    "severity": "warning",
                    "metric_name": "impossible_or_sentinel_columns",
                    "metric_value": {
                        "columns": ["NumberOfTime30-59DaysPastDueNotWorse"],
                        "issues": [
                            "NumberOfTime30-59DaysPastDueNotWorse: GMSC 96/98 sentinel pair "
                            "values=[98.0]",
                        ],
                    },
                    "recommended_action": (
                        "Map sentinel codes to NaN with explicit indicator flags before training."
                    ),
                }
            ],
            "gates": [],
            "primary_harness": {},
        }
        original = lake.run_harness
        lake.run_harness = lambda name, **kwargs: crafted
        try:
            suggestions = PrepSession(lake).suggest("gmsc", limit=50)
        finally:
            lake.run_harness = original
        proposal = next(
            s for s in suggestions if s["action_id"] == "sentinel_to_null"
        )
        assert proposal["params"] == {
            "sentinals": [96, 98],
            "columns": ["NumberOfTime30-59DaysPastDueNotWorse"],
        }


class TestSuggestSafetyLintParseDates:
    def test_amazon_like_code_columns_get_no_parse_dates(self, tmp_path: Path):
        """KC5 3.4 acceptance: the profiler types the period-shaped code
        column datetime, but the samples are codes ('1179Q1' -> year 1179,
        '2909M02' -> year 2909) — no parse_dates proposal may nuke them."""
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("amz", _amazon_like_rows(), target="action")
        profile = lake.get_profile("amz")
        # prove the misfire terrain exists: the profiler DID type the code
        # column datetime (KC5's exact observation)
        title = next(c for c in profile.columns if c.name == "role_title")
        assert title.dtype == "datetime" and "temporal" in title.semantic_tags
        suggestions = PrepSession(lake).suggest("amz", limit=50)
        assert not [
            s for s in suggestions if s["action_id"] == "parse_dates"
        ]

    def test_string_date_columns_still_propose_parse_dates(self, tmp_path: Path):
        """Positive control (the pinned wave-2 behavior): a string-dated
        temporal column with real, distinct, plausible years keeps its
        parse_dates proposal — the lint narrows the proposal, never removes
        the true positives (KC5's misfires were all on CODE columns)."""
        dates = ["Mar 15, 2020", "Apr 01, 2021", "Feb 20, 2019"]
        rows = [
            {"signup_date": dates[i % 3], "default": i % 2} for i in range(30)
        ]
        lake = DataLake(root=tmp_path / "lake")
        lake.register_rows("messy", rows, target="default")
        suggestion = next(
            s
            for s in PrepSession(lake).suggest("messy", limit=50)
            if s["action_id"] == "parse_dates"
        )
        assert suggestion["params"] == {"columns": ["signup_date"]}


# ===========================================================================
# registry integration
# ===========================================================================


class TestRegistryIntegration:
    def test_new_actions_registered_in_transform_category(self):
        """The three new derived-feature actions live in the transform
        category (the registry keeps its eight pinned categories)."""
        specs = {spec.action_id: spec for spec in registry.list_actions()}
        for action_id in ("datetime_parts", "haversine_distance", "datetime_difference"):
            assert action_id in specs
            assert specs[action_id].category == "transform"
        # offset surfaced in the log_transform catalog entry
        offset = registry.get_action("log_transform")[0].params_schema["properties"]["offset"]
        assert offset["minimum"] == 0
        assert "log1p" in offset["description"]

    def test_harness_guarded_flags_reflect_suggest_surface(self):
        """Disclosed pin update (tests/test_studio_actions.py holds the full
        set): the suggest engine now proposes log_transform (skew screen),
        datetime_parts and haversine_distance, and the informational
        harness_guarded flags say so; datetime_difference stays unguarded —
        it is deliberately never auto-proposed (target-identity trap)."""
        guarded = {
            spec.action_id for spec in registry.list_actions() if spec.harness_guarded
        }
        assert {"log_transform", "datetime_parts", "haversine_distance"} <= guarded
        assert "datetime_difference" not in guarded
