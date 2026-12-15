"""Wave 10 batch B, fix 2 — the public-utilities/infrastructure routing
branch (KC16 finding 1, the routing-family issue now third-measured).

The measured misroute (docs/research/2026-practitioner-research/
kaggle-reality-check/KC16_drivendata_pump_it_up.md, finding 1): DrivenData
Pump it Up water-point data routed to ecommerce/merchandising at conf 0.36
— matched purely on 'quantity'/'quantity_group' tokens ("how much water" is
not order quantity) — and the ECM GMV/RFM insights it emitted were
artifacts. Same family as KC1's Ames housing->accounting ('dpo' inside
'EnclosedPorch', conf 0.20) and KC14's 3/4 insurance comps missing their
harness: a niche domain with no specialized harness falls to whatever
token-overreaches first.

The fix (services/router_service/classifier.py +
services/orchestrator_service/orchestrator.py): an honest branch keyed on
keyword/vocabulary EVIDENCE — >= 1 water/utility/infrastructure primary
token (pump, water, waterpoint, meter, grid, utility, infrastructure) AND
>= 3 tokens of the measured KC16 column shape (construction_year,
gps_height, population, latitude, longitude, source, scheme, basin). When
the shape fires (and the dataset is not a dedicated timeseries — rule 4's
marker evidence wins), every specialized score is capped below
min_confidence so the route lands on the GENERAL fallback carrying a
public-utilities sub_domain whose gate set is exactly the honest CORE
screens KC16 measured firing correctly on this data (high-missingness,
sentinel, zero-inflation) — no invented domain gates.
"""

from __future__ import annotations

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.orchestrator_service.orchestrator import (
    GeneralFallbackHarness,
    HarnessOrchestrator,
    OrchestrationRequest,
)
from services.router_service.classifier import (
    DomainRouterClassifier,
    public_utilities_shape_evidence,
)


def _kc16_rows(rows: int = 120) -> list[dict]:
    """The KC16 Pump it Up training-value schema shape (DrivenData #7,
    target included), 0-coded sentinels at the measured ~1/3 shares and the
    string-heavy water-point columns. Deterministic modular arithmetic
    only."""
    out: list[dict] = []
    for i in range(rows):
        out.append(
            {
                "id": i,
                "amount_tsh": 0.0 if i % 3 else 500.0 * (1 + i % 4),
                "date_recorded": "2011-03-01",
                "gps_height": 0 if i % 3 == 1 else -63 + (i * 7 % 2823),
                "longitude": 32.9 if i % 2 else 0.0,
                "latitude": -2.2 if i % 2 else -0.5,
                "basin": "Lake Victoria" if i % 2 else "Pangani",
                "region": "Iringa" if i % 2 else "Arusha",
                "population": 0 if i % 3 == 2 else 1 + (i * 11 % 30500),
                "scheme_management": "VWC" if i % 4 else "Private",
                "permit": "True" if i % 3 else "",
                "construction_year": 0 if i % 3 == 0 else 1960 + (i * 7 % 56),
                "extraction_type": "gravity" if i % 2 else "submersible",
                "management": "vwc" if i % 4 else "company",
                "payment": "pay monthly" if i % 4 else "never pay",
                "water_quality": "soft" if i % 6 else "salty",
                "quantity": "enough" if i % 5 else "insufficient",
                "source": "spring" if i % 3 else "rainwater harvesting",
                "source_class": "groundwater" if i % 3 else "surface",
                "waterpoint_type": "communal standpipe" if i % 4 else "hand pump",
                "status_group": ["functional", "non functional", "functional needs repair"][i % 3],
            }
        )
    return out


def _kc16_profile():
    return profile_tabular_data("pump_it_up", _kc16_rows())


class TestPublicUtilitiesShapeEvidence:
    def test_kc16_schema_fires_with_the_measured_tokens(self) -> None:
        fires, tokens = public_utilities_shape_evidence(_kc16_profile())
        assert fires
        assert "water" in tokens and "waterpoint" in tokens  # primary vocabulary
        for shape_token in (
            "construction_year",
            "gps_height",
            "population",
            "latitude",
            "longitude",
            "source",
            "scheme",
        ):
            assert shape_token in tokens  # the measured KC16 column shape

    def test_shape_without_primary_vocabulary_never_fires(self) -> None:
        """The conjunction guard, face 1: shape tokens alone (an ecommerce
        utm_source + a taxi-style lat/lon pair) never fire the branch."""
        rows = [
            {
                "utm_source": "newsletter",
                "pickup_latitude": 40.7,
                "dropoff_longitude": -73.9,
                "order_value": float(i),
            }
            for i in range(30)
        ]
        fires, _ = public_utilities_shape_evidence(profile_tabular_data("marketing", rows))
        assert not fires

    def test_primary_vocabulary_without_shape_never_fires(self) -> None:
        """The conjunction guard, face 2: water words without the
        infrastructure column shape (a bottled-water sales catalog) never
        fire the branch."""
        rows = [
            {
                "product_name": "spring water 500ml",
                "water_type": "still" if i % 2 else "sparkling",
                "unit_price": 1.2,
                "order_id": i,
            }
            for i in range(30)
        ]
        fires, _ = public_utilities_shape_evidence(profile_tabular_data("beverage_catalog", rows))
        assert not fires


class TestKc16Routing:
    def test_kc16_shape_no_longer_routes_ecommerce(self) -> None:
        """THE negative pin: the measured KC16 misroute (ecommerce at conf
        0.36 on 'quantity' tokens) is dead — every specialized score is
        capped below min_confidence and the route lands on GENERAL with the
        suppression signal recorded on the capped industries."""
        decision = DomainRouterClassifier().route(_kc16_profile())
        assert decision.primary_industry == IndustryType.GENERAL
        assert decision.scores["ecommerce"] < 0.20
        assert "suppressed:public_utilities_shape" in (
            decision.matched_signals.get("ecommerce") or []
        )
        # transparency: the scores stay visible and the rationale names the
        # recognized shape and the honest destination.
        assert "public-utilities" in decision.rationale
        assert "KC16" in decision.rationale

    def test_kc16_orchestration_lands_public_utilities_subdomain(self) -> None:
        """THE positive pin: the orchestrated KC16 shape runs under the
        GENERAL fallback with the public-utilities sub_domain, and the gate
        set is exactly the minimal honest set — the general gates plus the
        CORE screens KC16 measured firing correctly on this data (no
        invented domain gates: nothing ECM/BNK/... nothing specialized)."""
        response = HarnessOrchestrator().orchestrate(
            OrchestrationRequest(
                dataset_name="pump_it_up",
                rows=_kc16_rows(),
                include_secondary_perspectives=False,
            )
        )
        assert response.routing_decision.primary_industry == IndustryType.GENERAL
        payload = response.primary_harness
        assert payload.industry == IndustryType.GENERAL
        assert payload.sub_domain == "public_utilities_and_infrastructure"
        gate_ids = [gate.gate_id for gate in payload.quality_gates]
        assert gate_ids == ["gen_gate_empty_or_constant", "gen_gate_high_missingness"]
        # the CORE screens that already fire correctly on this data
        # (KC16's own real findings) keep firing under the new sub_domain:
        finding_ids = {finding.finding_id for finding in payload.real_data_findings}
        assert "core_stat_sentinel_numeric_columns" in finding_ids
        sentinel = next(
            finding
            for finding in payload.real_data_findings
            if finding.finding_id == "core_stat_sentinel_numeric_columns"
        )
        flagged = {
            entry["column"]: entry
            for entry in sentinel.metric_value["columns"]
        }
        # the 0-sentinel repair gap (KC16 finding 2) closes under the new
        # branch too: construction_year/gps_height/population are flagged
        # with the zero-sentinel evidence.
        assert set(flagged) >= {"construction_year", "gps_height", "population"}
        assert all(
            flagged[column]["evidence"] == "zero-sentinel on semantic-prior column"
            for column in ("construction_year", "gps_height", "population")
        )
        assert "public_utilities_and_infrastructure" in payload.system_prompt_directive
        # the route is NOT low-evidence: the branch recognized the domain
        # vocabulary, so the Round-5 "insufficient domain evidence" directive
        # (which would contradict the sub_domain and the rationale) stays out.
        assert "LOW DOMAIN EVIDENCE" not in payload.system_prompt_directive
        assert all(
            item.item_id != "chk_core_low_evidence_directive"
            for item in payload.agent_checklist
        )

    def test_general_fallback_subdomain_is_unchanged_without_the_shape(self) -> None:
        """A generic tabular dataset keeps the plain general_tabular_eda
        sub_domain — the branch is additive, not a rewrite."""
        rows = [{"a": float(i), "b": i % 3, "y": i % 2} for i in range(40)]
        profile = profile_tabular_data("generic_probe", rows)
        assert GeneralFallbackHarness().detect_sub_domain(profile) == "general_tabular_eda"


class TestRoutingFamilyRegressions:
    def test_ecommerce_dataset_still_routes_ecommerce(self) -> None:
        """The negative test's other face: a REAL ecommerce schema
        (Instacart-like basket shape) keeps its ecommerce route untouched —
        the branch suppresses nothing it should not."""
        rows = [
            {
                "order_id": 1000 + i,
                "product_id": 100 + (i % 40),
                "add_to_cart_order": i % 7,
                "reordered": i % 2,
                "order_number": 1 + i % 10,
                "days_since_prior_order": i % 30,
                "order_dow": i % 7,
                "order_hour_of_day": i % 24,
                "user_cookie_id": f"u{i % 9}",
            }
            for i in range(60)
        ]
        decision = DomainRouterClassifier().route(profile_tabular_data("instacart_basket", rows))
        assert decision.primary_industry == IndustryType.ECOMMERCE
        assert not any(
            "suppressed:public_utilities_shape" in signal
            for signals in decision.matched_signals.values()
            for signal in signals
        )

    def test_dedicated_timeseries_water_utility_keeps_timeseries_route(self) -> None:
        """The branch yields to dedicated-timeseries evidence (rule 4's
        marker set): a smart building-meter forecast shape that also carries
        water/utility vocabulary keeps its TIMESERIES route — the branch is
        not a forecast-shape killer."""
        rows = [
            {
                "building_id": i % 5,
                "meter_reading": float(i % 90),
                "meter_id": i % 3,
                "timestamp": "2024-01-01T00:00:00",
                "water_usage": float(i % 40),
                "site_latitude": 40.7 + (i % 3),
                "site_longitude": -73.9 - (i % 2),
                "population_served": 100 + (i % 50),
            }
            for i in range(60)
        ]
        decision = DomainRouterClassifier().route(
            profile_tabular_data("building_meter_forecast", rows)
        )
        assert decision.primary_industry == IndustryType.TIMESERIES
