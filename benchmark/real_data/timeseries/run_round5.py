"""Round 5 REAL-DATA timeseries revalidation: re-run the four public datasets through
the live pipeline after the timeseries-agent-r5 fixes.

MEASUREMENT ONLY - imports the shared runner, never mutates harness state.

Run from repo root:
    python -m benchmark.real_data.timeseries.run_round5

Uses the cached downloads in benchmark/real_data/timeseries/data/ (re-downloads only
when missing), runs each dataset through HarnessOrchestrator.orchestrate twice
(natural file-derived name + neutral 'uploaded_dataset' probe), extracts the structured
findings/gate evidence the Round-5 fixes claim to change, and writes:
  - results_round5_raw.json  (full machine results, next to this script)
  - a 'round5_revalidation' block merged into ../timeseries_validation.json
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from benchmark.real_data.runner import download, load_rows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

NEUTRAL_NAME = "uploaded_dataset"

DATASETS = [
    {
        "key": "airline",
        "natural_name": "airline_passengers",
        "url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv",
        "local": os.path.join(DATA_DIR, "airline-passengers.csv"),
    },
    {
        "key": "sunspots",
        "natural_name": "monthly_sunspots",
        "url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/monthly-sunspots.csv",
        "local": os.path.join(DATA_DIR, "monthly-sunspots.csv"),
    },
    {
        "key": "beijing",
        "natural_name": "beijing_pm25",
        "url": "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
        "local": os.path.join(DATA_DIR, "beijing_pm25.zip"),
    },
    {
        "key": "aapl",
        "natural_name": "appl_1980_2014",
        "url": "https://raw.githubusercontent.com/guipsamora/pandas_exercises/master/09_Time_Series/Apple_Stock/appl_1980_2014.csv",
        "local": os.path.join(DATA_DIR, "appl_1980_2014.csv"),
    },
]


def _industry_value(payload_or_enum) -> str:
    return getattr(payload_or_enum, "value", str(payload_or_enum))


def run_variant(dataset_name: str, rows: list[dict]) -> dict:
    """Run the live orchestrator pipeline once and extract Round-5-relevant evidence."""
    from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

    orch = HarnessOrchestrator()
    t0 = time.perf_counter()
    resp = orch.orchestrate(OrchestrationRequest(dataset_name=dataset_name, rows=rows))
    elapsed = round(time.perf_counter() - t0, 3)
    payload = resp.primary_harness
    findings = {f.finding_id: f for f in payload.real_data_findings}
    gates = {g.gate_id: g for g in payload.gate_results}

    grid = findings.get("TS_FINDING_02_TEMPORAL_GRID_AND_GAPS")
    miss = findings.get("TS_FINDING_05_TARGET_GAP_MISSINGNESS")
    stat = findings.get("TS_FINDING_03_NON_STATIONARITY_AND_AUTOCORRELATION")
    gate06 = gates.get("TS_GATE_06_TEMPORAL_GRID_COMPLETENESS")
    gate02 = gates.get("TS_GATE_02_CHRONOLOGICAL_ORDER_AND_DUPLICATES")

    out: dict = {
        "dataset_name": dataset_name,
        "routed_industry": _industry_value(payload.industry),
        "routing_correct_to_timeseries": _industry_value(payload.industry) == "timeseries",
        "sub_domain": payload.sub_domain,
        "confidence": round(float(payload.dataset_profile.confidence), 4),
        "seconds": elapsed,
        "rows_used": len(rows),
        "findings_rows_used": payload.dataset_profile.metadata.get("sample_rows_truncated_to"),
        "scores": {k: round(v, 4) for k, v in resp.routing_decision.scores.items()},
    }

    if grid is not None:
        mv = grid.metric_value
        out["grid_finding_02"] = {
            "severity": grid.severity,
            "median_step_seconds": mv.get("median_step_seconds"),
            "sampling_stride": mv.get("sampling_stride"),
            "underlying_median_step_seconds": mv.get("underlying_median_step_seconds"),
            "irregular_gap_intervals": mv.get("irregular_gap_intervals"),
            "estimated_missing_grid_steps": mv.get("estimated_missing_grid_steps"),
            "structural_non_trading_gaps_exempted": mv.get("structural_non_trading_gaps_exempted"),
            "exempted_missing_grid_steps": mv.get("exempted_missing_grid_steps"),
            "inferred_frequency": mv.get("inferred_frequency"),
            "duplicate_key_count": mv.get("duplicate_key_count"),
            "out_of_order_step_count": mv.get("out_of_order_step_count"),
            "unparseable_timestamp_rows": mv.get("unparseable_timestamp_rows"),
            "composite_date_parts": mv.get("composite_date_parts"),
        }
    if gate06 is not None:
        out["gate_06"] = {
            "passed": gate06.passed,
            "details": gate06.details,
            "evidence": gate06.evidence,
        }
    if gate02 is not None:
        out["gate_02"] = {"passed": gate02.passed, "details": gate02.details}
    if miss is not None:
        mv = miss.metric_value
        out["target_missingness_05"] = {
            "severity": miss.severity,
            "target_column": mv.get("target_column"),
            "missing_target_rows": mv.get("missing_target_rows"),
            "sample_rows": mv.get("sample_rows"),
            "sample_missing_ratio": mv.get("sample_missing_ratio"),
            "profile_null_ratio": mv.get("profile_null_ratio"),
        }
    if stat is not None:
        mv = stat.metric_value
        out["stationarity_03"] = {
            "severity": stat.severity,
            "affected_columns": list(stat.affected_columns),
            "first_half_mean": mv.get("first_half_mean"),
            "second_half_mean": mv.get("second_half_mean"),
            "lag1_autocorrelation_rho1": mv.get("lag1_autocorrelation_rho1"),
            "adf_t_stat": mv.get("adf_t_stat"),
            "adf_used_lag": mv.get("adf_used_lag"),
            "kpss_eta_stat": mv.get("kpss_eta_stat"),
            "stationarity_regime": mv.get("stationarity_regime"),
            "adf_kpss_note": mv.get("adf_kpss_note"),
        }

    # P1-4 consistency check: the finding and the gate must agree on the grid audit.
    if grid is not None and gate06 is not None and gate06.evidence:
        ev = gate06.evidence
        mv = grid.metric_value
        out["finding_gate_grid_consistent"] = (
            mv.get("irregular_gap_intervals") == ev.get("irregular_gap_intervals")
            and mv.get("estimated_missing_grid_steps") == ev.get("estimated_missing_grid_steps")
            and mv.get("structural_non_trading_gaps_exempted")
            == ev.get("structural_non_trading_gaps_exempted")
        )
    return out


def run_one(spec: dict) -> dict:
    if not os.path.exists(spec["local"]):
        download(spec["url"], spec["local"])
    rows, total, member = load_rows(spec["local"])
    print(f"[{spec['key']}] {member}: rows_seen={total} rows_used={len(rows)}", flush=True)
    natural = run_variant(spec["natural_name"], rows)
    print(
        f"[{spec['key']}] natural -> {natural['routed_industry']} conf={natural['confidence']} "
        f"{natural['seconds']}s",
        flush=True,
    )
    probe = run_variant(NEUTRAL_NAME, rows)
    print(
        f"[{spec['key']}] probe   -> {probe['routed_industry']} conf={probe['confidence']} "
        f"{probe['seconds']}s",
        flush=True,
    )
    return {
        "spec": {k: spec[k] for k in ("key", "natural_name", "url")},
        "member_file": member,
        "rows_seen": total,
        "rows_used": len(rows),
        "natural": natural,
        "probe": probe,
    }


def build_revalidation_block(results: list[dict]) -> dict:
    by_key = {r["spec"]["key"]: r for r in results}
    air, sun, bei, aapl = by_key["airline"], by_key["sunspots"], by_key["beijing"], by_key["aapl"]

    air_n, air_p = air["natural"], air["probe"]
    sun_n = sun["natural"]
    bei_n = bei["natural"]
    aapl_n = aapl["natural"]

    sun_adf = sun_n.get("stationarity_03", {})
    bei_grid = bei_n.get("grid_finding_02", {})
    bei_miss = bei_n.get("target_missingness_05", {})
    aapl_grid = aapl_n.get("grid_finding_02", {})
    aapl_gate = aapl_n.get("gate_06", {}).get("evidence") or {}

    questions = {
        "airline_routes_to_timeseries": {
            "natural_name": {
                "routed": air_n["routed_industry"],
                "confidence": air_n["confidence"],
                "correct": air_n["routing_correct_to_timeseries"],
            },
            "neutral_name_probe": {
                "routed": air_p["routed_industry"],
                "confidence": air_p["confidence"],
                "correct": air_p["routing_correct_to_timeseries"],
            },
            "before": "routed 'general' (conf 0.185) under both names - below the 0.20 floor",
            "after": (
                "routed 'timeseries' via the minimal-canonical-series affinity floor (P1-6)"
                if air_n["routing_correct_to_timeseries"] and air_p["routing_correct_to_timeseries"]
                else "STILL MISROUTED"
            ),
        },
        "sunspots_monthly_grid_verified": {
            "median_step_seconds": sun_n.get("grid_finding_02", {}).get("median_step_seconds"),
            "irregular_gap_intervals": sun_n.get("grid_finding_02", {}).get("irregular_gap_intervals"),
            "inferred_frequency": sun_n.get("grid_finding_02", {}).get("inferred_frequency"),
            "gate_06_passed": sun_n.get("gate_06", {}).get("passed"),
            "adf_kpss_regime_matrix": {
                "fired": sun_adf.get("adf_t_stat") is not None,
                "adf_t_stat": sun_adf.get("adf_t_stat"),
                "kpss_eta_stat": sun_adf.get("kpss_eta_stat"),
                "stationarity_regime": sun_adf.get("stationarity_regime"),
                "note": sun_adf.get("adf_kpss_note"),
            },
            "before": "claimed complete with median_step_seconds=0.0 (zero deltas computed); ADF/KPSS skipped (n=2820 > 2000 cap)",
            "after": (
                "'YYYY-MM' stamps parse (P1-2); grid actually verified; ADF/KPSS runs under the raised 5000 cap + 5s budget (P1-5)"
                if (sun_n.get("grid_finding_02", {}).get("median_step_seconds", 0) or 0) > 0
                else "GRID STILL NOT VERIFIED"
            ),
        },
        "beijing_pm25_gaps_now_caught": {
            "target_column_audited": bei_miss.get("target_column"),
            "target_column_is_pm25": bei_miss.get("target_column") == "pm2.5",
            "missing_rows_in_findings_sample": bei_miss.get("missing_target_rows"),
            "findings_sample_rows": bei_miss.get("sample_rows"),
            "sample_missing_ratio": bei_miss.get("sample_missing_ratio"),
            "profile_null_ratio_full_file": bei_miss.get("profile_null_ratio"),
            "full_file_ground_truth": "2067/43824 = 4.72% (findings run on core's stride-5 sample of the full file)",
            "sampling_method": "core Round-5 orchestrator: systematic stride-5 sample (8,765 of 43,824 rows) instead of the Round-4 head-truncated 10k window",
            "hourly_grid_median_step_seconds_sampled": bei_grid.get("median_step_seconds"),
            "sampling_stride": bei_grid.get("sampling_stride"),
            "underlying_median_step_seconds": bei_grid.get("underlying_median_step_seconds"),
            "hourly_grid_verified": (
                (
                    bei_grid.get("underlying_median_step_seconds") == 3600.0
                    or bei_grid.get("median_step_seconds") == 3600.0
                )
                and bei_grid.get("irregular_gap_intervals") == 0
                and bei_grid.get("unparseable_timestamp_rows") == 0
            ),
            "hourly_grid_caveat": (
                "verified at the findings sample's resolution: the orchestrator hands the harness a "
                "stride-5 systematic sample, so single-hour gaps below the stride are invisible in "
                "findings (the full-file ground truth 43,824/43,824 hourly steps was verified "
                "independently in the Round-4 diagnostics); gates/findings see a perfectly regular "
                "18,000s = stride x 3,600s sampled grid with zero gaps, zero unparseable rows"
            ),
            "composite_date_parts": bei_grid.get("composite_date_parts"),
            "stationarity_target": bei_n.get("stationarity_03", {}).get("affected_columns"),
            "before": "'No' (row index) audited as target; pm2.5 never selected; hourly grid unverified (median_step 0.0); stationarity ran on the 1..10000 ramp",
            "after": (
                "pm2.5 audited via the shared canonical tokenizer (P1-7); year/month/day/hour composed into one axis (P1-8); 'No' excluded from entity keys (P1-9)"
                if bei_miss.get("target_column") == "pm2.5"
                else "pm2.5 STILL NOT SELECTED"
            ),
        },
        "apple_finding_gate_consistent": {
            "finding_irregular_gap_intervals": aapl_grid.get("irregular_gap_intervals"),
            "finding_estimated_missing_steps": aapl_grid.get("estimated_missing_grid_steps"),
            "finding_weekend_gaps_exempted": aapl_grid.get("structural_non_trading_gaps_exempted"),
            "gate_irregular_gap_intervals": aapl_gate.get("irregular_gap_intervals"),
            "gate_estimated_missing_steps": aapl_gate.get("estimated_missing_grid_steps"),
            "gate_weekend_gaps_exempted": aapl_gate.get("structural_non_trading_gaps_exempted"),
            "finding_gate_grid_consistent": aapl_n.get("finding_gate_grid_consistent"),
            "ground_truth": "1,542 pure-weekend gaps (exempt); 288 weekday exchange-holiday gaps / 713 steps (flagged)",
            "before": "finding flagged ALL 1,830 gaps / 3,797 steps as critical while the gate exempted the 1,542 weekends",
            "after": (
                "finding reuses the gate's structural non-trading-day exemption (P1-4) - one payload, one answer"
                if aapl_n.get("finding_gate_grid_consistent")
                else "STILL CONTRADICTORY"
            ),
        },
    }

    routing_fixed = [
        air_n["routing_correct_to_timeseries"],
        air_p["routing_correct_to_timeseries"],
        sun_n["routing_correct_to_timeseries"],
        bei_n["routing_correct_to_timeseries"],
        aapl_n["routing_correct_to_timeseries"],
    ]
    return {
        "generated": "2026-11-26",
        "agent": "timeseries-agent-r5",
        "runner": "benchmark/real_data.timeseries.run_round5 (HarnessOrchestrator.orchestrate, natural + neutral-name probe)",
        "max_rows": 100000,
        "cached_data": "benchmark/real_data/timeseries/data/",
        "fixes_shipped": [
            "P1-7 pm2.5 canonical-token target selection (core canonical_token consumed)",
            "P1-2 'YYYY-MM' reduced-precision timestamp parsing + tz-naive UTC epochs (Windows pre-1970 safe)",
            "P1-8/P1-9 composite date-part axis composition (core composite_temporal_axis metadata + local fallback) with row-index 'No' excluded from entity keys",
            "P1-5 ADF/KPSS cap raised 2000 -> 5000 with a 5s wall-clock budget (numpy fast path for n >= 600, honest timeout note otherwise)",
            "P1-4 TS_FINDING_02 reuses the gate's structural non-trading-day exemption (shared classifier + gate evidence)",
            "P1-6 minimal canonical two-column (datetime + numeric value) series affinity floor >= 0.30",
        ],
        "questions": questions,
        "per_dataset": {
            r["spec"]["key"]: {
                "natural": {k: v for k, v in r["natural"].items() if k != "scores"},
                "probe": {k: v for k, v in r["probe"].items() if k != "scores"},
            }
            for r in results
        },
        "summary": {
            "routing_accuracy": round(sum(routing_fixed) / len(routing_fixed), 4),
            "routing_detail": (
                f"airline natural={air_n['routed_industry']}/{air_n['confidence']}, "
                f"airline probe={air_p['routed_industry']}/{air_p['confidence']}, "
                f"sunspots={sun_n['routed_industry']}, beijing={bei_n['routed_industry']}, "
                f"aapl={aapl_n['routed_industry']}"
            ),
            "all_four_questions": {
                "airline_routing": bool(air_n["routing_correct_to_timeseries"] and air_p["routing_correct_to_timeseries"]),
                "pm25_gaps_caught": bool(bei_miss.get("target_column") == "pm2.5" and bei_miss.get("missing_target_rows")),
                "sunspots_grid_verified": bool((sun_n.get("grid_finding_02", {}).get("median_step_seconds") or 0) > 0),
                "apple_finding_gate_consistent": bool(aapl_n.get("finding_gate_grid_consistent")),
            },
        },
    }


def main() -> None:
    results: list[dict] = []
    for spec in DATASETS:
        results.append(run_one(spec))

    raw_path = os.path.join(HERE, "results_round5_raw.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"saved -> {raw_path}", flush=True)

    block = build_revalidation_block(results)
    validation_path = os.path.join(os.path.dirname(HERE), "timeseries_validation.json")
    with open(validation_path, "r", encoding="utf-8") as f:
        validation = json.load(f)
    validation["round5_revalidation"] = block
    with open(validation_path, "w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2, ensure_ascii=False, default=str)
    print(f"merged round5_revalidation -> {validation_path}", flush=True)

    print("\n=== ROUND 5 REVALIDATION SUMMARY ===")
    print(json.dumps(block["summary"], indent=2))


if __name__ == "__main__":
    main()
