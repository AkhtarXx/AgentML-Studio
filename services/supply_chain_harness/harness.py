"""Supply Chain, Logistics & Manufacturing Industry Data Analysis Harness implementation."""

from __future__ import annotations

import math
import re
import statistics
from datetime import datetime, timedelta
from typing import Any

import libs.harness_core.models as _core_models
from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import (
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    DatasetProfile,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from services.supply_chain_harness.playbooks import (
    ANALYSIS_ANGLES_LIBRARY,
    COMPETITION_INSIGHTS_LIBRARY,
    FIELD_GUIDANCE_TEMPLATES,
    QUALITY_GATES_LIBRARY,
    SUB_DOMAINS,
)

_CORE_SC_KEYWORDS: dict[str, float] = {
    "inventory": 1.3,
    "on_hand": 1.4,
    "on_hand_inventory": 1.5,
    "soh": 1.5,
    "safety_stock": 1.5,
    "reorder_point": 1.5,
    "rop": 1.4,
    "stockout": 1.4,
    "stockout_flag": 1.4,
    "short_pick_qty": 1.5,
    "backorder": 1.3,
    "replenishment": 1.4,
    "fill_rate": 1.3,
    "lead_time": 1.5,
    "lead_time_days": 1.5,
    "transit_time": 1.3,
    "otif": 1.6,
    "otif_flag": 1.6,
    "on_time": 1.1,
    "in_full": 1.2,
    "shipment": 1.2,
    "shipment_id": 1.4,
    "bl_shipment_id": 1.5,
    "manifest_id": 1.4,
    "container_id": 1.4,
    "wave_id": 1.4,
    "carrier": 1.2,
    "carrier_id": 1.2,
    "carrier_scac": 1.5,
    "supplier": 1.2,
    "supplier_id": 1.2,
    "warehouse": 1.2,
    "warehouse_id": 1.4,
    "depot_warehouse_id": 1.5,
    "sku": 1.0,
    "sku_id": 1.2,
    "parent_sku_id": 1.5,
    "component_sku_id": 1.5,
    "part_sku_id": 1.5,
    "uom": 1.3,
    "unit_of_measure": 1.3,
    "bom": 1.3,
    "bom_qty_per": 1.6,
    "moq": 1.4,
    "po_number": 1.4,
    "po_date": 1.5,
    "grn_date": 1.5,
    "promised_date": 1.3,
    "actual_delivery_date": 1.3,
    "received_qty": 1.3,
    "good_qty": 1.5,
    "scrap_qty": 1.5,
    "oee": 1.6,
    "oee_pct": 1.6,
    "rul": 1.6,
    "remaining_useful_life": 1.6,
    "unit_number": 1.5,
    "time_in_cycles": 1.6,
    "op_setting_1": 1.5,
    "op_setting_2": 1.5,
    "op_setting_3": 1.5,
    "machine_id": 1.4,
    "workcenter_machine_id": 1.5,
    "reactor_machine_id": 1.5,
    "wafer_id": 1.4,
    "lot_id": 1.3,
    "batch_id": 1.2,
    "unit_id": 1.2,
    "station_id": 1.3,
    "scrap": 1.3,
    "defect": 1.2,
    "downtime": 1.3,
    "downtime_min": 1.4,
    "planned_prod_min": 1.4,
    "mtbf": 1.4,
    "mttr": 1.4,
    "tool_wear": 1.4,
    "order_qty": 1.2,
    "ordered_qty": 1.2,
    "delivered_qty": 1.3,
    "freight_cost": 1.3,
    "freight_cost_usd": 1.4,
    "demurrage_days": 1.5,
    "excursion_temp_c": 1.4,
    # --- Round 5: natural-language shipment/freight/delivery vocabulary ------
    # Real public supply-chain datasets speak Title Case headers ("Shipment
    # Mode", "Scheduled Delivery Date", "Days for shipping (real)", "Vendor
    # INCO Term", "Freight Cost (USD)") which the exact snake_case vocabulary
    # above scores zero. These tokens are matched against normalized headers
    # (see _norm_header) so natural-language columns finally produce supply
    # chain affinity signals (complements the router's SC context boost).
    "shipment_mode": 1.1,
    "ship_mode": 1.1,
    "shipping": 0.9,
    "freight": 1.1,
    "delivery": 0.9,
    "delivery_date": 1.2,
    "scheduled_delivery": 1.2,
    "late_delivery_risk": 1.2,
    "inco_term": 1.3,
    "unit_price": 0.9,
    "pack_price": 1.0,
}

_NON_SC_EXCLUSION_TOKENS: set[str] = {
    # Banking
    "fico",
    "dpd",
    "days_past_due",
    "lgd",
    "ead",
    "loan_id",
    "aml",
    "sk_id_curr",
    "amt_credit",
    "transactiondt",
    "isfraud",
    # Accounting
    "debit",
    "credit",
    "gl_account",
    "journal_id",
    "je_id",
    "trial_balance",
    "belnr",
    "hkont",
    "dmbtr",
    "shkzg",
    # Healthcare
    "icd10",
    "drg",
    "drg_code",
    "sofa",
    "sepsis",
    "sepsislabel",
    "patient_id",
    "subject_id",
    "hadm_id",
    "icustay_id",
    "mrn",
    "spo2",
    "o2sat",
    # HR
    "compa_ratio",
    "attrition",
    "employee_id",
    "employeenumber",
    "exit_interview",
    "bradford_factor",
    "monthlyincome",
    "yearsatcompany",
    # E-Commerce
    "order_purchase_timestamp",
    "review_score",
    "add_to_cart_order",
    "reordered",
    # Time-Series pure telemetry / forecasting
    "series_id",
    "route_series_id",
    "queue_series_id",
    "contract_series_id",
    "sensor_id",
    "host_sensor_id",
    "inverter_sensor_id",
    "rolling_zscore",
    "wm_yr_wk",
    "snap_ca",
    "stateholiday",
    "onpromotion",
}

_BOSCH_STATION_COL_REGEX = re.compile(r"^L\d+_S\d+_[FD]\d+$", re.IGNORECASE)
_CMAPSS_SENSOR_COL_REGEX = re.compile(r"^(s_\d+|sensor_\d+|op_setting_\d+)$", re.IGNORECASE)

_ON_HAND_REGEX = re.compile(
    r"(^|_)(on_hand|on_hand_inventory|on_hand_qty|soh|ending_inventory|current_stock|stock_level|available_inventory)($|_)",
    re.IGNORECASE,
)

_STOCKOUT_FLAG_REGEX = re.compile(
    r"(^|_)(stockout|stockout_flag|is_stockout|out_of_stock|short_pick_qty)($|_)",
    re.IGNORECASE,
)

_DEMAND_OR_SALES_REGEX = re.compile(
    r"(^|_)(demand|demand_qty|sales|sales_qty|sold_qty|shipped_qty|delivered_qty|received_qty|consumption)($|_)",
    re.IGNORECASE,
)

_ORDER_QTY_REGEX = re.compile(
    r"(^|_)(order_qty|ordered_qty|po_qty|replenishment_qty|purchase_qty)($|_)",
    re.IGNORECASE,
)

_LEAD_TIME_REGEX = re.compile(
    r"(^|_)(lead_time|lead_time_days|transit_time|transit_days|cycle_time|rul|remaining_useful_life|time_in_cycles|demurrage_days|detention_days|dwell_days)($|_)",
    re.IGNORECASE,
)

_LEAKAGE_REGEX = re.compile(
    r"(^|_)(post_inspection_scrap|scrap_disposition|recall_flag|warranty_claim|post_failure_|repair_invoice|root_cause_after_fault|final_scrap_code|post_delivery_claim|scrap_tag|scrap_reason_code|recall_disposition)",
    re.IGNORECASE,
)

_UOM_REGEX = re.compile(
    r"(^|_)(uom|unit_of_measure|base_uom|order_uom|pack_unit)($|_)",
    re.IGNORECASE,
)

# --- Cold-chain (S1) -----------------------------------------------------------
# Cold-chain context tokens (reefer / pharma / vaccine / cold_chain). The 2-8 C
# band is the WHO/PAHO/CDC storage condition for vaccines and most biologic
# pharmaceuticals (WHO Controlled Temperature Chain; CDC Vaccine Storage &
# Handling Toolkit).
_COLD_CHAIN_CONTEXT_TOKENS: set[str] = {
    "reefer",
    "reefer_container",
    "pharma",
    "pharmaceutical",
    "pharmaceuticals",
    "vaccine",
    "vaccines",
    "vax",
    "cold_chain",
    "coldchain",
    "insulin",
    "biologic",
    "biologics",
    "biopharma",
}
_COLD_CHAIN_BAND_C: tuple[float, float] = (2.0, 8.0)
_SETPOINT_TEMP_REGEX = re.compile(
    r"(^|_)(set_temp|setpoint|set_point|target_temp|target_temperature)($|_)",
    re.IGNORECASE,
)
_COLD_CHAIN_PRODUCT_COL_REGEX = re.compile(
    r"(product|item|goods|cargo|commodity|material)", re.IGNORECASE
)
# Product/shipment temperature READING columns (the measured value, not the
# setpoint). `excursion_temp_c`, `product_temp_c`, `temp_c`, `temperature` ...
_COLD_TEMP_READING_COL_REGEX = re.compile(
    r"(^|_)(temp|temperature)(_(c|f|k)|_celsius|_reading|_probe|_logger|_excursion)?($|_)",
    re.IGNORECASE,
)
# Ambient / equipment-loop temperatures are never band-checked against the
# product cold-chain storage band.
_COLD_AMBIENT_EXCLUDE_REGEX = re.compile(
    r"(^|_)(ambient|outside|external|room|air|dry_bulb|wet_bulb|dock|warehouse|chiller|evaporator|engine|exhaust|bearing|reaction)($|_)",
    re.IGNORECASE,
)
_EXCURSION_MINUTES_COL_NAMES = {
    "excursion_minutes",
    "excursion_mins",
    "excursion_duration_min",
    "excursion_duration_minutes",
}

# --- OTIF window / benchmarks (S2; Round 7 P1.10: per-retailer profiles) -------
# Walmart MABD (must-arrive-by-date) window: deliveries may arrive at most
# `otif_early_window_days` before the promised date; earlier arrivals count as
# On-Time MISSES (Walmart OTIF program since Feb 2024; SPS Commerce).
# Round 7 (P1.10 / L11 F1-F3): OTIF targets are PER-RETAILER, not universal.
# 98% on-time / 95% in-full with a 3%-of-COGS chargeback is the WALMART
# COLLECT-READY named profile only (Walmart prepaid is reported ~90% on-time;
# Target/Amazon windows, thresholds and penalty shapes differ and are NOT
# encoded as facts here). The default target is 95% PROVISIONAL until the
# retailer profile is confirmed via `otif_retailer_profile` metadata (or the
# explicit `otif_on_time_target_pct` / `otif_in_full_target_pct` overrides).
_OTIF_PROFILE_WALMART_COLLECT_READY = "walmart_collect_ready"
_WALMART_PROFILE_ALIASES = frozenset({"walmart", "walmart_collect", "walmart_collect_ready"})
_DEFAULT_OTIF_EARLY_WINDOW_DAYS = 1.0
_DEFAULT_OTIF_ON_TIME_TARGET_PCT = 95.0  # provisional default - confirm retailer profile
_DEFAULT_OTIF_IN_FULL_TARGET_PCT = 95.0
_OTIF_FINE_PCT_OF_COGS = 3.0
_EARLIEST_ALLOWED_COL_NAMES = {
    "earliest_allowed_date",
    "earliest_date",
    "ship_not_before",
    "must_arrive_not_before",
}
_PER_UNIT_COST_COL_NAMES = {
    "unit_cost_usd",
    "unit_cost",
    "cost_per_unit_usd",
    "cogs_per_unit_usd",
    "unit_cogs_usd",
    "cogs_per_case_usd",
    "unit_price_usd",
}

# --- SPC capability (S3) ---------------------------------------------------------
_USL_COL_REGEX = re.compile(r"(^|_)usl($|_)|upper_spec", re.IGNORECASE)
_LSL_COL_REGEX = re.compile(r"(^|_)lsl($|_)|lower_spec", re.IGNORECASE)
# Round 7 (P1.10 / L11 F19): Cpk < 1.33 is a common INDUSTRY CONVENTION
# (automotive/AIAG minimum; 1.67 for safety-critical characteristics), NOT a
# NIST/universal standard - label it a convention wherever it is reported.
_SPC_CAPABILITY_THRESHOLD = 1.33
_WITHIN_SPEC_FLAG_COL_NAMES = {"within_spec_flag", "in_spec_flag", "spec_ok_flag"}

# --- ABC-XYZ service levels (S5) --------------------------------------------------
_ABC_CLASS_COL_NAMES = {"abc_class", "abc"}
_XYZ_CLASS_COL_NAMES = {"xyz_class", "xyz"}
_Z_BY_ABC_CLASS: dict[str, float] = {"A": 2.33, "B": 1.96, "C": 1.65}
_CSL_PCT_BY_ABC_CLASS: dict[str, float] = {"A": 99.0, "B": 97.5, "C": 95.0}
# Croston's method / Syntetos-Boylan (SBA) bias-corrected steering for lumpy
# or intermittent demand (Hyndman & Athanasopoulos, fpp3 §13.2; Syntetos &
# Boylan 2005 ADI/CV^2 cutoffs).
_CROSTON_ALPHA = 0.1
_SYNTETOS_ADI_CUTOFF = 1.32
_SYNTETOS_CV2_CUTOFF = 0.49
_LUMPY_ZERO_SHARE_CUTOFF = 0.40
_SAFETY_STOCK_COL_NAMES = {"safety_stock", "ss", "safety_stock_qty"}

# --- SPC capability cross-check columns (S3) ---------------------------------------
_CPK_REPORTED_COL_NAMES = {"cpk_index", "cpk", "cpk_value", "process_capability_index"}

_MACHINE_UNIT_REGEX = re.compile(
    r"(^|_)(machine_id|workcenter_machine_id|reactor_machine_id|unit_id|unit_number|engine_id|equipment_id|asset_id|lot_id|wafer_id|batch_id)($|_)",
    re.IGNORECASE,
)


def _tokenize(text: str) -> set[str]:
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text).lower()
    parts = [p for p in re.split(r"[^a-z0-9]+", normalized) if p]
    tokens = set(parts)
    tokens.add(normalized.strip("_"))
    for i in range(len(parts) - 1):
        tokens.add(f"{parts[i]}_{parts[i + 1]}")
    return tokens


def _norm_header(name: str) -> str:
    """Canonicalize a raw column header onto the harness snake_case vocabulary.

    Round-5 header-normalization layer: real public supply-chain datasets use
    Title Case, spaces, parentheses, units and BOMs ('Days for shipping (real)',
    'Shipment Mode', 'Freight Cost (USD)', 'PO / SO #', '\\ufeffid') while the
    harness pattern/keyword/findings vocabulary is snake_case. Examples:
    'Days for shipping (real)' -> 'days_for_shipping_real',
    'Shipment Mode'            -> 'shipment_mode',
    'PO / SO #'                -> 'po_so',
    'Late_delivery_risk'       -> 'late_delivery_risk' (already canonical).
    """
    s = str(name).replace("\ufeff", "")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def _norm_lookup(profile: DatasetProfile) -> dict[str, str]:
    """Map normalized snake_case header -> original column name (first wins)."""
    out: dict[str, str] = {}
    for col in profile.columns:
        n = _norm_header(col.name)
        if n and n not in out:
            out[n] = col.name
    return out


def _to_float(val: Any) -> float | None:
    """Parse numeric values including dirty currency, parenthesized negatives, percentages, and NaNs."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"n/a", "na", "null", "none", "nan", "inf", "-inf", "-", "--", "."}:
            return None
        is_neg_paren = s.startswith("(") and s.endswith(")")
        if is_neg_paren:
            s = s[1:-1].strip()
        s = s.replace("$", "").replace(",", "").replace("€", "").replace("£", "").strip()
        if s.endswith("%"):
            s = s[:-1].strip()
        try:
            f = float(s)
            if math.isnan(f) or math.isinf(f):
                return None
            return -f if is_neg_paren else f
        except ValueError:
            return None
    return None


def _parse_date(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val
    s = str(val).strip()
    if not s or s.lower() in {"n/a", "na", "null", "none", "nan"}:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        # Round 5: real shipment registers (USAID SCMS) ship '%d-%b-%y'
        # ("2-Jun-06") and 2-digit-year ("%m/%d/%y") date cells.
        "%d-%b-%y",
        "%d-%b-%Y",
        "%m/%d/%y",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _cv_squared(vals: list[float]) -> float:
    """Mean-normalized variance (squared coefficient of variation, CV^2)."""
    if len(vals) < 2:
        return 0.0
    mean_v = statistics.mean(vals)
    var_v = statistics.pvariance(vals)
    if abs(mean_v) < 1e-9:
        return 99.0 if var_v > 1e-9 else 0.0
    return var_v / (mean_v ** 2)


def _normalized_bwr(order_vals: list[float], demand_vals: list[float]) -> float:
    """Mean-normalized Bullwhip Ratio BWR = (Var(O)/mean(O)^2) / (Var(D)/mean(D)^2).

    This is the CV^2 ratio defined in analysis angle SC_04 and Lee, Padmanabhan
    & Whang (1997): normalizing each variance by its own mean^2 removes pure
    mean-shift effects so only genuine amplification remains.
    """
    cv2_o = _cv_squared(order_vals)
    cv2_d = _cv_squared(demand_vals)
    if cv2_d <= 1e-12:
        return 99.0 if cv2_o > 1e-12 else 1.0
    return cv2_o / cv2_d


def _croston_forecast(series: list[float], alpha: float = _CROSTON_ALPHA) -> float:
    """Croston's method forecast for an intermittent (zero-inflated) demand series.

    Separates demand SIZE and inter-arrival INTERVAL, smoothing each with SES
    at `alpha`, updating only on non-zero demand periods (Croston 1972; fpp3
    §13.2). Returns z/p, or 0.0 when the series has no demand at all.
    """
    z: float | None = None
    p: float | None = None
    last_demand_t: int | None = None
    for t, v in enumerate(series, start=1):
        if v > 1e-9:
            if z is None or p is None or last_demand_t is None:
                z = v
                p = float(t)
            else:
                gap = float(t - last_demand_t)
                z += alpha * (v - z)
                p += alpha * (gap - p)
            last_demand_t = t
    if z is None or p is None or p <= 1e-9:
        return 0.0
    return z / p


def _croston_fitted_series(series: list[float], alpha: float = _CROSTON_ALPHA) -> list[float]:
    """Strictly causal per-period Croston rate forecasts (state BEFORE each period).

    fitted[t] is the z/p estimate an analyst would have issued for period t using
    only periods 1..t-1 (0.0 before the first demand is observed). Feeding these
    one-step-ahead forecasts to the error metric is the standard way to score a
    Croston/SBA fit on an intermittent series.
    """
    fitted: list[float] = []
    z: float | None = None
    p: float | None = None
    last_demand_t: int | None = None
    for t, v in enumerate(series, start=1):
        fitted.append(0.0 if z is None or p is None or p <= 1e-9 else z / p)
        if v > 1e-9:
            if z is None or p is None or last_demand_t is None:
                z = v
                p = float(t)
            else:
                gap = float(t - last_demand_t)
                z += alpha * (v - z)
                p += alpha * (gap - p)
            last_demand_t = t
    return fitted


def _maape(actuals: list[float], forecasts: list[float]) -> float:
    """MAAPE — mean arctan absolute percentage error (Kim & Kim 2016).

    MAAPE = mean(arctan(|y - y_hat| / |y|)): bounded in [0, pi/2] and
    zero-division-proof, unlike MAPE which explodes to infinity on zero actuals.
    A zero actual with a non-zero forecast contributes arctan(inf) = pi/2; a
    perfect zero-vs-zero forecast contributes 0. This is the percentage-error
    metric the MAPE-trap guidance recommends for zero-inflated intermittent demand.
    """
    ratios: list[float] = []
    for actual, forecast in zip(actuals, forecasts):
        abs_error = abs(actual - forecast)
        scale = abs(actual)
        if scale == 0.0:
            ratios.append(0.0 if abs_error == 0.0 else math.pi / 2.0)
        else:
            ratios.append(math.atan(abs_error / scale))
    return statistics.mean(ratios) if ratios else 0.0


def _demand_pattern_stats(series: list[float]) -> dict[str, Any]:
    """Classify a demand series with Syntetos-Boylan ADI/CV^2 cutoffs + Croston/SBA.

    Pattern grid (Syntetos & Boylan 2005): smooth (ADI < 1.32, CV^2 < 0.49),
    intermittent (ADI >= 1.32, CV^2 < 0.49), erratic (ADI < 1.32, CV^2 >= 0.49),
    lumpy (ADI >= 1.32, CV^2 >= 0.49). Lumpy/intermittent series get Croston /
    SBA steering instead of normal-approximation safety stock.

    Wave 0 (TS batch): the Kostencko & Hyndman (2006) diagonal refinement is
    reported ALONGSIDE the primary SBC label — "use SBA whenever
    CV^2 > 2 - (3/2)*ADI" (the diagonal crosses the ADI axis at the 4/3 limit,
    not SBC's 1.32). `kh_sba_recommended` never reclassifies `demand_pattern`;
    `croston_sba_maape` scores the causal Croston fit with the zero-division-proof
    MAAPE (Kim & Kim 2016) instead of MAPE, which is undefined on zero-demand
    periods.
    """
    n = len(series)
    nonzero = [v for v in series if v > 1e-9]
    zero_share = round(1.0 - (len(nonzero) / n), 4) if n else 0.0
    if not nonzero:
        return {
            "periods": n,
            "zero_demand_share": zero_share,
            "adi_average_demand_interval": None,
            "nonzero_size_cv2": 0.0,
            "demand_pattern": "no_demand",
            "croston_forecast": 0.0,
            "sba_forecast": 0.0,
            "kh_sba_recommended": False,
            "croston_sba_maape": round(_maape(series, _croston_fitted_series(series)), 4),
            "recommended_method": "dead_stock_review",
        }
    adi = round(n / len(nonzero), 4)
    size_cv2 = round(_cv_squared(nonzero), 4) if len(nonzero) >= 2 else 0.0
    if adi < _SYNTETOS_ADI_CUTOFF and size_cv2 < _SYNTETOS_CV2_CUTOFF:
        pattern = "smooth"
    elif adi >= _SYNTETOS_ADI_CUTOFF and size_cv2 < _SYNTETOS_CV2_CUTOFF:
        pattern = "intermittent"
    elif adi < _SYNTETOS_ADI_CUTOFF and size_cv2 >= _SYNTETOS_CV2_CUTOFF:
        pattern = "erratic"
    else:
        pattern = "lumpy"
    croston = round(_croston_forecast(series), 4)
    sba = round(croston * (1.0 - _CROSTON_ALPHA / 2.0), 4)
    # Kostencko & Hyndman (2006): SBA whenever CV^2 > 2 - (3/2)*ADI. The diagonal
    # crosses the ADI axis at 4/3, so beyond ADI = 4/3 SBA is always preferred;
    # the genuine disagreement band with SBC's intermittent quadrant is
    # 1.32 <= ADI < 4/3 with tiny CV^2. Reported alongside, never reclassifying.
    kh_sba_recommended = size_cv2 > (2.0 - 1.5 * adi)
    maape = round(_maape(series, _croston_fitted_series(series)), 4)
    return {
        "periods": n,
        "zero_demand_share": zero_share,
        "adi_average_demand_interval": adi,
        "nonzero_size_cv2": size_cv2,
        "demand_pattern": pattern,
        "croston_forecast": croston,
        "sba_forecast": sba,
        "kh_sba_recommended": kh_sba_recommended,
        "croston_sba_maape": maape,
        "recommended_method": (
            "croston_sba"
            if pattern in ("lumpy", "intermittent")
            else "ses_or_normal_approx"
        ),
    }


def _is_truthy_flag(val: Any) -> bool:
    if val in (1, True, "1", "true", "True", "yes", "YES", "Y", "y"):
        return True
    fv = _to_float(val)
    return fv is not None and fv > 0


# --- Round 5: value-based amount detection, duplicate & Benford scans ------------
# Name-token monetary columns (normalized header in this priority order).
_AMOUNT_NAME_NORMS: tuple[str, ...] = (
    "line_item_value",
    "invoice_amount",
    "po_amount",
    "order_amount",
    "total_amount",
    "amount",
    "freight_cost_usd",
    "freight_cost",
    "landed_cost",
    "benefit_per_order",
    "order_profit_per_order",
    "order_item_total",
    "unit_price",
    "pack_price",
    "line_item_insurance_usd",
    "unit_cost",
    "unit_cost_usd",
)
# Document-number keys for duplicate payment/shipment group detection (normalized).
# Deliberately excludes bare order_id: an e-commerce order legitimately contains
# many line items; duplicates are defined against document numbers.
_DOC_KEY_NORMS: tuple[str, ...] = (
    "invoice_number",
    "invoicenumber",
    "invoice_no",
    "invoice_id",
    "voucher_id",
    "voucher_no",
    "po_number",
    "po_no",
    "po_so",
    "requisition_id",
    "grn_number",
    "receipt_number",
    "shipment_id",
    "bl_shipment_id",
    "asn_dn",
    "check_number",
    "check_no",
    "chknumber",
)
_VENDOR_KEY_NORMS: tuple[str, ...] = (
    "vendor",
    "vendor_id",
    "vendor_name",
    "supplier",
    "supplier_id",
    "supplier_name",
)
# Nigrini Benford first-digit distribution and nonconformity thresholds.
_BENFORD_FIRST_DIGIT_PROBS: tuple[float, ...] = (
    0.30103, 0.17609, 0.12494, 0.09691, 0.07918, 0.06695, 0.05799, 0.05115, 0.04576,
)
_BENFORD_MAD_NONCONFORMITY = 0.015
_BENFORD_MIN_N = 100  # digit-test reliability guard (Nigrini small-sample floor)


def _benford_first_digit(v: float) -> int | None:
    """Leading significant digit of a positive magnitude, or None."""
    if v is None or v <= 0 or math.isnan(v) or math.isinf(v):
        return None
    try:
        exponent = math.floor(math.log10(v))
        d = int(v / (10.0 ** exponent))
        return d if 1 <= d <= 9 else None
    except (ValueError, OverflowError):
        return None


def _benford_mad_and_chi2(digits: list[int]) -> tuple[float, float, dict[int, float]]:
    """First-digit MAD vs Benford and the chi-square statistic (8 dof)."""
    n = len(digits)
    observed = {d: digits.count(d) / n for d in range(1, 10)}
    mad = sum(abs(observed[d] - _BENFORD_FIRST_DIGIT_PROBS[d - 1]) for d in range(1, 10)) / 9.0
    chi2 = n * sum(
        (observed[d] - _BENFORD_FIRST_DIGIT_PROBS[d - 1]) ** 2 / _BENFORD_FIRST_DIGIT_PROBS[d - 1]
        for d in range(1, 10)
    )
    return round(mad, 5), round(chi2, 3), observed


def _sniff_amount_column(
    profile: DatasetProfile,
    rows: list[dict[str, Any]],
) -> tuple[str | None, dict[str, Any]]:
    """Name-independent monetary-amount detection by value distribution.

    Round-5 fix for the Dallas-style `chksubtot` blind spot: when NO name-token
    amount column exists, numeric columns with currency-scale distributions
    (2-decimal cent quantization, high cardinality, plausible magnitudes,
    majority non-negative) become amount candidates. Telemetry matrices
    (C-MAPSS-style all-numeric sensor grids with no entity/date context) are
    explicitly excluded. Returns (column_name, sniff_evidence) - the evidence
    dict always states the honest sniffing basis.
    """
    if not rows:
        return None, {"basis": "skipped_no_rows"}

    # Transactional-shape guard: a monetary register needs entity/document or
    # date context; a pure numeric matrix is telemetry, not transactions.
    has_context = any(c.dtype != "numeric" for c in profile.columns)
    if not has_context:
        return None, {"basis": "skipped_no_entity_or_date_context_all_numeric_matrix"}

    scan_rows = rows[:2000]
    n_scan = len(scan_rows)
    candidates: list[tuple[str, dict[str, Any]]] = []
    for col in profile.columns:
        norm = _norm_header(col.name)
        if col.dtype != "numeric":
            continue
        if (
            _BOSCH_STATION_COL_REGEX.match(col.name)
            or _CMAPSS_SENSOR_COL_REGEX.match(col.name)
            or _CMAPSS_SENSOR_COL_REGEX.match(norm)
            or any(t in norm for t in ("sensor", "temp", "setting", "cycle", "rpm"))
        ):
            continue  # telemetry channels are never monetary
        if (col.unique_count or 0) < 8:
            continue
        vals: list[float] = []
        for r in scan_rows:
            fv = _to_float(r.get(col.name))
            if fv is not None:
                vals.append(fv)
        if len(vals) < 12 or len(vals) < 0.5 * n_scan:
            continue
        distinct = len(set(vals))
        if distinct < 8:
            continue
        cent_share = sum(1 for v in vals if abs(v * 100.0 - round(v * 100.0)) < 1e-6) / len(vals)
        int_share = sum(1 for v in vals if abs(v - round(v)) < 1e-9) / len(vals)
        abs_sorted = sorted(abs(v) for v in vals)
        median_abs = abs_sorted[len(abs_sorted) // 2]
        nonneg_share = sum(1 for v in vals if v >= 0) / len(vals)
        zero_share = sum(1 for v in vals if abs(v) < 1e-9) / len(vals)
        evidence = {
            "parsed_rows": len(vals),
            "distinct_values": distinct,
            "cent_quantized_share": round(cent_share, 3),
            "integer_only_share": round(int_share, 3),
            "median_abs_value": round(median_abs, 2),
            "max_abs_value": round(abs_sorted[-1], 2),
            "nonnegative_share": round(nonneg_share, 3),
            "zero_share": round(zero_share, 3),
        }
        looks_money = (
            cent_share >= 0.5
            and int_share < 0.98
            and 0.01 <= median_abs <= 1e9
            and abs_sorted[-1] <= 1e12
            and nonneg_share >= 0.5
            and zero_share <= 0.2
        )
        if looks_money:
            candidates.append((col.name, evidence))

    if len(candidates) > 3:
        # Many cent-quantized numeric columns = telemetry/ledger matrix, not a
        # single amount register: sniffing stays silent rather than guessing.
        return None, {
            "basis": "skipped_ambiguous_too_many_currency_scale_candidates",
            "n_candidates": len(candidates),
        }
    if not candidates:
        return None, {"basis": "no_currency_scale_numeric_column_found"}
    best_name, best_ev = max(
        candidates, key=lambda t: (t[1]["cent_quantized_share"], t[1]["distinct_values"])
    )
    best_ev["basis"] = "value_sniffed_distribution"
    best_ev["note"] = (
        "amount column resolved by VALUE SNIFFING (no monetary name token matched): "
        "2-decimal cent quantization + currency-scale magnitudes + high cardinality"
    )
    return best_name, best_ev


def _make_finding(
    finding_id: str,
    title: str,
    severity: str,
    metric_name: str,
    metric_value: Any,
    interpretation: str,
    recommended_action: str,
    affected_columns: list[str] | None = None,
) -> Any:
    finding_cls = getattr(_core_models, "DomainFinding", None)
    payload = {
        "finding_id": finding_id,
        "title": title,
        "severity": severity,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "interpretation": interpretation,
        "recommended_action": recommended_action,
        "affected_columns": affected_columns or [],
    }
    if finding_cls is not None:
        return finding_cls(**payload)
    return payload


class SupplyChainHarness(BaseIndustryHarness):
    """Supply Chain, Logistics & Manufacturing Industry Data Analysis Harness."""

    industry: IndustryType = getattr(IndustryType, "SUPPLY_CHAIN", IndustryType.GENERAL)

    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Compute an affinity score in [0.0, 1.0] for Supply Chain, Logistics & Manufacturing."""
        if not profile.columns and not profile.dataset_name:
            return 0.0

        all_tokens: set[str] = set()
        col_lowers: list[str] = []
        bosch_col_count = 0
        cmapss_col_count = 0

        for col in profile.columns:
            c_lower = col.name.lower()
            norm = _norm_header(col.name)
            col_lowers.append(c_lower)
            if norm and norm != c_lower:
                # Round 5: normalized headers join the exact-name match surface
                # so 'Shipment Mode' matches the `shipment_mode` token etc.
                col_lowers.append(norm)
            all_tokens |= _tokenize(col.name)
            if norm:
                all_tokens |= _tokenize(norm)
            if _BOSCH_STATION_COL_REGEX.match(col.name):
                bosch_col_count += 1
            if _CMAPSS_SENSOR_COL_REGEX.match(col.name):
                cmapss_col_count += 1

        dataset_tokens = _tokenize(profile.dataset_name)
        meta_text = " ".join(
            f"{k} {v}" for k, v in profile.metadata.items() if isinstance(v, (str, int, float))
        )
        meta_tokens = _tokenize(meta_text)

        matched_score = 0.0
        matched_keywords = 0
        for kw, weight in _CORE_SC_KEYWORDS.items():
            if kw in all_tokens or kw in col_lowers:
                matched_score += weight
                matched_keywords += 1
            elif any(
                c.startswith(f"{kw}_") or c.endswith(f"_{kw}")
                for c in col_lowers
                if len(kw) >= 3
            ):
                matched_score += weight * 0.85
                matched_keywords += 1

        if bosch_col_count >= 1:
            matched_score += 4.5 + min(2.0, bosch_col_count * 0.5)
            matched_keywords += 3
        if cmapss_col_count >= 2 or ("unit_number" in col_lowers and "time_in_cycles" in col_lowers):
            matched_score += 4.5
            matched_keywords += 3
        if {"po_date", "grn_date"} <= set(col_lowers) or {"soh", "moq", "rop"} & set(col_lowers):
            matched_score += 3.5
            matched_keywords += 2

        sc_dataset_hints = {
            "supply_chain",
            "supplychain",
            "inventory",
            "replenishment",
            "logistics",
            "shipment",
            "delivery",
            "procurement",
            "freight",
            "distribution",
            "3pl",
            "otif",
            "manufacturing",
            "bosch",
            "cmapss",
            "predictive_maintenance",
            "oee",
            "warehouse",
            "rul",
            "wafer",
            "semiconductor",
            "bom",
            "mrp",
            "demurrage",
            "reefer",
        }
        if (dataset_tokens | meta_tokens) & sc_dataset_hints:
            matched_score += 2.2

        if matched_keywords >= 3:
            matched_score += 1.5

        non_sc_hits = len((all_tokens | set(col_lowers)) & _NON_SC_EXCLUSION_TOKENS)
        if non_sc_hits >= 2 and matched_keywords <= 1 and bosch_col_count == 0 and cmapss_col_count == 0:
            matched_score *= 0.15

        raw_affinity = min(1.0, matched_score / 6.5)
        return round(max(0.0, raw_affinity), 4)

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Classify the dataset into one of the 3 Supply Chain & Manufacturing sub-domains."""
        hint = str(profile.metadata.get("sub_domain", "")).strip().lower()
        if hint in SUB_DOMAINS:
            return hint

        col_names = [col.name for col in profile.columns]
        col_lowers = {c.lower() for c in col_names} | {_norm_header(c) for c in col_names}
        if (
            any(_BOSCH_STATION_COL_REGEX.match(c) for c in col_names)
            or any(_CMAPSS_SENSOR_COL_REGEX.match(c) for c in col_names)
            or {"unit_number", "time_in_cycles", "rul", "scrap_qty", "good_qty", "oee", "oee_pct", "wafer_id", "reactor_machine_id", "workcenter_machine_id"} & col_lowers
        ):
            if not ({"soh", "safety_stock", "rop", "bom_qty_per"} & col_lowers):
                return "manufacturing_quality_oee_and_predictive_maintenance"

        tokens: set[str] = _tokenize(profile.dataset_name)
        for col in profile.columns:
            tokens |= _tokenize(col.name)
            norm = _norm_header(col.name)
            if norm:
                tokens |= _tokenize(norm)
        for k, v in profile.metadata.items():
            if isinstance(v, str):
                tokens |= _tokenize(f"{k}_{v}")

        scores: dict[str, int] = {sub: 0 for sub in SUB_DOMAINS}
        for sub_key, sub_cfg in SUB_DOMAINS.items():
            keywords: set[str] = sub_cfg["keywords"]
            for t in tokens:
                if t in keywords:
                    scores[sub_key] += 2
                elif any(
                    len(kw) >= 4 and (t.startswith(kw) or t.endswith(kw))
                    for kw in keywords
                ):
                    scores[sub_key] += 1

        if (
            {"po_date", "grn_date"} <= col_lowers
            or {"promised_date", "actual_delivery_date"} <= col_lowers
            or {"shipment_id", "bl_shipment_id", "manifest_id", "carrier_scac", "demurrage_days"} & col_lowers
        ):
            scores["logistics_otif_and_supplier_lead_time"] += 5
        if {"soh", "moq", "rop", "safety_stock", "bom_qty_per", "short_pick_qty"} & col_lowers:
            scores["inventory_optimization_and_replenishment"] += 4

        best_sub = max(scores, key=lambda k: scores[k])
        if scores[best_sub] == 0:
            return "inventory_optimization_and_replenishment"
        return best_sub

    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        """Match dataset columns to critical supply chain guidance and leakage/noise traps.

        NO-FABRICATION INVARIANT (Round 5, P0-2): ``matched_columns`` may ONLY
        ever contain (a) actual column names present in the dataset, and (b)
        columns the pattern (or one of its documented semantic aliases) really
        matched. When nothing matches, the entry keeps ``matched_columns=[]``
        so the base renderer shows the honest '_(pattern match)_' no-column
        form instead of inventing matches.
        """
        what_is_critical: list[FieldGuidance] = []
        what_to_ignore: list[FieldGuidance] = []
        actual_col_names = {c.name for c in profile.columns}
        norm_by_col = {c.name: _norm_header(c.name) for c in profile.columns}

        def _pattern_matched(pattern: re.Pattern) -> list[str]:
            matched: list[str] = []
            for col in profile.columns:
                if pattern.search(col.name) or pattern.search(norm_by_col[col.name]):
                    matched.append(col.name)
            return matched

        for tpl in FIELD_GUIDANCE_TEMPLATES["critical"]:
            pattern = re.compile(tpl["field_pattern"], re.IGNORECASE)
            matched = _pattern_matched(pattern)
            if "unit_id" in tpl["field_pattern"]:
                for col in profile.columns:
                    if (
                        norm_by_col[col.name] in {"unit_number", "wafer_id", "po_number", "manifest_id", "container_id", "wave_id", "bl_shipment_id", "carrier_scac"}
                        or norm_by_col[col.name].endswith(("_sku_id", "_warehouse_id", "_machine_id"))
                    ) and col.name not in matched:
                        matched.append(col.name)
            if "on_hand" in tpl["field_pattern"]:
                for col in profile.columns:
                    if norm_by_col[col.name] in {"soh", "good_qty", "scrap_qty", "demand_qty", "received_qty", "short_pick_qty"} and col.name not in matched:
                        matched.append(col.name)
            if "lead_time" in tpl["field_pattern"]:
                for col in profile.columns:
                    if norm_by_col[col.name] in {"po_date", "grn_date", "actual_delivery_date", "time_in_cycles", "demurrage_days", "downtime_min", "planned_prod_min"} and col.name not in matched:
                        matched.append(col.name)
            if "operating_setting" in tpl["field_pattern"]:
                for col in profile.columns:
                    if (
                        _BOSCH_STATION_COL_REGEX.match(col.name)
                        or _CMAPSS_SENSOR_COL_REGEX.match(col.name)
                        or _CMAPSS_SENSOR_COL_REGEX.match(norm_by_col[col.name])
                        or norm_by_col[col.name] in {"bom_qty_per", "freight_cost_usd", "excursion_temp_c", "chamber_pressure", "metrology_cd_nm", "catalyst_kg", "reaction_temp_c"}
                    ) and col.name not in matched:
                        matched.append(col.name)
            if matched:
                what_is_critical.append(
                    FieldGuidance(
                        field_pattern=tpl["field_pattern"],
                        matched_columns=[c for c in matched if c in actual_col_names],
                        criticality=tpl["criticality"],
                        reason=tpl["reason"],
                        handling_instruction=tpl["handling_instruction"],
                        pitfalls=list(tpl["pitfalls"]),
                    )
                )

        if not what_is_critical and profile.columns:
            # P0-2 fix: the previous fallback listed the first three columns as
            # "Matched" by a pattern that matched NOTHING (the Round-5 real-data
            # fabrication bug on the anonymous C-MAPSS run). Honest form: keep
            # the guidance entry but with NO matched columns so the renderer
            # falls back to '_(pattern match)_'.
            what_is_critical.append(
                FieldGuidance(
                    field_pattern="(sku_id|warehouse_id|on_hand_inventory|lead_time)",
                    matched_columns=[],
                    criticality=CriticalityLevel.MANDATORY,
                    reason=(
                        "No column in this dataset matched the core supply-chain entity-key, "
                        "inventory-quantity, or lead-time patterns (column names appear generic "
                        "or anonymous) - nothing is claimed as matched."
                    ),
                    handling_instruction=(
                        "Inspect primary numerical and temporal columns yourself; if any column "
                        "is in fact an entity key, inventory quantity, or lead time, treat it "
                        "with the UoM/censorship/grouping rules above."
                    ),
                    pitfalls=["Assuming anonymous columns are entity keys or inventory quantities without verification."],
                )
            )

        for tpl in FIELD_GUIDANCE_TEMPLATES["ignore"]:
            pattern = re.compile(tpl["field_pattern"], re.IGNORECASE)
            matched = _pattern_matched(pattern)
            if matched:
                what_to_ignore.append(
                    FieldGuidance(
                        field_pattern=tpl["field_pattern"],
                        matched_columns=matched,
                        criticality=tpl["criticality"],
                        reason=tpl["reason"],
                        handling_instruction=tpl["handling_instruction"],
                        pitfalls=list(tpl["pitfalls"]),
                    )
                )

        on_hand_cols = [c.name for c in profile.columns if _ON_HAND_REGEX.search(c.name) or _ON_HAND_REGEX.search(norm_by_col[c.name])]
        demand_cols = [c.name for c in profile.columns if _DEMAND_OR_SALES_REGEX.search(c.name) or _DEMAND_OR_SALES_REGEX.search(norm_by_col[c.name])]
        if on_hand_cols and demand_cols:
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern="unadjusted_censored_sales_during_stockouts",
                    matched_columns=demand_cols,
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason=(
                        "Raw unadjusted sales/shipment quantities during stockouts (`on_hand_inventory == 0` / `soh == 0`) "
                        "are right-censored by zero stock and severely understate true unconstrained demand."
                    ),
                    handling_instruction=(
                        "Do not use raw stockout-period sales directly as true demand; filter or impute "
                        "uncensored demand whenever `on_hand_inventory == 0`."
                    ),
                    pitfalls=[
                        "Training replenishment models on stockout-capped zeros, causing permanent safety-stock starvation.",
                    ],
                )
            )

        if not what_to_ignore:
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern="(post_inspection_scrap|recall_flag|erp_print_seq|row_id)",
                    matched_columns=[],
                    criticality=CriticalityLevel.IGNORE_OR_DROP,
                    reason=(
                        "Post-inspection scrap disposition tags, warranty/recall flags, and ERP print sequence "
                        "numbers introduce severe target leakage or non-causal noise."
                    ),
                    handling_instruction="Exclude post-event quality codes and surrogate print IDs from feature matrices.",
                    pitfalls=["Using post-failure repair or scrap codes as predictive inputs."],
                )
            )

        # NO-FABRICATION INVARIANT (structural guard): matched_columns must be
        # a subset of the dataset's actual column names. Belt-and-braces even
        # though every list above is built from profile.columns.
        for fg in (*what_is_critical, *what_to_ignore):
            fg.matched_columns = [c for c in fg.matched_columns if c in actual_col_names]

        return what_is_critical, what_to_ignore

    def get_analysis_angles(
        self, profile: DatasetProfile, sub_domain: str
    ) -> list[AnalysisAngle]:
        """Return 6 prioritized supply chain & manufacturing analysis angles."""
        angles = [a.model_copy(deep=True) for a in ANALYSIS_ANGLES_LIBRARY]
        if sub_domain == "logistics_otif_and_supplier_lead_time":
            for a in angles:
                if a.angle_id in ("SC_03_OTIF_AND_SUPPLIER_LEAD_TIME_TAIL_RISK", "SC_04_BULLWHIP_EFFECT_AND_ORDER_AMPLIFICATION"):
                    a.priority = 1
        elif sub_domain == "manufacturing_quality_oee_and_predictive_maintenance":
            for a in angles:
                if a.angle_id in ("SC_05_MANUFACTURING_OEE_AND_STATION_PATH_DEFECTS", "SC_06_PREDICTIVE_MAINTENANCE_RUL_AND_REGIME_DRIFT"):
                    a.priority = 1
        return sorted(angles, key=lambda a: a.priority)

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return the 6 mandatory supply chain & manufacturing quality gates."""
        return [g.model_copy(deep=True) for g in QUALITY_GATES_LIBRARY]

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate all 6 supply chain & manufacturing quality gates."""
        results: list[GateCheckResult] = []
        rows = [r for r in (sample_rows or []) if isinstance(r, dict)]
        norm_by_col = {c.name: _norm_header(c.name) for c in profile.columns}

        def _cols_with(regex: re.Pattern) -> list[str]:
            return [
                c.name
                for c in profile.columns
                if regex.search(c.name) or regex.search(norm_by_col[c.name])
            ]

        # Gate 1: Stockout Demand Censorship Gate
        on_hand_cols = _cols_with(_ON_HAND_REGEX)
        stockout_cols = _cols_with(_STOCKOUT_FLAG_REGEX)
        demand_cols = _cols_with(_DEMAND_OR_SALES_REGEX)

        censored_rows_found = False
        for r in rows:
            for oh_col in on_hand_cols:
                val = _to_float(r.get(oh_col))
                if val is not None and val == 0.0:
                    censored_rows_found = True
                    break
            for so_col in stockout_cols:
                v = r.get(so_col)
                fv = _to_float(v)
                if v in (1, True, "1", "true", "True", "yes", "YES") or (fv is not None and fv > 0):
                    censored_rows_found = True
                    break

        if not censored_rows_found:
            for oh_col in on_hand_cols:
                col_obj = profile.get_column(oh_col)
                if col_obj and any(_to_float(v) == 0.0 for v in col_obj.sample_values):
                    censored_rows_found = True
                    break

        if censored_rows_found:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP",
                    passed=False,
                    severity="warning",
                    details=(
                        "Detected stockout records (`on_hand_inventory == 0` / `soh == 0` or `stockout_flag == 1`). "
                        "Observed sales/shipments during stockouts are right-censored and understate true customer demand! "
                        "Impute unconstrained latent demand before calculating safety stock or reorder points."
                    ),
                    affected_columns=list(dict.fromkeys(on_hand_cols + stockout_cols + demand_cols)),
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_01_STOCKOUT_DEMAND_CENSORSHIP",
                    passed=True,
                    severity="warning",
                    details="No active zero-inventory stockout censorship detected in sample rows.",
                    affected_columns=on_hand_cols,
                )
            )

        # Gate 2: Negative Inventory or Negative Lead-Time Blocker
        non_neg_cols = _cols_with(_ON_HAND_REGEX)
        non_neg_cols += [c for c in _cols_with(_LEAD_TIME_REGEX) if c not in non_neg_cols]
        non_neg_cols += [c for c in _cols_with(_ORDER_QTY_REGEX) if c not in non_neg_cols]
        neg_violating_cols: list[str] = []
        for col_name in non_neg_cols:
            col_obj = profile.get_column(col_name)
            vals = list(col_obj.sample_values) if col_obj else []
            vals.extend(r.get(col_name) for r in rows if col_name in r)
            for v in vals:
                fval = _to_float(v)
                if fval is not None and fval < 0.0:
                    neg_violating_cols.append(col_name)
                    break

        norm_map = _norm_lookup(profile)

        def _first_col(*norm_names: str) -> str | None:
            for n in norm_names:
                if n in norm_map:
                    return norm_map[n]
            return None

        po_col = _first_col("po_date", "order_date", "ship_date", "po_sent_to_vendor_date")
        grn_col = _first_col(
            "grn_date",
            "actual_delivery_date",
            "delivery_date",
            "receipt_date",
            "delivered_to_client_date",
            "delivery_recorded_date",
        )
        if po_col and grn_col:
            for r in rows:
                d_po = _parse_date(r.get(po_col))
                d_grn = _parse_date(r.get(grn_col))
                if d_po and d_grn and (d_grn - d_po).total_seconds() < 0:
                    for c in (po_col, grn_col):
                        if c not in neg_violating_cols:
                            neg_violating_cols.append(c)
                    break

        if neg_violating_cols:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"BLOCKER: Impossible negative physical inventory, quantity, or lead-time values detected in: "
                        f"{', '.join(neg_violating_cols)}. Quarantine phantom inventory and retroactive PO date inversions."
                    ),
                    affected_columns=neg_violating_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_02_NEGATIVE_INVENTORY_OR_LEAD_TIME",
                    passed=True,
                    severity="blocker",
                    details="All physical inventory, order quantity, and lead-time columns are non-negative.",
                    affected_columns=non_neg_cols,
                )
            )

        # Gate 3: Post-Failure / Post-Inspection Scrap Leakage Blocker
        leaked_cols = _cols_with(_LEAKAGE_REGEX)
        if leaked_cols:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"BLOCKER: Post-failure / post-inspection scrap or warranty leakage columns detected: "
                        f"{', '.join(leaked_cols)}. Drop from predictive models for defect detection or RUL."
                    ),
                    affected_columns=leaked_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_03_POST_FAILURE_SCRAP_LEAKAGE",
                    passed=True,
                    severity="blocker",
                    details="No post-inspection scrap disposition or post-failure repair leakage columns detected.",
                    affected_columns=[],
                )
            )

        # Gate 4: Bill-of-Materials / Unit-of-Measure (UoM) Mismatch Warning
        uom_cols = _cols_with(_UOM_REGEX)
        mixed_uom_cols: list[str] = []
        for u_col in uom_cols:
            col_obj = profile.get_column(u_col)
            # Round 5: only non-numeric UoM CODE columns (EA / CASE / KG) can be
            # 'mixed'. A numeric uom-named column ('Unit of Measure (Per Pack)'
            # in USAID SCMS) is a pack size / conversion factor, not a unit code.
            if col_obj is not None and col_obj.dtype == "numeric":
                continue
            distinct_uoms = {
                str(r.get(u_col)).strip().upper()
                for r in rows
                if r.get(u_col) is not None and str(r.get(u_col)).strip()
            }
            if col_obj and col_obj.unique_count > 1:
                mixed_uom_cols.append(u_col)
            elif len(distinct_uoms) > 1:
                mixed_uom_cols.append(u_col)

        if mixed_uom_cols:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_04_BOM_UOM_MISMATCH",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Multiple heterogeneous Units of Measure (UoM) detected in {', '.join(mixed_uom_cols)}. "
                        "Convert all quantities into a single base UoM via BoM conversion factors before aggregating."
                    ),
                    affected_columns=mixed_uom_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_04_BOM_UOM_MISMATCH",
                    passed=True,
                    severity="warning",
                    details="Unit of Measure (UoM) is homogeneous or already normalized.",
                    affected_columns=uom_cols,
                )
            )

        # Gate 5: Bullwhip Order Variance > Demand Variance Audit
        # (mean-normalized BWR = (Var/mean^2)_orders / (Var/mean^2)_demand, per
        # angle SC_04 / Lee et al. 1997; a pure order mean-shift no longer
        # false-positives the way the raw Var(O)/Var(D) ratio did).
        order_cols = _cols_with(_ORDER_QTY_REGEX)
        bullwhip_detected = False
        bullwhip_ratio = 1.0
        raw_bw_ratio = 1.0
        if order_cols and demand_cols and len(rows) >= 2:
            o_vals = [_to_float(r.get(order_cols[0])) for r in rows]
            d_vals = [_to_float(r.get(demand_cols[0])) for r in rows]
            clean_o = [x for x in o_vals if x is not None]
            clean_d = [x for x in d_vals if x is not None]
            if len(clean_o) >= 2 and len(clean_d) >= 2:
                var_o = statistics.pvariance(clean_o)
                var_d = statistics.pvariance(clean_d)
                if var_d > 0:
                    raw_bw_ratio = round(var_o / var_d, 2)
                elif var_o > 0:
                    raw_bw_ratio = 99.0
                bullwhip_ratio = round(_normalized_bwr(clean_o, clean_d), 2)
                if bullwhip_ratio > 1.0:
                    bullwhip_detected = True

        if bullwhip_detected:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Bullwhip distortion detected: mean-normalized order-vs-demand amplification "
                        f"BWR = {bullwhip_ratio}x (raw Var(Order)/Var(Demand) = {raw_bw_ratio}x). "
                        "Audit MOQ batching and forecast updating."
                    ),
                    affected_columns=[order_cols[0], demand_cols[0]],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_05_BULLWHIP_VARIANCE_AMPLIFICATION",
                    passed=True,
                    severity="warning",
                    details="No excessive Bullwhip order variance amplification detected relative to customer demand.",
                    affected_columns=order_cols + demand_cols,
                )
            )

        # Gate 6: Run-to-Failure Unit/Machine GroupKFold Enforcement
        machine_cols = _cols_with(_MACHINE_UNIT_REGEX)
        cv_strategy = str(profile.metadata.get("cv_strategy", profile.metadata.get("validation_strategy", ""))).lower()
        shuffle_flag = bool(profile.metadata.get("shuffle", False))
        bad_split = shuffle_flag or (
            any(k in cv_strategy for k in ("random", "kfold", "stratified"))
            and "group" not in cv_strategy
        )

        if bad_split and machine_cols:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"BLOCKER: Non-grouped split (`cv_strategy='{cv_strategy}', shuffle={shuffle_flag}`) "
                        f"configured on asset/machine dataset with identifiers {', '.join(machine_cols)}. "
                        "Enforce `GroupKFold(groups=unit_id)` to prevent degradation cycle leakage across splits."
                    ),
                    affected_columns=machine_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="SC_GATE_06_UNIT_MACHINE_GROUP_KFOLD",
                    passed=True,
                    severity="blocker",
                    details=(
                        f"Asset/lot GroupKFold isolation verified for identifiers: {', '.join(machine_cols) or 'N/A'}."
                    ),
                    affected_columns=machine_cols,
                )
            )

        return results

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[Any]:
        """Execute quantitative Supply Chain, Logistics & Manufacturing diagnostics on sample_rows."""
        findings: list[Any] = []
        rows = [r for r in (sample_rows or []) if isinstance(r, dict)]

        norm_map = _norm_lookup(profile)
        norm_by_col = {c.name: _norm_header(c.name) for c in profile.columns}

        def _cols_with(regex: re.Pattern) -> list[str]:
            return [
                c.name
                for c in profile.columns
                if regex.search(c.name) or regex.search(norm_by_col[c.name])
            ]

        def _first_col(*norm_names: str) -> str | None:
            for n in norm_names:
                if n in norm_map:
                    return norm_map[n]
            return None

        on_hand_cols = _cols_with(_ON_HAND_REGEX)
        stockout_cols = _cols_with(_STOCKOUT_FLAG_REGEX)
        demand_cols = _cols_with(_DEMAND_OR_SALES_REGEX)
        order_cols = _cols_with(_ORDER_QTY_REGEX)

        demand_vals: list[float] = []
        if demand_cols and rows:
            for r in rows:
                fv = _to_float(r.get(demand_cols[0]))
                if fv is not None:
                    demand_vals.append(fv)

        order_vals: list[float] = []
        if order_cols and rows:
            for r in rows:
                fv = _to_float(r.get(order_cols[0]))
                if fv is not None:
                    order_vals.append(fv)

        # 1. Bullwhip Effect: Mean-Normalized Variance Amplification Ratio
        #    BWR = (Var(O)/mean(O)^2) / (Var(D)/mean(D)^2)  (the CV^2 ratio from
        #    angle SC_04 / Lee et al. 1997), grouped per echelon/SKU, with
        #    order-batching and promotional forward-buying cause hints.
        if len(order_vals) >= 2 and len(demand_vals) >= 2:
            var_order = round(statistics.pvariance(order_vals), 4)
            var_demand = round(statistics.pvariance(demand_vals), 4)
            if var_demand > 1e-9:
                raw_bw_ratio = round(var_order / var_demand, 4)
            else:
                raw_bw_ratio = 99.0 if var_order > 0 else 1.0
            bw_ratio = round(_normalized_bwr(order_vals, demand_vals), 4)

            # Per-echelon/SKU localization of the whip (plus the ABC-XYZ class
            # columns planning extracts ship alongside the echelon keys)
            group_cols = [
                c.name
                for c in profile.columns
                if norm_by_col[c.name]
                in ("echelon", "warehouse_id", "dc_id", "node_id", "facility_id", "sku_id", "sku", "part_sku_id", "component_sku_id", "abc_class", "xyz_class")
            ]
            per_group_bullwhip: dict[str, dict[str, Any]] = {}
            if group_cols:
                series_groups: dict[tuple[str, ...], dict[str, list[float]]] = {}
                for r in rows:
                    o_v = _to_float(r.get(order_cols[0]))
                    d_v = _to_float(r.get(demand_cols[0]))
                    if o_v is None or d_v is None:
                        continue
                    g_key = tuple(str(r.get(gc)) for gc in group_cols)
                    g = series_groups.setdefault(g_key, {"o": [], "d": []})
                    g["o"].append(o_v)
                    g["d"].append(d_v)
                for g_key, g in series_groups.items():
                    if len(g["o"]) >= 2 and len(g["d"]) >= 2:
                        per_group_bullwhip[" | ".join(g_key)] = {
                            "bullwhip_ratio": round(_normalized_bwr(g["o"], g["d"]), 4),
                            "order_mean": round(statistics.mean(g["o"]), 2),
                            "demand_mean": round(statistics.mean(g["d"]), 2),
                            "rows": len(g["o"]),
                        }

            # Cause hints: MOQ/batch ordering (zero-order share) and promo lift
            zero_order_share = round(
                sum(1 for v in order_vals if abs(v) < 1e-9) / len(order_vals), 4
            )
            batching_hint = zero_order_share >= 0.2 and len(order_vals) >= 4
            promo_col = next(
                (
                    c.name
                    for c in profile.columns
                    if norm_by_col[c.name] in {"promo_flag", "promotion_flag", "promo", "on_promotion", "promotional_flag"}
                ),
                None,
            )
            promo_order_lift: float | None = None
            if promo_col:
                promo_o: list[float] = []
                nonpromo_o: list[float] = []
                for r in rows:
                    o_v = _to_float(r.get(order_cols[0]))
                    if o_v is None:
                        continue
                    if _is_truthy_flag(r.get(promo_col)):
                        promo_o.append(o_v)
                    else:
                        nonpromo_o.append(o_v)
                if promo_o and nonpromo_o:
                    nonpromo_mean = statistics.mean(nonpromo_o)
                    if abs(nonpromo_mean) > 1e-9:
                        promo_order_lift = round(statistics.mean(promo_o) / nonpromo_mean, 2)

            worst_group: str | None = None
            worst_group_ratio: float | None = None
            if per_group_bullwhip:
                worst_group = max(
                    per_group_bullwhip, key=lambda k: per_group_bullwhip[k]["bullwhip_ratio"]
                )
                worst_group_ratio = per_group_bullwhip[worst_group]["bullwhip_ratio"]

            is_amplified = bw_ratio > 1.0 or any(
                g["bullwhip_ratio"] > 1.0 for g in per_group_bullwhip.values()
            )
            bw_affected = [order_cols[0], demand_cols[0]]
            if promo_col and promo_col not in bw_affected:
                bw_affected.append(promo_col)
            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_01_BULLWHIP_AMPLIFICATION",
                    title=f"Bullwhip Effect: Normalized Variance Amplification (BWR = {bw_ratio:.2f}x)",
                    severity="warning" if is_amplified else "insight",
                    metric_name="bullwhip_variance_ratio",
                    metric_value={
                        "bullwhip_ratio": bw_ratio,
                        "normalized_bullwhip_ratio": bw_ratio,
                        "raw_variance_ratio": raw_bw_ratio,
                        "order_variance": var_order,
                        "demand_variance": var_demand,
                        "order_mean": round(statistics.mean(order_vals), 2),
                        "demand_mean": round(statistics.mean(demand_vals), 2),
                        "order_cv2": round(_cv_squared(order_vals), 4),
                        "demand_cv2": round(_cv_squared(demand_vals), 4),
                        "zero_order_share": zero_order_share,
                        "batching_hint_detected": batching_hint,
                        "promo_order_lift": promo_order_lift,
                        "per_group_bullwhip": per_group_bullwhip,
                        "worst_group": worst_group,
                        "worst_group_bullwhip_ratio": worst_group_ratio,
                        "amplification_detected": is_amplified,
                    },
                    interpretation=(
                        f"Mean-normalized Bullwhip Ratio is {bw_ratio:.2f}x "
                        f"(order CV^2 { _cv_squared(order_vals):.4f} vs demand CV^2 {_cv_squared(demand_vals):.4f}; "
                        f"raw variance ratio {raw_bw_ratio:.2f}x). "
                        + (
                            f"Amplification localizes to group '{worst_group}' "
                            f"(BWR {worst_group_ratio:.2f}x). "
                            if worst_group and worst_group_ratio and worst_group_ratio > 1.0
                            else ""
                        )
                        + (
                            f"{zero_order_share * 100:.0f}% of periods place zero orders (MOQ/batch ordering pattern). "
                            if batching_hint
                            else ""
                        )
                        + (
                            f"Mean order size in promotional periods is {promo_order_lift:.2f}x the non-promo mean "
                            "(promotional forward-buying signal)."
                            if promo_order_lift is not None and promo_order_lift > 1.5
                            else ""
                        )
                        + (
                            " Compute the bullwhip ratio on deseasonalised data at SKU/location level - "
                            "aggregation and seasonality mask bullwhip (Cachon et al.): an aggregate-level "
                            "BWR reading 'no bullwhip' is uninformative."
                            if not per_group_bullwhip
                            else (
                                " Groups above are the SKU/location-level view; still compute on "
                                "deseasonalised data at SKU/location level before trusting any BWR - "
                                "seasonality masks amplification."
                            )
                        )
                    ).strip(),
                    recommended_action=(
                        "Disaggregate MOQ batching into smaller and more frequent order cycles, share POS "
                        "sell-through telemetry upstream, and apply exponentially smoothed order-up-to policies "
                        "to dampen order variance amplification (Lee et al. 1997 four causes: forecast updating, "
                        "order batching, price fluctuations, shortage gaming). Compute BWR on deseasonalised "
                        "data at SKU/location level - never on aggregated or seasonal series."
                    ),
                    affected_columns=bw_affected,
                )
            )

        # 2. Stockout Demand Censorship & Unconstrained Demand Bias Estimation
        if (on_hand_cols or stockout_cols) and rows:
            total_rows = len(rows)
            stockout_count = 0
            instock_demands: list[float] = []
            stockout_demands: list[float] = []

            for r in rows:
                is_so = False
                for oh_c in on_hand_cols:
                    v = _to_float(r.get(oh_c))
                    if v is not None and v <= 0.0:
                        is_so = True
                        break
                for so_c in stockout_cols:
                    sv = r.get(so_c)
                    sfv = _to_float(sv)
                    if sv in (1, True, "1", "true", "True", "yes", "YES") or (sfv is not None and sfv > 0):
                        is_so = True
                        break

                d_val = _to_float(r.get(demand_cols[0])) if demand_cols else None
                if is_so:
                    stockout_count += 1
                    if d_val is not None:
                        stockout_demands.append(d_val)
                else:
                    if d_val is not None:
                        instock_demands.append(d_val)

            stockout_pct = round((stockout_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
            all_d = instock_demands + stockout_demands
            observed_mean_d = round(statistics.mean(all_d), 4) if all_d else 0.0
            uncensored_mean_d = (
                round(statistics.mean(instock_demands), 4)
                if instock_demands
                else observed_mean_d
            )
            lost_sales_est = round(
                sum(max(0.0, uncensored_mean_d - sd) for sd in stockout_demands),
                4,
            )
            bias_pct = (
                round(((uncensored_mean_d - observed_mean_d) / max(uncensored_mean_d, 1e-6)) * 100.0, 2)
                if uncensored_mean_d > 0
                else 0.0
            )

            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_02_STOCKOUT_CENSORSHIP_BIAS",
                    title=f"Stockout Demand Censorship Audit ({stockout_pct:.1f}% Stockout Rate)",
                    severity="warning" if stockout_count > 0 else "insight",
                    metric_name="stockout_demand_censorship",
                    metric_value={
                        "stockout_row_count": stockout_count,
                        "stockout_rate_pct": stockout_pct,
                        "observed_mean_demand": observed_mean_d,
                        "uncensored_in_stock_mean_demand": uncensored_mean_d,
                        "demand_understatement_bias_pct": bias_pct,
                        "estimated_lost_sales_units": lost_sales_est,
                    },
                    interpretation=(
                        f"{stockout_count}/{total_rows} rows ({stockout_pct:.1f}%) have zero on-hand stock (`soh == 0`). "
                        f"Observed mean demand ({observed_mean_d:.2f}) understates uncensored in-stock demand "
                        f"({uncensored_mean_d:.2f}) by {bias_pct:.1f}% (~{lost_sales_est:.2f} lost units)."
                    ),
                    recommended_action=(
                        "Replace stockout-censored demand values with Tobit / censored Poisson imputed demand "
                        "before computing Reorder Points (ROP) and Safety Stock."
                    ),
                    affected_columns=list(dict.fromkeys(on_hand_cols + stockout_cols + demand_cols)),
                )
            )

        # 3. OTIF Rate, Supplier Lead-Time (mu_LT, sigma_LT) & Dynamic Stochastic Safety Stock Calculation
        lt_cols = [
            c.name
            for c in profile.columns
            if norm_by_col[c.name] in {"lead_time", "lead_time_days", "transit_time", "transit_days"}
        ]
        po_col = _first_col("po_date", "order_date", "ship_date", "po_sent_to_vendor_date")
        grn_col = _first_col(
            "grn_date",
            "actual_delivery_date",
            "delivery_date",
            "receipt_date",
            "delivered_to_client_date",
            "delivery_recorded_date",
        )
        promised_col = _first_col(
            "promised_date",
            "estimated_delivery_date",
            "scheduled_delivery_date",
        )
        otif_col = _first_col("otif", "otif_flag", "is_otif")
        # In-Full must be measured against DELIVERED/RECEIVED quantity vs ordered
        # quantity. Never use shipped_qty (what left the dock) as the In-Full
        # denominator - prefer delivered > received > good > shipped.
        _col_lower_map = {c.name.lower(): c.name for c in profile.columns}
        deliv_qty_col = next(
            (
                _col_lower_map[_pref]
                if _pref in _col_lower_map
                else norm_map.get(_pref)
                for _pref in ("delivered_qty", "received_qty", "good_qty", "shipped_qty")
                if _pref in _col_lower_map or _pref in norm_map
            ),
            None,
        )
        ord_qty_col = order_cols[0] if order_cols else None

        lead_times: list[float] = []
        for r in rows:
            if lt_cols:
                lt_v = _to_float(r.get(lt_cols[0]))
                if lt_v is not None and lt_v >= 0:
                    lead_times.append(lt_v)
                    continue
            if po_col and grn_col:
                d_po = _parse_date(r.get(po_col))
                d_grn = _parse_date(r.get(grn_col))
                if d_po and d_grn:
                    days = (d_grn - d_po).total_seconds() / 86400.0
                    if days >= 0:
                        lead_times.append(days)

        # --- On-time MABD window (S2): early deliveries outside the allowed
        # pre-window count as On-Time MISSES (Walmart standard). The window
        # width is parameterizable via the `earliest_allowed_date` column or
        # `otif_early_window_days` metadata; default allows at most 1 day early.
        early_window_days = _to_float(
            profile.metadata.get("otif_early_window_days", _DEFAULT_OTIF_EARLY_WINDOW_DAYS)
        )
        if early_window_days is None or early_window_days < 0:
            early_window_days = _DEFAULT_OTIF_EARLY_WINDOW_DAYS
        earliest_allowed_col = _first_col(*_EARLIEST_ALLOWED_COL_NAMES)

        otif_flags: list[int] = []
        on_time_flags: list[int] = []
        in_full_flags: list[int] = []
        recomputed_otif_flags: list[int] = []
        recomputed_missed_row_idx: list[int] = []
        early_miss_count = 0
        late_miss_count = 0
        for row_idx, r in enumerate(rows):
            on_time_ok: bool | None = None
            in_full_ok: bool | None = None
            if promised_col and grn_col:
                d_prom = _parse_date(r.get(promised_col))
                d_act = _parse_date(r.get(grn_col))
                if d_prom and d_act:
                    earliest_allowed = (
                        _parse_date(r.get(earliest_allowed_col))
                        if earliest_allowed_col
                        else None
                    )
                    if earliest_allowed is None:
                        earliest_allowed = d_prom - timedelta(days=early_window_days)
                    on_time_ok = earliest_allowed <= d_act <= d_prom
                    if not on_time_ok:
                        if d_act < earliest_allowed:
                            early_miss_count += 1
                        else:
                            late_miss_count += 1
                    on_time_flags.append(1 if on_time_ok else 0)
            if deliv_qty_col and ord_qty_col:
                dq = _to_float(r.get(deliv_qty_col))
                oq = _to_float(r.get(ord_qty_col))
                if dq is not None and oq is not None and oq > 0:
                    in_full_ok = dq >= oq
                    in_full_flags.append(1 if in_full_ok else 0)
            row_checks = [c for c in (on_time_ok, in_full_ok) if c is not None]
            if row_checks:
                recomputed_pass = 1 if all(row_checks) else 0
                recomputed_otif_flags.append(recomputed_pass)
                if recomputed_pass == 0:
                    recomputed_missed_row_idx.append(row_idx)
            if otif_col and r.get(otif_col) is not None:
                fv = _to_float(r.get(otif_col))
                if fv is not None:
                    otif_flags.append(1 if fv >= 1.0 else 0)
                    continue
            if row_checks:
                otif_flags.append(1 if all(row_checks) else 0)

        if lead_times or otif_flags:
            mu_lt = round(statistics.mean(lead_times), 4) if lead_times else 1.0
            sigma_lt = round(statistics.pstdev(lead_times), 4) if len(lead_times) >= 2 else 0.0
            d_series = demand_vals if demand_vals else (order_vals if order_vals else [10.0])
            mu_d = round(statistics.mean(d_series), 4) if d_series else 0.0
            sigma_d = round(statistics.pstdev(d_series), 4) if len(d_series) >= 2 else 0.0

            z_95 = 1.65
            safety_stock_95 = round(
                z_95 * math.sqrt(max(0.0, mu_lt) * (sigma_d ** 2) + (mu_d ** 2) * (sigma_lt ** 2)),
                4,
            )
            rop_95 = round(mu_d * mu_lt + safety_stock_95, 4)
            otif_rate_pct = round((sum(otif_flags) / len(otif_flags)) * 100.0, 2) if otif_flags else 100.0
            on_time_rate_pct = (
                round((sum(on_time_flags) / len(on_time_flags)) * 100.0, 2) if on_time_flags else None
            )
            in_full_rate_pct = (
                round((sum(in_full_flags) / len(in_full_flags)) * 100.0, 2) if in_full_flags else None
            )
            recomputed_otif_rate_pct = (
                round((sum(recomputed_otif_flags) / len(recomputed_otif_flags)) * 100.0, 2)
                if recomputed_otif_flags
                else None
            )
            otif_missed_orders = (
                len(recomputed_otif_flags) - sum(recomputed_otif_flags) if recomputed_otif_flags else 0
            )

            # Round 7 (P1.10 / L11 F1-F3): per-retailer OTIF profiles. The
            # Walmart Collect-Ready mandate (98% on-time / 95% in-full,
            # 3%-of-COGS chargeback) is a NAMED profile selectable via
            # `otif_retailer_profile` metadata - not a universal benchmark.
            # Without a declared profile the target is 95% PROVISIONAL and the
            # finding says so.
            retailer_profile_name = str(
                profile.metadata.get("otif_retailer_profile", "") or ""
            ).strip().lower()
            walmart_profile_declared = retailer_profile_name in _WALMART_PROFILE_ALIASES
            if walmart_profile_declared:
                on_time_target_pct = 98.0
                in_full_target_pct = 95.0
                otif_profile_label = "Walmart Collect-Ready (named retailer profile)"
                otif_profile_source = (
                    "Walmart Collect-Ready OTIF mandate (98% on-time / 95% in-full, "
                    "3%-of-COGS chargeback) - retailer-specific NAMED profile, not a "
                    "universal benchmark"
                )
            else:
                explicit_on_time = _to_float(profile.metadata.get("otif_on_time_target_pct"))
                explicit_in_full = _to_float(profile.metadata.get("otif_in_full_target_pct"))
                on_time_target_pct = (
                    explicit_on_time if explicit_on_time is not None else _DEFAULT_OTIF_ON_TIME_TARGET_PCT
                )
                in_full_target_pct = (
                    explicit_in_full if explicit_in_full is not None else _DEFAULT_OTIF_IN_FULL_TARGET_PCT
                )
                if explicit_on_time is not None or explicit_in_full is not None:
                    otif_profile_label = "user-declared OTIF targets - confirm retailer profile"
                    otif_profile_source = (
                        "user-declared OTIF targets via `otif_on_time_target_pct`/`otif_in_full_target_pct` "
                        "metadata; confirm the retailer profile - 98%/95% is the Walmart Collect-Ready "
                        "named profile only, not a universal benchmark"
                    )
                else:
                    otif_profile_label = "target 95% provisional - confirm retailer profile"
                    otif_profile_source = (
                        "target 95% provisional, confirm retailer profile; the 98%/95% figures "
                        "are the Walmart Collect-Ready named profile only (Walmart prepaid is "
                        "reported ~90% on-time; Target/Amazon windows, thresholds and penalty "
                        "shapes differ and are not encoded as facts)"
                    )
            benchmark_targets = {
                "profile": (
                    _OTIF_PROFILE_WALMART_COLLECT_READY
                    if walmart_profile_declared
                    else "provisional_default"
                ),
                "on_time_pct": on_time_target_pct,
                "in_full_pct": in_full_target_pct,
                "fine_pct_of_cogs": _OTIF_FINE_PCT_OF_COGS,
                "source": otif_profile_source,
            }

            # 3%-of-COGS fine exposure on recomputed misses (Walmart charges 3%
            # of the cost of goods for every missed order/case).
            unit_cost_col = _first_col(*sorted(_PER_UNIT_COST_COL_NAMES))
            fine_exposure_usd: float | None = None
            if unit_cost_col and recomputed_missed_row_idx:
                missed_cogs = 0.0
                for idx in recomputed_missed_row_idx:
                    oq = _to_float(rows[idx].get(ord_qty_col)) if ord_qty_col else None
                    uc = _to_float(rows[idx].get(unit_cost_col))
                    if oq is not None and uc is not None:
                        missed_cogs += oq * uc
                fine_exposure_usd = round(missed_cogs * (_OTIF_FINE_PCT_OF_COGS / 100.0), 2)

            aff_cols = [c for c in [*lt_cols, po_col, grn_col, promised_col, otif_col] if c is not None]
            if unit_cost_col and unit_cost_col not in aff_cols:
                aff_cols.append(unit_cost_col)
            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_03_OTIF_LEAD_TIME_AND_SAFETY_STOCK",
                    title=(
                        f"OTIF ({otif_rate_pct:.1f}%), On-Time ({on_time_rate_pct if on_time_rate_pct is not None else 'n/a'}%), "
                        f"In-Full ({in_full_rate_pct if in_full_rate_pct is not None else 'n/a'}%) "
                        f"& Lead-Time (μ={mu_lt:.1f}d, σ={sigma_lt:.2f}d) Stochastic Safety Stock"
                    ),
                    severity=(
                        "warning"
                        if (
                            otif_rate_pct < 95.0
                            or (recomputed_otif_rate_pct is not None and recomputed_otif_rate_pct < 95.0)
                            or sigma_lt > 0.25 * max(mu_lt, 1.0)
                        )
                        else "insight"
                    ),
                    metric_name="otif_and_stochastic_safety_stock",
                    metric_value={
                        "otif_rate_pct": otif_rate_pct,
                        "on_time_rate_pct": on_time_rate_pct,
                        "in_full_rate_pct": in_full_rate_pct,
                        "recomputed_otif_rate_pct": recomputed_otif_rate_pct,
                        "on_time_early_window_days": early_window_days,
                        "early_miss_count": early_miss_count,
                        "late_miss_count": late_miss_count,
                        "otif_missed_orders": otif_missed_orders,
                        "benchmark_targets": benchmark_targets,
                        "estimated_fine_exposure_usd": fine_exposure_usd,
                        "mean_lead_time_days": mu_lt,
                        "std_lead_time_days": sigma_lt,
                        "mean_demand": mu_d,
                        "std_demand": sigma_d,
                        "safety_stock_95pct_csl": safety_stock_95,
                        "reorder_point_rop_95pct": rop_95,
                    },
                    interpretation=(
                        f"OTIF is {otif_rate_pct:.1f}%"
                        + (
                            f" with recomputed On-Time {on_time_rate_pct:.1f}% (MABD window: on-time is "
                            f"[promised - {early_window_days:g}d, promised]; {early_miss_count} early and "
                            f"{late_miss_count} late misses) and In-Full {in_full_rate_pct:.1f}%"
                            if on_time_rate_pct is not None and in_full_rate_pct is not None
                            else ""
                        )
                        + (
                            f", yielding a recomputed composite OTIF of {recomputed_otif_rate_pct:.1f}% vs the "
                            f"{benchmark_targets['on_time_pct']:.0f}% on-time / {benchmark_targets['in_full_pct']:.0f}% "
                            f"in-full target ({otif_profile_label})"
                            if recomputed_otif_rate_pct is not None
                            else ""
                        )
                        + (
                            f"; {otif_missed_orders} missed order(s) expose an estimated "
                            f"{_OTIF_FINE_PCT_OF_COGS:.0f}%-of-COGS fine of ${fine_exposure_usd:,.2f}"
                            if fine_exposure_usd is not None
                            else (
                                f"; {otif_missed_orders} missed order(s) are chargeable at the "
                                f"{_OTIF_FINE_PCT_OF_COGS:.0f}%-of-COGS Walmart-profile rate (confirm the "
                                "retailer's penalty shape before booking exposure)"
                                if otif_missed_orders
                                else ""
                            )
                        )
                        + (
                            f". Supplier lead time is μ_LT={mu_lt:.2f}d (σ_LT={sigma_lt:.2f}d), demand is "
                            f"μ_D={mu_d:.2f} (σ_D={sigma_d:.2f}), requiring Stochastic Safety Stock "
                            f"SS={safety_stock_95:.2f} and Reorder Point ROP={rop_95:.2f} at 95% CSL (Z=1.65). "
                            "OTIF targets are per-retailer: declare `otif_retailer_profile` metadata - "
                            "98%/95% is the Walmart Collect-Ready named profile, not a universal benchmark."
                        )
                    ),
                    recommended_action=(
                        "Enforce the MABD delivery window (early arrivals beyond the allowed pre-window count as "
                        "On-Time misses, not passes), keep the In-Full denominator on ordered quantity, and configure "
                        "ERP Safety Stock using joint demand + lead-time convolution "
                        "`SS = 1.65 * sqrt(mu_LT * sigma_D^2 + mu_D^2 * sigma_LT^2)` rather than deterministic "
                        "average lead time."
                    ),
                    affected_columns=aff_cols,
                )
            )

        # 4. Manufacturing Yield/Scrap & NASA C-MAPSS Piecewise-Linear RUL (>125 Cycles) Scan
        rul_col = _first_col("rul", "remaining_useful_life")
        cycle_col = _first_col("time_in_cycles", "cycle", "cycles")
        good_col = _first_col("good_qty")
        scrap_col = _first_col("scrap_qty", "scrap", "defect_count")
        resp_col = _first_col("response", "failure", "is_failure", "defect_flag")

        rul_vals: list[float] = []
        if rul_col and rows:
            for r in rows:
                fv = _to_float(r.get(rul_col))
                if fv is not None:
                    rul_vals.append(fv)
        elif cycle_col and rows and not rul_col:
            for r in rows:
                fv = _to_float(r.get(cycle_col))
                if fv is not None:
                    rul_vals.append(fv)

        uncapped_rul_count = sum(1 for v in rul_vals if v > 125.0)
        max_rul_val = max(rul_vals) if rul_vals else 0.0

        scrap_rate_pct = 0.0
        has_scrap_metric = False
        if good_col and scrap_col and rows:
            total_good = sum(_to_float(r.get(good_col)) or 0.0 for r in rows)
            total_scrap = sum(_to_float(r.get(scrap_col)) or 0.0 for r in rows)
            if (total_good + total_scrap) > 0:
                has_scrap_metric = True
                scrap_rate_pct = round((total_scrap / (total_good + total_scrap)) * 100.0, 3)
        elif resp_col and rows:
            resp_vals = [_to_float(r.get(resp_col)) for r in rows]
            clean_resp = [v for v in resp_vals if v is not None]
            if clean_resp:
                has_scrap_metric = True
                scrap_rate_pct = round((sum(1 for v in clean_resp if v > 0) / len(clean_resp)) * 100.0, 3)

        if rul_vals or has_scrap_metric:
            mfg_sev = "warning" if (uncapped_rul_count > 0 or scrap_rate_pct > 2.0) else "insight"
            mfg_cols = [c for c in [rul_col, cycle_col, good_col, scrap_col, resp_col] if c is not None]
            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_04_MANUFACTURING_YIELD_AND_RUL_CAP",
                    title="Manufacturing Scrap/Defect Rate & NASA C-MAPSS Piecewise-Linear RUL (>125) Audit",
                    severity=mfg_sev,
                    metric_name="manufacturing_yield_and_rul_cap",
                    metric_value={
                        "scrap_or_defect_rate_pct": scrap_rate_pct,
                        "first_pass_yield_pct": round(100.0 - scrap_rate_pct, 3),
                        "uncapped_rul_over_125_count": uncapped_rul_count,
                        "max_observed_rul_or_cycle": max_rul_val,
                        "recommended_rul_cap": 125,
                    },
                    interpretation=(
                        f"Manufacturing scrap/defect rate is {scrap_rate_pct:.2f}% (FPY={100.0 - scrap_rate_pct:.2f}%), "
                        f"and {uncapped_rul_count} record(s) have RUL/cycle > 125 (max={max_rul_val:.1f}). "
                        "RUL labels are a modelling choice, not a measurement: the NASA C-MAPSS TRAIN set carries "
                        "ALL units to failure, but real maintenance extracts usually contain only failed/serviced "
                        "units - if only failed/serviced units are in the extract, survivorship bias makes "
                        "fleet-level RUL/degradation estimates unrepresentative, and fleet-level RUL needs the "
                        "censored (still-operating) fleet too."
                    ),
                    recommended_action=(
                        "Cap Remaining Useful Life labels at `min(RUL, 125)` (NASA C-MAPSS piecewise-linear "
                        "convention), normalize sensors per operating regime, and optimize Bosch station-path "
                        "classifiers with MCC. Declare the RUL label definition (capped vs uncapped test truth) "
                        "and split by unit, not by row; before generalizing fleet-level RUL, add the censored "
                        "still-operating fleet - failed-units-only extracts overstate failure rates."
                    ),
                    affected_columns=mfg_cols,
                )
            )

        # 5. OEE / Station-Sensor Telemetry Capability & Logistics Cost-to-Serve Execution Audit
        oee_col = _first_col("oee", "oee_pct")
        downtime_col = _first_col("downtime_min", "downtime")
        planned_col = _first_col("planned_prod_min")
        freight_col = _first_col("freight_cost_usd", "freight_cost", "freight")
        demurrage_col = _first_col("demurrage_days")
        telemetry_cols = [
            c.name
            for c in profile.columns
            if _BOSCH_STATION_COL_REGEX.match(c.name)
            or _CMAPSS_SENSOR_COL_REGEX.match(c.name)
            or c.name.lower() in {"chamber_pressure", "metrology_cd_nm", "reaction_temp_c", "catalyst_kg", "excursion_temp_c", "tool_wear", "torque"}
            or "vibration" in c.name.lower()
            or c.name.lower().endswith("_rpm")
            or (c.name.lower().endswith("_temp_c") and c.name.lower() not in {"excursion_temp_c", "reaction_temp_c"})
        ]

        if rows and (oee_col or downtime_col or freight_col or demurrage_col or telemetry_cols):
            oee_vals = [_to_float(r.get(oee_col)) for r in rows if oee_col]
            clean_oee = [v for v in oee_vals if v is not None]
            mean_oee = round(statistics.mean(clean_oee), 3) if clean_oee else None

            availability_pct = None
            if downtime_col and planned_col:
                tot_down = sum(_to_float(r.get(downtime_col)) or 0.0 for r in rows)
                tot_plan = sum(_to_float(r.get(planned_col)) or 0.0 for r in rows)
                if tot_plan > 0:
                    availability_pct = round(((tot_plan - tot_down) / tot_plan) * 100.0, 2)

            mean_freight = None
            if freight_col:
                f_vals = [_to_float(r.get(freight_col)) for r in rows]
                clean_f = [v for v in f_vals if v is not None]
                if clean_f:
                    mean_freight = round(statistics.mean(clean_f), 2)

            total_demurrage = 0.0
            if demurrage_col:
                total_demurrage = round(sum(_to_float(r.get(demurrage_col)) or 0.0 for r in rows), 2)

            sensor_drift_max_cv = 0.0
            for tc in telemetry_cols[:5]:
                t_vals = [_to_float(r.get(tc)) for r in rows]
                clean_t = [v for v in t_vals if v is not None]
                if len(clean_t) >= 2:
                    m_t = abs(statistics.mean(clean_t))
                    s_t = statistics.pstdev(clean_t)
                    cv_t = round(s_t / max(m_t, 1e-6), 4)
                    if cv_t > sensor_drift_max_cv:
                        sensor_drift_max_cv = cv_t

            exec_cols = [c for c in [oee_col, downtime_col, planned_col, freight_col, demurrage_col, *telemetry_cols[:3]] if c is not None]
            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_05_OEE_TELEMETRY_AND_LOGISTICS_EXECUTION",
                    title="OEE Availability, Process Telemetry Dispersion & Logistics Execution Audit",
                    severity="warning" if (total_demurrage > 0 or (mean_oee is not None and mean_oee < 0.80)) else "insight",
                    metric_name="oee_telemetry_and_logistics_kpi",
                    metric_value={
                        "mean_oee": mean_oee,
                        "line_availability_pct": availability_pct,
                        "max_telemetry_channel_cv": sensor_drift_max_cv,
                        "mean_freight_cost": mean_freight,
                        "total_demurrage_days": total_demurrage,
                        "monitored_telemetry_channels": len(telemetry_cols),
                    },
                    interpretation=(
                        f"Evaluated {len(exec_cols)} operational/telemetry channels: mean OEE={mean_oee}, "
                        f"availability={availability_pct}%, max telemetry CV={sensor_drift_max_cv:.3f}, "
                        f"mean freight cost={mean_freight}, total demurrage days={total_demurrage}. "
                        "OEE = Availability x Performance x Quality; the 85% 'world-class' figure is a "
                        "convention (Nakajima's TPM target), not a NIST/universal benchmark - world-class "
                        "varies 80-90% by industry, and planned-downtime treatment differs (reclassifying "
                        "planned stops inflates OEE)."
                    ),
                    recommended_action=(
                        "Isolate Six-Big-Losses OEE bottlenecks (state the planned-downtime definition used), "
                        "normalize multi-regime process telemetry via operating-setting clusters, and eliminate "
                        "detention/demurrage tail delays. Compare OEE against the industry-appropriate "
                        "convention band (world-class varies 80-90% by industry), never a universal 85%."
                    ),
                    affected_columns=exec_cols,
                )
            )

        # 6. Physically Impossible Sensor / Duration Value Audit
        #    (negative RPM or RMS vibration, negative demurrage/dwell durations, temperatures
        #     beyond physical bounds such as below absolute zero)
        rpm_like_cols = [c.name for c in profile.columns if c.name.lower().endswith("_rpm") or c.name.lower() == "rpm"]
        vibration_like_cols = [c.name for c in profile.columns if "vibration" in c.name.lower()]
        temp_c_like_cols = [
            c.name
            for c in profile.columns
            if c.name.lower().endswith("_temp_c") or c.name.lower() in {"temp_c", "temperature_c"}
        ]
        duration_nonneg_cols = [
            c.name
            for c in profile.columns
            if c.name.lower() in {"demurrage_days", "detention_days", "dwell_days", "excursion_minutes", "downtime_min", "planned_prod_min"}
        ]

        def _scan_negative(col_name: str) -> dict[str, Any] | None:
            worst_val: float | None = None
            hit_count = 0
            for r in rows:
                fv = _to_float(r.get(col_name))
                if fv is not None and fv < 0.0:
                    hit_count += 1
                    if worst_val is None or fv < worst_val:
                        worst_val = fv
            return {"column": col_name, "violating_rows": hit_count, "worst_value": worst_val} if hit_count else None

        def _scan_temperature(col_name: str) -> dict[str, Any] | None:
            worst_val: float | None = None
            hit_count = 0
            for r in rows:
                fv = _to_float(r.get(col_name))
                if fv is not None and (fv < -273.15 or fv > 2000.0):
                    hit_count += 1
                    if worst_val is None or abs(fv) > abs(worst_val):
                        worst_val = fv
            return {"column": col_name, "violating_rows": hit_count, "worst_value": worst_val} if hit_count else None

        impossible_hits: list[dict[str, Any]] = []
        for _col in [*rpm_like_cols, *vibration_like_cols, *duration_nonneg_cols]:
            _hit = _scan_negative(_col)
            if _hit:
                impossible_hits.append(_hit)
        for _col in temp_c_like_cols:
            _hit = _scan_temperature(_col)
            if _hit:
                impossible_hits.append(_hit)

        if impossible_hits:
            impossible_cols = [h["column"] for h in impossible_hits]
            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_06_PHYSICAL_IMPOSSIBLE_VALUES",
                    title="Physically Impossible Sensor / Duration Values Audit",
                    severity="warning",
                    metric_name="impossible_sensor_values",
                    metric_value={
                        "violating_columns": impossible_cols,
                        "violation_detail": {h["column"]: h for h in impossible_hits},
                        "total_violating_rows": sum(h["violating_rows"] for h in impossible_hits),
                        "physical_bounds_applied": {"rpm": ">= 0", "vibration_rms": ">= 0", "duration_days_or_min": ">= 0", "temperature_c": "[-273.15, 2000]"},
                    },
                    interpretation=(
                        f"Impossible physical values detected in {', '.join(impossible_cols)}: negative RPM/vibration/duration "
                        f"readings or temperatures outside physical bounds (below absolute zero or above the 2000C sensor ceiling)."
                    ),
                    recommended_action=(
                        "Quarantine the offending sensor rows (PLC glitch, sign inversion, or reversed credit postings), re-derive "
                        "durations from event timestamps, and enforce hard physical-bound validation before telemetry ingestion."
                    ),
                    affected_columns=impossible_cols,
                )
            )

        # 7. Self-Reported OTIF Denominator Audit (reported OTIF vs recomputed On-Time-In-Full)
        if otif_col and deliv_qty_col and ord_qty_col and rows:
            audited_rows = 0
            reported_compliant_rows = 0
            in_full_masked = 0
            on_time_masked = 0
            early_masked = 0
            masked_distinct_rows = 0
            for r in rows:
                rep = _to_float(r.get(otif_col))
                if rep is None:
                    continue
                audited_rows += 1
                if rep >= 1.0:
                    reported_compliant_rows += 1
                    row_violated = False
                    dq = _to_float(r.get(deliv_qty_col))
                    oq = _to_float(r.get(ord_qty_col))
                    if dq is not None and oq is not None and dq < oq:
                        in_full_masked += 1
                        row_violated = True
                    if promised_col and grn_col:
                        d_prom = _parse_date(r.get(promised_col))
                        d_act = _parse_date(r.get(grn_col))
                        if d_prom and d_act:
                            earliest_allowed = (
                                _parse_date(r.get(earliest_allowed_col))
                                if earliest_allowed_col
                                else None
                            )
                            if earliest_allowed is None:
                                earliest_allowed = d_prom - timedelta(days=early_window_days)
                            if d_act < earliest_allowed:
                                # Early arrival outside the MABD window is an
                                # on-time MISS masked by the self-reported flag.
                                early_masked += 1
                                row_violated = True
                            elif d_act > d_prom:
                                on_time_masked += 1
                                row_violated = True
                    if row_violated:
                        masked_distinct_rows += 1
            if audited_rows and masked_distinct_rows > 0:
                otif_affected = [otif_col, deliv_qty_col, ord_qty_col]
                if promised_col and promised_col not in otif_affected:
                    otif_affected.append(promised_col)
                if grn_col and grn_col not in otif_affected:
                    otif_affected.append(grn_col)
                findings.append(
                    _make_finding(
                        finding_id="SC_FINDING_07_OTIF_DENOMINATOR_AUDIT",
                        title="Self-Reported OTIF vs Recomputed On-Time-In-Full Denominator Audit",
                        severity="warning",
                        metric_name="otif_denominator_integrity",
                        metric_value={
                            "audited_rows": audited_rows,
                            "reported_otif_compliant_rows": reported_compliant_rows,
                            "reported_otif_rate_pct": round(reported_compliant_rows / audited_rows * 100.0, 2),
                            "in_full_violations_masked_as_otif": in_full_masked,
                            "on_time_violations_masked_as_otif": on_time_masked,
                            "early_violations_masked_as_otif": early_masked,
                            "on_time_early_window_days": early_window_days,
                            "distinct_masked_rows": masked_distinct_rows,
                            "recomputed_otif_rate_pct": round(
                                (reported_compliant_rows - masked_distinct_rows) / audited_rows * 100.0, 2
                            ),
                        },
                        interpretation=(
                            f"{masked_distinct_rows} shipment(s) are self-reported as OTIF-compliant while violating On-Time "
                            f"In-Full components ({in_full_masked} short-delivered vs ordered qty, {on_time_masked} delivered after "
                            f"the promised date, {early_masked} delivered early outside the {early_window_days:g}-day MABD window). "
                            f"Reported OTIF "
                            f"({round(reported_compliant_rows / audited_rows * 100.0, 2)}%) overstates recomputed OTIF "
                            f"({round((reported_compliant_rows - masked_distinct_rows) / audited_rows * 100.0, 2)}%) - classic "
                            "denominator error where In-Full is measured against shipped rather than ordered quantities."
                        ),
                        recommended_action=(
                            "Recompute OTIF from milestones (`On_Time = earliest_allowed <= actual_delivery <= promised` "
                            "(early arrivals outside the MABD window are misses), `In_Full = delivered_qty >= "
                            "ordered_qty`) with ordered_qty as the denominator, and audit the vendor scorecard pipeline for "
                            "shipped-qty self-reporting bias."
                        ),
                        affected_columns=otif_affected,
                    )
                )

        # 8. Ragged / Irregular Sensor Sampling Interval Audit
        #    (Round 5 guard: only meaningful with telemetry/entity context -
        #    an irregular ORDER/customer timestamp stream is not sensor
        #    sampling and must not raise the sensor-interval finding.)
        ts_col = next(
            (
                c.name
                for c in profile.columns
                if norm_by_col[c.name] in {"timestamp", "ts", "datetime"}
                or norm_by_col[c.name].endswith(("_timestamp", "_ts"))
            ),
            None,
        )
        if ts_col and rows:
            ragged_entity_col = next(
                (
                    c.name
                    for c in profile.columns
                    if re.search(
                        r"(^|_)(machine_id|unit_id|unit_number|engine_id|equipment_id|asset_id|bearing_id|station_id|line_id|lot_id|batch_id|spindle_id|tool_id)$",
                        norm_by_col[c.name],
                    )
                ),
                None,
            )
            has_telemetry_channel = any(
                _BOSCH_STATION_COL_REGEX.match(c.name)
                or _CMAPSS_SENSOR_COL_REGEX.match(c.name)
                or norm_by_col[c.name] in {"chamber_pressure", "metrology_cd_nm", "reaction_temp_c", "catalyst_kg", "excursion_temp_c", "tool_wear", "torque"}
                or "vibration" in norm_by_col[c.name]
                or norm_by_col[c.name].endswith("_rpm")
                or (norm_by_col[c.name].endswith("_temp_c") and norm_by_col[c.name] not in {"excursion_temp_c", "reaction_temp_c"})
                for c in profile.columns
            )
            if ragged_entity_col is None and not has_telemetry_channel:
                # No machine/bearing/sensor context: this is a transactional
                # timestamp stream, not a sensor sampling grid - stay silent.
                ts_col = None
        if ts_col and rows:
            ts_groups: dict[str, list[datetime]] = {}
            for r in rows:
                d_val = _parse_date(r.get(ts_col))
                if d_val is None:
                    continue
                group_key = str(r.get(ragged_entity_col)) if ragged_entity_col else "__all__"
                ts_groups.setdefault(group_key, []).append(d_val)

            all_intervals: list[float] = []
            worst_gap_ratio = 0.0
            max_gap_minutes = 0.0
            for dts in ts_groups.values():
                if len(dts) < 4:
                    continue
                dts_sorted = sorted(dts)
                gaps = [
                    (b - a).total_seconds() / 60.0
                    for a, b in zip(dts_sorted, dts_sorted[1:])
                    if (b - a).total_seconds() > 0
                ]
                if len(gaps) < 3:
                    continue
                all_intervals.extend(gaps)
                med_gap = statistics.median(gaps)
                mx_gap = max(gaps)
                max_gap_minutes = max(max_gap_minutes, mx_gap)
                if med_gap > 0:
                    worst_gap_ratio = max(worst_gap_ratio, mx_gap / med_gap)
            if all_intervals and worst_gap_ratio >= 8.0:
                findings.append(
                    _make_finding(
                        finding_id="SC_FINDING_08_RAGGED_SENSOR_INTERVALS",
                        title="Ragged / Irregular Sensor Sampling Interval Audit",
                        severity="warning",
                        metric_name="sensor_sampling_interval_ratio",
                        metric_value={
                            "max_to_median_interval_ratio": round(worst_gap_ratio, 2),
                            "max_gap_minutes": round(max_gap_minutes, 1),
                            "intervals_evaluated": len(all_intervals),
                            "entity_grouped": bool(ragged_entity_col),
                        },
                        interpretation=(
                            f"Timestamp column `{ts_col}` shows highly irregular sampling: the largest gap "
                            f"({max_gap_minutes:.0f} minutes) is {worst_gap_ratio:.0f}x the median interval, indicating ragged "
                            "sensor capture (dropped samples, shift pauses, or gateway outages)."
                        ),
                        recommended_action=(
                            "Resample telemetry onto a regular grid (e.g. 5-minute bins) with explicit gap masks, and avoid naive "
                            "row-index lag/rolling features that assume uniform sampling."
                        ),
                        affected_columns=[ts_col],
                    )
                )

        # 9. Inventory Record Accuracy: Physical Cycle-Count vs System On-Hand Mismatch
        count_col = next(
            (c.name for c in profile.columns if c.name.lower() in {"cycle_count_qty", "physical_count_qty", "counted_qty", "physical_inventory_qty"}),
            None,
        )
        if count_col and rows:
            system_onhand_col = next(
                (c.name for c in profile.columns if c.name != count_col and _ON_HAND_REGEX.search(c.name)),
                None,
            )
            if system_onhand_col:
                counted_rows = 0
                mismatch_rows = 0
                abs_variance_units = 0.0
                worst_mismatch: float | None = None
                for r in rows:
                    c_val = _to_float(r.get(count_col))
                    s_val = _to_float(r.get(system_onhand_col))
                    if c_val is None or s_val is None:
                        continue
                    counted_rows += 1
                    delta = abs(c_val - s_val)
                    if delta > 1e-9:
                        mismatch_rows += 1
                        abs_variance_units += delta
                        if worst_mismatch is None or delta > worst_mismatch:
                            worst_mismatch = delta
                if counted_rows and mismatch_rows:
                    ira_pct = round(100.0 * (counted_rows - mismatch_rows) / counted_rows, 2)
                    findings.append(
                        _make_finding(
                            finding_id="SC_FINDING_09_CYCLE_COUNT_MISMATCH",
                            title=f"Cycle-Count vs System On-Hand Mismatch (Inventory Record Accuracy {ira_pct:.1f}%)",
                            severity="warning" if ira_pct < 95.0 else "insight",
                            metric_name="inventory_record_accuracy",
                            metric_value={
                                "counted_rows": counted_rows,
                                "mismatched_rows": mismatch_rows,
                                "inventory_record_accuracy_pct": ira_pct,
                                "absolute_variance_units": round(abs_variance_units, 2),
                                "worst_single_location_variance_units": worst_mismatch,
                            },
                            interpretation=(
                                f"{mismatch_rows}/{counted_rows} cycle-counted locations disagree between physical counts "
                                f"(`{count_col}`) and system on-hand (`{system_onhand_col}`), yielding Inventory Record Accuracy "
                                f"(IRA) of {ira_pct:.1f}% and {abs_variance_units:.0f} units of absolute variance."
                            ),
                            recommended_action=(
                                "Reconcile phantom/dark stock (unposted receipts, mis-slotted returns) before trusting ERP on-hand "
                                "for replenishment, then re-baseline safety stock and reorder points from corrected physical positions."
                            ),
                            affected_columns=[system_onhand_col, count_col],
                        )
                    )

        # 10. Asset Survivorship / Selection Bias Audit (only failed units present)
        fail_col = next(
            (c.name for c in profile.columns if c.name.lower() in {"failure", "failure_flag", "is_failure", "failed", "breakdown_flag"}),
            None,
        )
        if fail_col and rows:
            fail_vals = [_to_float(r.get(fail_col)) for r in rows]
            clean_fail_vals = [v for v in fail_vals if v is not None]
            if len(clean_fail_vals) >= 8:
                fail_rate = sum(1 for v in clean_fail_vals if v > 0) / len(clean_fail_vals)
                bias_type = None
                if fail_rate == 1.0:
                    bias_type = "survivorship_only_failed_units"
                elif fail_rate == 0.0:
                    bias_type = "no_failure_events_observed"
                if bias_type is not None:
                    survivorship_affected = [fail_col]
                    machine_col_for_bias = next(
                        (c.name for c in profile.columns if _MACHINE_UNIT_REGEX.search(c.name)),
                        None,
                    )
                    if machine_col_for_bias and machine_col_for_bias not in survivorship_affected:
                        survivorship_affected.append(machine_col_for_bias)
                    findings.append(
                        _make_finding(
                            finding_id="SC_FINDING_10_ASSET_SURVIVORSHIP_BIAS",
                            title="Asset Survivorship / Selection Bias Audit",
                            severity="warning" if bias_type == "survivorship_only_failed_units" else "insight",
                            metric_name="asset_failure_selection_bias",
                            metric_value={
                                "failure_column": fail_col,
                                "evaluated_rows": len(clean_fail_vals),
                                "failure_rate_pct": round(fail_rate * 100.0, 2),
                                "bias_type": bias_type,
                            },
                            interpretation=(
                                f"Every record in this asset dataset has `{fail_col}` = 1 (failure rate "
                                f"{fail_rate * 100.0:.0f}%): the extract contains only failed/serviced units and "
                                "excludes still-operating (censored/surviving) assets - classic survivorship "
                                "selection bias that overstates the fleet base failure rate and cripples "
                                "survival/RUL calibration. If only failed/serviced units are in the extract, "
                                "survivorship bias follows - fleet-level RUL/degradation estimates need the "
                                "censored fleet too (the NASA C-MAPSS train set carries ALL units to failure; "
                                "real maintenance extracts rarely do)."
                                if bias_type == "survivorship_only_failed_units"
                                else f"No failure events observed in `{fail_col}` across {len(clean_fail_vals)} rows: supervised "
                                "failure prediction is impossible with this extract and surviving-unit censorship cannot be audited."
                            ),
                            recommended_action=(
                                "Obtain right-censored operating-unit histories, fit Weibull / Kaplan-Meier survival models on the "
                                "combined fleet, and never estimate fleet failure probability or RUL from failed-units-only extracts - "
                                "fleet-level RUL needs the censored fleet too."
                                if bias_type == "survivorship_only_failed_units"
                                else "Collect failed-asset records or recast the problem as unsupervised anomaly detection."
                            ),
                            affected_columns=survivorship_affected,
                        )
                    )

        # 11. Extreme Defect Class Imbalance Audit (Bosch Production Line style)
        defect_col = next(
            (c.name for c in profile.columns if c.name.lower() in {"defect_flag", "is_defect", "defect", "response", "scrap_flag", "ng_flag", "failed_inspection"}),
            None,
        )
        if defect_col and rows:
            d_vals = [_to_float(r.get(defect_col)) for r in rows]
            clean_d_vals = [v for v in d_vals if v is not None]
            if len(clean_d_vals) >= 8:
                pos_count = sum(1 for v in clean_d_vals if v > 0)
                pos_rate = pos_count / len(clean_d_vals)
                if 0.0 < pos_rate < 0.10:
                    findings.append(
                        _make_finding(
                            finding_id="SC_FINDING_11_DEFECT_CLASS_IMBALANCE",
                            title=f"Extreme Defect Class Imbalance ({pos_rate * 100.0:.2f}% positives)",
                            severity="warning",
                            metric_name="defect_class_imbalance",
                            metric_value={
                                "defect_column": defect_col,
                                "positive_rows": pos_count,
                                "total_rows": len(clean_d_vals),
                                "positive_rate_pct": round(pos_rate * 100.0, 2),
                                "imbalance_ratio": round((len(clean_d_vals) - pos_count) / max(pos_count, 1), 1),
                            },
                            interpretation=(
                                f"Only {pos_count}/{len(clean_d_vals)} rows ({pos_rate * 100.0:.2f}%) are positive in "
                                f"`{defect_col}` - Bosch-style extreme class imbalance where accuracy is meaningless "
                                f"(an all-negative model scores {round((1 - pos_rate) * 100.0, 1)}%)."
                            ),
                            recommended_action=(
                                "Optimize MCC (Matthews Correlation Coefficient) or PR-AUC instead of accuracy, calibrate decision "
                                "thresholds, and use stratified GroupKFold so rare defect rows never leak across splits."
                            ),
                            affected_columns=[defect_col],
                        )
                    )

        # 12. Cold-Chain Temperature Excursion Gate (S1): WHO/PAHO/CDC 2-8 C
        #     storage-band check on product/shipment temperature readings when
        #     cold-chain context exists (reefer / pharma / vaccine / cold_chain
        #     tokens in the dataset name, columns, metadata, or row values),
        #     with excursion-minute accumulation per container/shipment.
        cc_tokens: set[str] = _tokenize(profile.dataset_name)
        for k, v in profile.metadata.items():
            if isinstance(v, str):
                cc_tokens |= _tokenize(f"{k}_{v}")
        for col in profile.columns:
            cc_tokens |= _tokenize(col.name)
        for r in rows:
            for v in r.values():
                if isinstance(v, str):
                    cc_tokens |= _tokenize(v)
        if cc_tokens & _COLD_CHAIN_CONTEXT_TOKENS:
            temp_read_cols = [
                c.name
                for c in profile.columns
                if _COLD_TEMP_READING_COL_REGEX.search(c.name)
                and not _SETPOINT_TEMP_REGEX.search(c.name)
                and not _COLD_AMBIENT_EXCLUDE_REGEX.search(c.name)
            ]
            excursion_min_col = next(
                (
                    c.name
                    for c in profile.columns
                    if c.name.lower() in _EXCURSION_MINUTES_COL_NAMES
                ),
                None,
            )
            setpoint_col = next(
                (c.name for c in profile.columns if _SETPOINT_TEMP_REGEX.search(c.name)),
                None,
            )
            if temp_read_cols and rows:
                band_lo, band_hi = _COLD_CHAIN_BAND_C
                excursion_row_count = 0
                max_dev = 0.0
                worst_temp: float | None = None
                total_excursion_minutes = 0.0
                unlogged_excursion_rows = 0
                minutes_without_excursion_rows = 0
                per_entity_excursions: dict[str, dict[str, Any]] = {}
                entity_col = next(
                    (
                        c.name
                        for c in profile.columns
                        if c.name.lower() in {"container_id", "trailer_id", "shipment_id", "order_id", "lot_id", "asset_id"}
                    ),
                    None,
                )
                for r in rows:
                    row_out = False
                    for tc in temp_read_cols:
                        tv = _to_float(r.get(tc))
                        if tv is None:
                            continue
                        if tv < band_lo or tv > band_hi:
                            row_out = True
                            dev = (band_lo - tv) if tv < band_lo else (tv - band_hi)
                            if dev > max_dev:
                                max_dev = dev
                                worst_temp = tv
                    em = _to_float(r.get(excursion_min_col)) if excursion_min_col else None
                    if not row_out:
                        if em is not None and em > 0:
                            minutes_without_excursion_rows += 1
                        continue
                    excursion_row_count += 1
                    if em is not None and em > 0:
                        total_excursion_minutes += em
                    elif excursion_min_col is not None:
                        unlogged_excursion_rows += 1
                    key = str(r.get(entity_col)) if entity_col else "__all__"
                    ent = per_entity_excursions.setdefault(
                        key, {"excursion_rows": 0, "excursion_minutes": 0.0}
                    )
                    ent["excursion_rows"] += 1
                    ent["excursion_minutes"] += em if (em is not None and em > 0) else 0.0
                if excursion_row_count > 0:
                    worst_entity = max(
                        per_entity_excursions,
                        key=lambda k: (
                            per_entity_excursions[k]["excursion_minutes"],
                            per_entity_excursions[k]["excursion_rows"],
                        ),
                    )
                    cc_cols = list(temp_read_cols)
                    if excursion_min_col and excursion_min_col not in cc_cols:
                        cc_cols.append(excursion_min_col)
                    if entity_col and entity_col not in cc_cols:
                        cc_cols.append(entity_col)
                    findings.append(
                        _make_finding(
                            finding_id="SC_FINDING_12_COLD_CHAIN_EXCURSION",
                            title=(
                                f"Cold-Chain Excursion Gate: {excursion_row_count} Reading(s) Outside "
                                f"+{band_lo:g} to +{band_hi:g} C "
                                f"({round(total_excursion_minutes):g} Excursion-Minutes)"
                            ),
                            severity="warning",
                            metric_name="cold_chain_temperature_excursion",
                            metric_value={
                                "cold_chain_band_c": [band_lo, band_hi],
                                "temperature_columns": temp_read_cols,
                                "setpoint_column": setpoint_col,
                                "excursion_row_count": excursion_row_count,
                                "excursion_rate_pct": round(
                                    (excursion_row_count / len(rows)) * 100.0, 2
                                ),
                                "max_excursion_temp_c": worst_temp,
                                "max_band_deviation_c": round(max_dev, 2),
                                "total_excursion_minutes": round(total_excursion_minutes, 1),
                                "unlogged_excursion_rows": unlogged_excursion_rows,
                                "minutes_without_excursion_rows": minutes_without_excursion_rows,
                                "per_entity_excursions": per_entity_excursions,
                                "worst_entity": worst_entity,
                            },
                            interpretation=(
                                f"{excursion_row_count}/{len(rows)} cold-chain rows fall outside the "
                                f"+{band_lo:g} to +{band_hi:g} C vaccine/biologic storage band "
                                f"(WHO Controlled Temperature Chain / CDC Vaccine Storage Toolkit), "
                                f"worst reading {worst_temp:g} C accumulating "
                                f"{round(total_excursion_minutes):g} excursion-minutes"
                                + (f", localized to {worst_entity}" if worst_entity != "__all__" else "")
                                + ". Excursions require documented product disposition before release."
                            ),
                            recommended_action=(
                                "Quarantine affected lots, obtain stability/disposition sign-off before "
                                "release, investigate the reefer unit and lane on the worst entity, and "
                                "close the loop between excursion_minutes logging and temperature readings."
                            ),
                            affected_columns=cc_cols,
                        )
                    )

        # 13. SPC Process Capability Audit (S3): recompute
        #     Cpk = min(USL - mu, mu - LSL) / (3 * sigma) from spec-limit
        #     columns, flag Cpk < 1.33 (critical below 1.0, NIST), and
        #     cross-check any supplied within_spec_flag / reported cpk index.
        usl_col = next((c.name for c in profile.columns if _USL_COL_REGEX.search(c.name)), None)
        lsl_col = next((c.name for c in profile.columns if _LSL_COL_REGEX.search(c.name)), None)
        if (usl_col or lsl_col) and rows:
            def _ts_like_col(name: str) -> bool:
                ln = name.lower()
                return (
                    ln in {"timestamp", "ts", "datetime", "date", "time"}
                    or ln.endswith(("_ts", "_timestamp", "_date", "_time", "_datetime"))
                )

            def _numeric_parse_count(col_name: str) -> int:
                return sum(1 for r in rows if _to_float(r.get(col_name)) is not None)

            # Measurement column priority: dimension-like > measurement-like >
            # generic value columns; timestamp columns (e.g. `measurement_ts`)
            # are never measurements, and candidates must parse numerically.
            meas_col = next(
                (
                    c.name
                    for c in profile.columns
                    if "dimension" in c.name.lower()
                    and not _ts_like_col(c.name)
                    and _numeric_parse_count(c.name) >= 2
                ),
                None,
            )
            if meas_col is None:
                for c in profile.columns:
                    if _ts_like_col(c.name) or c.name in (usl_col, lsl_col):
                        continue
                    if (
                        "measure" in c.name.lower()
                        or c.name.lower() in {"value", "reading", "observed_value", "actual_value", "part_value"}
                    ) and _numeric_parse_count(c.name) >= 2:
                        meas_col = c.name
                        break
            if meas_col is not None and meas_col not in (usl_col, lsl_col):
                meas_vals: list[float] = []
                row_specs: list[tuple[float | None, float | None]] = []
                row_flags: list[float | None] = []
                row_reported_cpks: list[float | None] = []
                flag_col = next(
                    (
                        c.name
                        for c in profile.columns
                        if c.name.lower() in _WITHIN_SPEC_FLAG_COL_NAMES
                    ),
                    None,
                )
                reported_cpk_col = next(
                    (
                        c.name
                        for c in profile.columns
                        if c.name.lower() in _CPK_REPORTED_COL_NAMES
                    ),
                    None,
                )
                for r in rows:
                    v = _to_float(r.get(meas_col))
                    if v is None:
                        continue
                    usl_v = _to_float(r.get(usl_col)) if usl_col else None
                    lsl_v = _to_float(r.get(lsl_col)) if lsl_col else None
                    fl_v = _to_float(r.get(flag_col)) if flag_col else None
                    cpk_v = _to_float(r.get(reported_cpk_col)) if reported_cpk_col else None
                    meas_vals.append(v)
                    row_specs.append((usl_v, lsl_v))
                    row_flags.append(fl_v)
                    row_reported_cpks.append(cpk_v)
                if len(meas_vals) >= 2:
                    mu_m = statistics.mean(meas_vals)
                    sigma_m = statistics.pstdev(meas_vals)
                    usl_med = (
                        statistics.median([u for u, _ in row_specs if u is not None])
                        if any(u is not None for u, _ in row_specs)
                        else None
                    )
                    lsl_med = (
                        statistics.median([l for _, l in row_specs if l is not None])
                        if any(l is not None for _, l in row_specs)
                        else None
                    )
                    recomputed_cpk: float | None = None
                    if sigma_m > 1e-12:
                        margins = []
                        if usl_med is not None:
                            margins.append(usl_med - mu_m)
                        if lsl_med is not None:
                            margins.append(mu_m - lsl_med)
                        if margins:
                            recomputed_cpk = round(min(margins) / (3.0 * sigma_m), 4)
                    out_of_spec_rows = 0
                    false_pass_rows = 0
                    over_flagged_rows = 0
                    for v, (usl_v, lsl_v), fl in zip(meas_vals, row_specs, row_flags):
                        u_eff = usl_v if usl_v is not None else usl_med
                        l_eff = lsl_v if lsl_v is not None else lsl_med
                        in_spec = True
                        if u_eff is not None and v > u_eff:
                            in_spec = False
                        if l_eff is not None and v < l_eff:
                            in_spec = False
                        if not in_spec:
                            out_of_spec_rows += 1
                        if fl is None:
                            continue
                        flag_truthy = fl > 0
                        if flag_truthy and not in_spec:
                            false_pass_rows += 1
                        elif not flag_truthy and in_spec:
                            over_flagged_rows += 1
                    min_reported_cpk: float | None = None
                    rep_clean = [x for x in row_reported_cpks if x is not None]
                    if rep_clean:
                        min_reported_cpk = round(min(rep_clean), 4)
                    integrity_violations = false_pass_rows + over_flagged_rows
                    capability_breach = (
                        recomputed_cpk is not None and recomputed_cpk < _SPC_CAPABILITY_THRESHOLD
                    ) or (min_reported_cpk is not None and min_reported_cpk < _SPC_CAPABILITY_THRESHOLD)
                    if capability_breach or integrity_violations > 0:
                        spc_cols = [meas_col]
                        for c in (usl_col, lsl_col, flag_col, reported_cpk_col):
                            if c and c not in spc_cols:
                                spc_cols.append(c)
                        findings.append(
                            _make_finding(
                                finding_id="SC_FINDING_13_PROCESS_CAPABILITY",
                                title=(
                                    f"SPC Process Capability Audit: Recomputed Cpk = "
                                    f"{recomputed_cpk if recomputed_cpk is not None else 'n/a'} "
                                    f"(Threshold {_SPC_CAPABILITY_THRESHOLD})"
                                ),
                                severity=(
                                    "critical"
                                    if (
                                        (recomputed_cpk is not None and recomputed_cpk < 1.0)
                                        or false_pass_rows > 0
                                    )
                                    else "warning"
                                ),
                                metric_name="process_capability_cpk",
                                metric_value={
                                    "measurement_column": meas_col,
                                    "usl_column": usl_col,
                                    "lsl_column": lsl_col,
                                    "usl": usl_med,
                                    "lsl": lsl_med,
                                    "mean": round(mu_m, 6),
                                    "sigma": round(sigma_m, 6),
                                    "recomputed_cpk": recomputed_cpk,
                                    "capability_threshold": _SPC_CAPABILITY_THRESHOLD,
                                    "capable": (recomputed_cpk is not None and recomputed_cpk >= _SPC_CAPABILITY_THRESHOLD),
                                    "reported_cpk_column": reported_cpk_col,
                                    "min_reported_cpk": min_reported_cpk,
                                    "rows_evaluated": len(meas_vals),
                                    "out_of_spec_rows": out_of_spec_rows,
                                    "within_spec_flag_column": flag_col,
                                    "false_pass_rows": false_pass_rows,
                                    "over_flagged_rows": over_flagged_rows,
                                    "within_spec_integrity_violation_rows": integrity_violations,
                                },
                                interpretation=(
                                    f"Process capability recomputed from spec limits is Cpk = "
                                    f"{recomputed_cpk if recomputed_cpk is not None else 'n/a'} "
                                    f"(mu={mu_m:.4f}, sigma={sigma_m:.4f}, "
                                    f"USL={usl_med}, LSL={lsl_med}), below the {_SPC_CAPABILITY_THRESHOLD} "
                                    "capability threshold - a common industry CONVENTION (automotive/AIAG "
                                    "minimum; 1.67 for safety-critical characteristics), not a NIST/universal "
                                    f"standard - the process "
                                    f"cannot hold the spec; {out_of_spec_rows} measurement row(s) fall "
                                    "outside limits"
                                    + (
                                        f" and {min_reported_cpk} is the lowest reported cpk index"
                                        if min_reported_cpk is not None
                                        else ""
                                    )
                                    + (
                                        f". within_spec_flag integrity violated on {integrity_violations} row(s) "
                                        f"({false_pass_rows} out-of-spec rows flagged as within-spec!)"
                                        if integrity_violations > 0
                                        else ""
                                    )
                                ),
                                recommended_action=(
                                    "Bring the process into statistical control (Cpk presumes stability), "
                                    "center it against the spec midpoint and reduce variation until Cpk >= 1.33 "
                                    "(1.67 for safety-critical characteristics; 1.33 is an industry convention, "
                                    "not a NIST/universal standard), and never trust a self-reported "
                                    "within_spec_flag over recomputation from USL/LSL."
                                ),
                                affected_columns=spc_cols,
                            )
                        )

        # 14. ABC-XYZ Class-Tier Service Levels, Fill-Rate Beta & Croston/SBA
        #     Intermittent-Demand Audit (S5): z-tiers keyed off abc_class
        #     (A: 99% CSL / z=2.33, B: 97.5% / 1.96, C: 95% / 1.65), per-SKU
        #     fill rate beta = sum(delivered)/sum(ordered), and lumpy-demand
        #     detection (zero share >= 40%, Syntetos-Boylan ADI/CV^2 grid)
        #     steering to Croston/SBA instead of normal-approximation safety stock.
        abc_col = next(
            (c.name for c in profile.columns if c.name.lower() in _ABC_CLASS_COL_NAMES),
            None,
        )
        xyz_col = next(
            (c.name for c in profile.columns if c.name.lower() in _XYZ_CLASS_COL_NAMES),
            None,
        )
        if (abc_col or xyz_col or demand_cols) and rows:
            per_sku_stats: dict[str, dict[str, Any]] = {}
            lumpy_skus: list[str] = []
            sku_col = next(
                (
                    c.name
                    for c in profile.columns
                    if c.name.lower() in {"sku_id", "sku", "item_id", "product_id", "part_id", "part_sku_id", "component_sku_id"}
                ),
                None,
            )
            if demand_cols:
                date_col = next(
                    (
                        c.name
                        for c in profile.columns
                        if c.name.lower() in {"date", "period", "week", "month", "day"}
                        or c.name.lower().endswith("_date")
                    ),
                    None,
                )
                demand_groups: dict[str, list[tuple[datetime | None, float]]] = {}
                for r in rows:
                    dv = _to_float(r.get(demand_cols[0]))
                    if dv is None:
                        continue
                    key = str(r.get(sku_col)) if sku_col else "__all__"
                    d_ord = _parse_date(r.get(date_col)) if date_col else None
                    demand_groups.setdefault(key, []).append((d_ord, dv))
                for key, pairs in demand_groups.items():
                    if all(d is not None for d, _ in pairs):
                        pairs.sort(key=lambda x: x[0])
                    series = [v for _, v in pairs]
                    pattern_stats = _demand_pattern_stats(series)
                    entry: dict[str, Any] = dict(pattern_stats)
                    entry["demand_mean"] = round(statistics.mean(series), 4)
                    entry["demand_std"] = round(statistics.pstdev(series), 4) if len(series) >= 2 else 0.0
                    group_rows = [
                        r
                        for r in rows
                        if (str(r.get(sku_col)) if sku_col else "__all__") == key
                    ]
                    if abc_col:
                        abc_vals = [
                            str(r.get(abc_col)).strip().upper()
                            for r in group_rows
                            if r.get(abc_col) is not None
                        ]
                        entry["abc_class"] = (
                            max(set(abc_vals), key=abc_vals.count) if abc_vals else None
                        )
                    else:
                        entry["abc_class"] = None
                    if xyz_col:
                        xyz_vals = [
                            str(r.get(xyz_col)).strip().upper()
                            for r in group_rows
                            if r.get(xyz_col) is not None
                        ]
                        entry["xyz_class"] = (
                            max(set(xyz_vals), key=xyz_vals.count) if xyz_vals else None
                        )
                    else:
                        entry["xyz_class"] = None
                    if deliv_qty_col and ord_qty_col:
                        d_sum = 0.0
                        o_sum = 0.0
                        for r in rows:
                            if sku_col and str(r.get(sku_col)) != key:
                                continue
                            dq = _to_float(r.get(deliv_qty_col))
                            oq = _to_float(r.get(ord_qty_col))
                            if dq is not None:
                                d_sum += dq
                            if oq is not None:
                                o_sum += oq
                        entry["fill_rate_beta"] = round(d_sum / o_sum, 4) if o_sum > 0 else None
                    else:
                        entry["fill_rate_beta"] = None
                    per_sku_stats[key] = entry
                    if (
                        entry["zero_demand_share"] >= _LUMPY_ZERO_SHARE_CUTOFF
                        and entry["demand_pattern"] in ("lumpy", "intermittent")
                    ):
                        lumpy_skus.append(key)
            class_service_tiers: dict[str, dict[str, Any]] = {}
            if abc_col:
                ss_col = next(
                    (c.name for c in profile.columns if c.name.lower() in _SAFETY_STOCK_COL_NAMES),
                    None,
                )
                lt_col = lt_cols[0] if lt_cols else None
                for class_letter, z_tier in _Z_BY_ABC_CLASS.items():
                    class_rows = [
                        r
                        for r in rows
                        if str(r.get(abc_col)).strip().upper() == class_letter
                    ]
                    if not class_rows:
                        continue
                    d_vals = [_to_float(r.get(demand_cols[0])) for r in class_rows] if demand_cols else []
                    d_vals = [x for x in d_vals if x is not None]
                    tier: dict[str, Any] = {
                        "z": z_tier,
                        "cycle_service_level_pct": _CSL_PCT_BY_ABC_CLASS[class_letter],
                        "rows": len(class_rows),
                    }
                    if len(d_vals) >= 2 and lt_col:
                        lt_vals = [_to_float(r.get(lt_col)) for r in class_rows]
                        lt_vals = [x for x in lt_vals if x is not None]
                        if lt_vals:
                            mu_d_c = statistics.mean(d_vals)
                            sigma_d_c = statistics.pstdev(d_vals)
                            mu_l_c = statistics.mean(lt_vals)
                            sigma_l_c = statistics.pstdev(lt_vals) if len(lt_vals) >= 2 else 0.0
                            tier["demand_mean"] = round(mu_d_c, 4)
                            tier["demand_std"] = round(sigma_d_c, 4)
                            tier["lead_time_mean"] = round(mu_l_c, 4)
                            tier["lead_time_std"] = round(sigma_l_c, 4)
                            tier["class_tier_safety_stock"] = round(
                                z_tier * math.sqrt(max(0.0, mu_l_c) * (sigma_d_c ** 2) + (mu_d_c ** 2) * (sigma_l_c ** 2)),
                                4,
                            )
                    if ss_col:
                        ss_vals = [_to_float(r.get(ss_col)) for r in class_rows]
                        ss_vals = [x for x in ss_vals if x is not None]
                        if ss_vals:
                            tier["current_safety_stock_mean"] = round(statistics.mean(ss_vals), 4)
                            if "class_tier_safety_stock" in tier:
                                tier["safety_stock_gap"] = round(
                                    tier["current_safety_stock_mean"] - tier["class_tier_safety_stock"], 4
                                )
                    class_service_tiers[class_letter] = tier
            xyz_cv_check: dict[str, dict[str, Any]] = {}
            if xyz_col and demand_cols:
                for xyz_letter in {"X", "Y", "Z"}:
                    xyz_rows = [
                        r
                        for r in rows
                        if str(r.get(xyz_col)).strip().upper() == xyz_letter
                    ]
                    d_vals = [_to_float(r.get(demand_cols[0])) for r in xyz_rows]
                    d_vals = [x for x in d_vals if x is not None]
                    if len(d_vals) >= 2:
                        mu_x = statistics.mean(d_vals)
                        sd_x = statistics.pstdev(d_vals)
                        xyz_cv_check[xyz_letter] = {
                            "rows": len(d_vals),
                            "demand_cv": round(sd_x / mu_x, 4) if abs(mu_x) > 1e-9 else None,
                        }
            if per_sku_stats and (abc_col or xyz_col or lumpy_skus):
                min_fill_rate = min(
                    (e["fill_rate_beta"] for e in per_sku_stats.values() if e["fill_rate_beta"] is not None),
                    default=None,
                )
                ss_underprotected = any(
                    t.get("safety_stock_gap") is not None and t["safety_stock_gap"] < 0
                    for t in class_service_tiers.values()
                )
                svc_sev = (
                    "warning"
                    if (lumpy_skus or ss_underprotected or (min_fill_rate is not None and min_fill_rate < 0.95))
                    else "insight"
                )
                abcxyz_cols = [c for c in (abc_col, xyz_col, demand_cols[0] if demand_cols else None, sku_col) if c]
                if deliv_qty_col and deliv_qty_col not in abcxyz_cols:
                    abcxyz_cols.append(deliv_qty_col)
                if ord_qty_col and ord_qty_col not in abcxyz_cols:
                    abcxyz_cols.append(ord_qty_col)
                findings.append(
                    _make_finding(
                        finding_id="SC_FINDING_14_ABC_XYZ_SERVICE_LEVELS_AND_CROSTON",
                        title=(
                            "ABC-XYZ Class-Tier Service Levels, Fill-Rate Beta & "
                            "Croston/SBA Intermittent-Demand Audit"
                        ),
                        severity=svc_sev,
                        metric_name="abc_xyz_service_levels_and_croston",
                        metric_value={
                            "abc_class_column": abc_col,
                            "xyz_class_column": xyz_col,
                            "class_service_tiers": class_service_tiers,
                            "per_sku": per_sku_stats,
                            "xyz_demand_cv_check": xyz_cv_check,
                            "lumpy_skus": sorted(lumpy_skus),
                            "lumpy_zero_share_cutoff": _LUMPY_ZERO_SHARE_CUTOFF,
                            "croston_alpha": _CROSTON_ALPHA,
                        },
                        interpretation=(
                            (
                                f"Class-tier service levels recomputed from abc_class: "
                                + ", ".join(
                                    f"{k}: z={t['z']} ({t['cycle_service_level_pct']}% CSL)"
                                    for k, t in sorted(class_service_tiers.items())
                                )
                                + "; "
                                if class_service_tiers
                                else ""
                            )
                            + (
                                f"lumpy/intermittent demand detected on {', '.join(sorted(lumpy_skus))} "
                                f"(zero-demand share >= {int(_LUMPY_ZERO_SHARE_CUTOFF * 100)}% of periods, "
                                "Syntetos-Boylan ADI/CV^2 grid) - steer these SKUs to Croston/SBA "
                                "forecasts instead of the normal-approximation safety-stock formula "
                                "(Kostencko & Hyndman 2006 diagonal: use SBA whenever CV^2 > 2 - (3/2)*ADI; "
                                "per-SKU Croston fits are scored with the zero-division-proof MAAPE, "
                                "Kim & Kim 2016, instead of MAPE)"
                                if lumpy_skus
                                else "no lumpy/intermittent demand patterns detected"
                            )
                            + (
                                f"; fill-rate beta as low as {min_fill_rate} against the class CSL targets"
                                if min_fill_rate is not None and min_fill_rate < 0.95
                                else ""
                            )
                            + (
                                "; class-tier safety stock exceeds the currently configured buffer"
                                if ss_underprotected
                                else ""
                            )
                        ),
                        recommended_action=(
                            "Size safety stock per class tier (A: z=2.33/99% CSL, B: 1.96/97.5%, C: 1.65/95%) "
                            "with the joint demand+lead-time convolution, track fill-rate beta = "
                            "sum(delivered)/sum(ordered) per SKU, and replace normal-approximation "
                            "forecasts with Croston/SBA on lumpy SKUs (zero share >= 40%, ADI >= 1.32)."
                        ),
                        affected_columns=abcxyz_cols,
                    )
                )

        # 15. OTIF Late-Delivery & Promise-Miss Audit on natural-language schemas
        #     (Round 5): DataCo-style real-vs-scheduled shipping DURATION pairs
        #     ('Days for shipping (real)' vs 'Days for shipment (scheduled)'),
        #     self-reported late_delivery_risk flags, and 'Delivery Status'
        #     categoricals. No date pairs exist in these datasets, so the
        #     date-pair machinery in finding 03 alone never fires on them.
        actual_days_col = _first_col(
            "days_for_shipping_real",
            "actual_shipping_days",
            "actual_transit_days",
            "real_shipping_days",
            "shipping_days_actual",
        )
        scheduled_days_col = _first_col(
            "days_for_shipment_scheduled",
            "scheduled_shipping_days",
            "promised_shipping_days",
            "planned_shipping_days",
            "shipment_days_scheduled",
        )
        late_flag_col = _first_col(
            "late_delivery_risk",
            "late_delivery_flag",
            "is_late_delivery",
            "late_delivery",
        )
        delivery_status_col = _first_col(
            "delivery_status",
            "delivery_state",
            "shipment_status",
            "order_delivery_status",
        )

        otif_duration_pairs: list[tuple[float, float]] = []
        if actual_days_col and scheduled_days_col:
            for r in rows:
                a = _to_float(r.get(actual_days_col))
                s = _to_float(r.get(scheduled_days_col))
                if a is not None and s is not None:
                    otif_duration_pairs.append((a, s))
        late_flag_vals: list[bool] = []
        if late_flag_col:
            for r in rows:
                v = r.get(late_flag_col)
                if _to_float(v) is not None:
                    late_flag_vals.append(_is_truthy_flag(v))
        status_late_rows = 0
        status_rows = 0
        status_late_example = None
        if delivery_status_col:
            for r in rows:
                sv = r.get(delivery_status_col)
                if sv is None or str(sv).strip() == "":
                    continue
                status_rows += 1
                if "late" in str(sv).lower():
                    status_late_rows += 1
                    status_late_example = status_late_example or str(sv)

        if otif_duration_pairs or late_flag_vals or status_rows:
            mv: dict[str, Any] = {}
            interp_parts: list[str] = []
            late15_cols: list[str] = []
            late_share_pct: float | None = None
            if otif_duration_pairs:
                gaps = [a - s for a, s in otif_duration_pairs]
                late_rows = sum(1 for g in gaps if g > 1e-9)
                early_rows = sum(1 for g in gaps if g < -1e-9)
                late_share_pct = round(100.0 * late_rows / len(gaps), 2)
                late_gaps = [g for g in gaps if g > 1e-9]
                sorted_gaps = sorted(gaps)
                p95_gap = sorted_gaps[min(len(sorted_gaps) - 1, int(round(0.95 * (len(sorted_gaps) - 1))))]
                flag_consistency = None
                if late_flag_col:
                    flagged_not_late = 0
                    unflagged_late = 0
                    audited = 0
                    for r in rows:
                        a = _to_float(r.get(actual_days_col))
                        s = _to_float(r.get(scheduled_days_col))
                        f = _to_float(r.get(late_flag_col))
                        if a is None or s is None or f is None:
                            continue
                        audited += 1
                        is_late = a > s + 1e-9
                        is_flagged = f > 0
                        if is_flagged and not is_late:
                            flagged_not_late += 1
                        elif not is_flagged and is_late:
                            unflagged_late += 1
                    flag_consistency = {
                        "audited_rows": audited,
                        "flagged_but_shipped_on_time": flagged_not_late,
                        "unflagged_but_shipped_late": unflagged_late,
                    }
                mv.update(
                    {
                        "basis": "real_vs_scheduled_duration_pair",
                        "actual_days_column": actual_days_col,
                        "scheduled_days_column": scheduled_days_col,
                        "rows_compared": len(gaps),
                        "late_rows": late_rows,
                        "early_rows": early_rows,
                        "late_share_pct": late_share_pct,
                        "mean_actual_days": round(statistics.mean([a for a, _ in otif_duration_pairs]), 3),
                        "mean_scheduled_days": round(statistics.mean([s for _, s in otif_duration_pairs]), 3),
                        "mean_delay_when_late_days": round(statistics.mean(late_gaps), 3) if late_gaps else 0.0,
                        "p95_delay_days": round(p95_gap, 3),
                        "late_risk_flag_consistency": flag_consistency,
                    }
                )
                late15_cols += [actual_days_col, scheduled_days_col]
                if late_flag_col:
                    late15_cols.append(late_flag_col)
                interp_parts.append(
                    f"{late_share_pct:.2f}% of {len(gaps)} comparable shipments took LONGER to ship than scheduled "
                    f"(mean actual {statistics.mean([a for a, _ in otif_duration_pairs]):.2f}d vs scheduled "
                    f"{statistics.mean([s for _, s in otif_duration_pairs]):.2f}d, p95 delay {p95_gap:.2f}d)"
                )
                if late_flag_col and flag_consistency and flag_consistency["audited_rows"]:
                    fc = flag_consistency
                    interp_parts.append(
                        f"the self-reported `{late_flag_col}` flag disagrees with the recomputed durations on "
                        f"{fc['flagged_but_shipped_on_time']} flagged-but-on-time and "
                        f"{fc['unflagged_but_shipped_late']} unflagged-but-late rows"
                    )
            elif late_flag_vals:
                late_share_pct = round(100.0 * sum(late_flag_vals) / len(late_flag_vals), 2)
                mv.update(
                    {
                        "basis": "late_delivery_risk_flag",
                        "late_risk_flag_column": late_flag_col,
                        "flagged_rows": sum(late_flag_vals),
                        "rows_evaluated": len(late_flag_vals),
                        "late_risk_share_pct": late_share_pct,
                    }
                )
                late15_cols.append(late_flag_col)
                interp_parts.append(
                    f"{late_share_pct:.2f}% of {len(late_flag_vals)} rows carry the self-reported late-delivery-risk flag"
                )
            else:
                late_share_pct = round(100.0 * status_late_rows / status_rows, 2) if status_rows else 0.0
                mv.update(
                    {
                        "basis": "delivery_status_values",
                        "delivery_status_column": delivery_status_col,
                        "rows_evaluated": status_rows,
                        "late_status_rows": status_late_rows,
                        "late_status_share_pct": late_share_pct,
                        "late_status_example": status_late_example,
                    }
                )
                late15_cols.append(delivery_status_col)
                interp_parts.append(
                    f"{status_late_rows}/{status_rows} rows ({late_share_pct:.2f}%) report a late-delivery status value "
                    f"({status_late_example!r}) in `{delivery_status_col}`"
                )
            sev15 = "warning" if (late_share_pct is not None and late_share_pct >= 20.0) else "insight"
            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_15_OTIF_LATE_DELIVERY_AND_PROMISE_MISS",
                    title=(
                        "OTIF Late-Delivery & Promise-Miss Audit "
                        f"({late_share_pct:.1f}% late)" if late_share_pct is not None
                        else "OTIF Late-Delivery & Promise-Miss Audit"
                    ),
                    severity=sev15,
                    metric_name="otif_late_delivery_promise_miss",
                    metric_value=mv,
                    interpretation=" ".join(interp_parts)
                    + ". On-time-in-full decompose: late shipping is the dominant failure mode, "
                    "and self-reported flags must be recomputed from the duration pair.",
                    recommended_action=(
                        "Root-cause the late-delivery tail by lane/carrier/product, recompute on-time from the "
                        "actual-vs-scheduled shipping durations instead of trusting self-reported flags, and "
                        "re-baseline promised shipping days at the p95 of actual transit performance."
                    ),
                    affected_columns=late15_cols,
                )
            )

        # 16. Monetary Amount Resolution, Mixed-Type Integrity & Duplicate
        #     Document-Key/Amount Group Audit (Round 5). Name-token amount
        #     columns are preferred; when none exists the column is resolved by
        #     VALUE SNIFFING (currency-scale distribution) and the finding
        #     reports the sniffing basis honestly (Dallas-style `chksubtot`).
        amount_col: str | None = None
        amount_basis: str | None = None
        for _n in _AMOUNT_NAME_NORMS:
            if _n in norm_map:
                amount_col = norm_map[_n]
                amount_basis = "name_token"
                break
        sniff_evidence: dict[str, Any] | None = None
        if amount_col is None and rows:
            amount_col, sniff_evidence = _sniff_amount_column(profile, rows)
            amount_basis = "value_sniffed_distribution" if amount_col else None

        if amount_col and rows:
            monetary_candidates: dict[str, dict[str, Any]] = {}
            for _n in _AMOUNT_NAME_NORMS:
                if _n in norm_map:
                    cand = norm_map[_n]
                    parsed = non_numeric = 0
                    example_bad: str | None = None
                    for r in rows:
                        v = r.get(cand)
                        if v is None or (isinstance(v, str) and not v.strip()):
                            continue
                        if _to_float(v) is None:
                            non_numeric += 1
                            example_bad = example_bad or str(v)
                        parsed += 1 if _to_float(v) is not None else 0
                    if cand:
                        monetary_candidates[cand] = {
                            "non_numeric_rows": non_numeric,
                            "non_numeric_example": example_bad,
                            "rows_seen": parsed + non_numeric,
                        }
            amount_vals: list[float] = []
            non_numeric_rows = 0
            non_numeric_example: str | None = None
            for r in rows:
                v = r.get(amount_col)
                if v is None or (isinstance(v, str) and not v.strip()):
                    continue
                fv = _to_float(v)
                if fv is None:
                    non_numeric_rows += 1
                    non_numeric_example = non_numeric_example or str(v)
                else:
                    amount_vals.append(fv)
            negative_rows = sum(1 for v in amount_vals if v < 0)
            negative_value_sum = round(sum(v for v in amount_vals if v < 0), 2)

            doc_key_col = next((norm_map[_n] for _n in _DOC_KEY_NORMS if _n in norm_map), None)
            vendor_key_col = next((norm_map[_n] for _n in _VENDOR_KEY_NORMS if _n in norm_map), None)

            dup_groups: dict[tuple, dict[str, Any]] = {}
            if doc_key_col:
                for r in rows:
                    av = _to_float(r.get(amount_col))
                    if av is None:
                        continue
                    key = (
                        (str(r.get(vendor_key_col)) if vendor_key_col else ""),
                        str(r.get(doc_key_col)),
                        round(av, 2),
                    )
                    g = dup_groups.setdefault(key, {"rows": 0, "amount": round(av, 2)})
                    g["rows"] += 1
            duplicate_group_list = [
                {"key": " | ".join(str(k) for k in key if k), "amount": g["amount"], "rows": g["rows"]}
                for key, g in sorted(dup_groups.items(), key=lambda kv: (-kv[1]["rows"], -kv[1]["amount"]))
                if g["rows"] >= 2
            ]
            dup_rows = sum(g["rows"] for g in duplicate_group_list)
            duplicate_exposure = round(sum(g["amount"] * (g["rows"] - 1) for g in duplicate_group_list), 2)
            dup_row_share_pct = round(100.0 * dup_rows / max(len(amount_vals), 1), 2)
            negative_share_pct = round(100.0 * negative_rows / max(len(amount_vals), 1), 2)
            non_numeric_share_pct = round(100.0 * non_numeric_rows / max(len(amount_vals) + non_numeric_rows, 1), 2)
            mixed_candidate_share_pct = round(
                100.0
                * max(
                    (
                        st["non_numeric_rows"] / st["rows_seen"]
                        for st in monetary_candidates.values()
                        if st["rows_seen"]
                    ),
                    default=0.0,
                ),
                2,
            )

            mixed_candidate_rows = sum(st["non_numeric_rows"] for st in monetary_candidates.values())
            if duplicate_group_list or non_numeric_rows or negative_rows or mixed_candidate_rows:
                f16_cols = [amount_col]
                for c in (doc_key_col, vendor_key_col):
                    if c and c not in f16_cols:
                        f16_cols.append(c)
                mixed_cols = [c for c, st in monetary_candidates.items() if st["non_numeric_rows"]]
                f16_cols += [c for c in mixed_cols if c not in f16_cols]
                mv16: dict[str, Any] = {
                    "amount_column": amount_col,
                    "amount_resolution_basis": amount_basis,
                    "sniffing_evidence": sniff_evidence,
                    "rows_evaluated": len(amount_vals) + non_numeric_rows,
                    "numeric_rows": len(amount_vals),
                    "non_numeric_rows": non_numeric_rows,
                    "non_numeric_share_pct": non_numeric_share_pct,
                    "non_numeric_example": non_numeric_example,
                    "mixed_type_monetary_columns": mixed_cols,
                    "mixed_type_candidate_share_pct": mixed_candidate_share_pct,
                    "negative_rows": negative_rows,
                    "negative_share_pct": negative_share_pct,
                    "negative_value_sum": negative_value_sum,
                    "sum_amounts": round(sum(amount_vals), 2),
                    "mean_amount": round(statistics.mean(amount_vals), 2) if amount_vals else None,
                    "median_amount": round(statistics.median(amount_vals), 2) if amount_vals else None,
                    "document_key_column": doc_key_col,
                    "vendor_key_column": vendor_key_col,
                    "duplicate_group_count": len(duplicate_group_list),
                    "duplicate_rows": dup_rows,
                    "duplicate_row_share_pct": dup_row_share_pct,
                    "duplicate_value_exposure": duplicate_exposure,
                    "top_duplicate_groups": duplicate_group_list[:5],
                }
                interp16_parts: list[str] = []
                if amount_basis == "value_sniffed_distribution":
                    interp16_parts.append(
                        f"Monetary amount column `{amount_col}` was resolved by VALUE SNIFFING (no monetary name "
                        f"token matched; {sniff_evidence.get('cent_quantized_share', 0):.0%} of values are "
                        "2-decimal cent-quantized with currency-scale magnitudes)"
                    )
                else:
                    interp16_parts.append(f"Monetary amount column `{amount_col}` resolved by name token")
                if non_numeric_rows:
                    interp16_parts.append(
                        f"{non_numeric_rows} non-numeric value(s) in monetary columns "
                        f"(e.g. {non_numeric_example!r}) - mixed-type amounts silently disable numeric analysis"
                    )
                if negative_rows:
                    interp16_parts.append(
                        f"{negative_rows} negative amount row(s) ({negative_share_pct:.2f}%, sum "
                        f"{negative_value_sum:,.2f}) - loss-making or credit/correction lines"
                    )
                if duplicate_group_list:
                    interp16_parts.append(
                        f"{len(duplicate_group_list)} duplicate (document-key, amount) group(s) covering {dup_rows} "
                        f"rows ({dup_row_share_pct:.2f}%) with exposure {duplicate_exposure:,.2f}"
                    )
                sev16 = (
                    "warning"
                    if (
                        non_numeric_share_pct >= 5.0
                        or mixed_candidate_share_pct >= 5.0
                        or dup_row_share_pct >= 5.0
                        or negative_share_pct >= 10.0
                    )
                    else "insight"
                )
                findings.append(
                    _make_finding(
                        finding_id="SC_FINDING_16_AMOUNT_INTEGRITY_AND_DUPLICATES",
                        title="Monetary Amount Integrity & Duplicate Document-Key/Amount Audit",
                        severity=sev16,
                        metric_name="monetary_amount_integrity_and_duplicates",
                        metric_value=mv16,
                        interpretation=("; ".join(interp16_parts) + ".")
                        + " Duplicate (vendor, document, amount) groups require 3-way-match review before payment;",
                        recommended_action=(
                            "Quarantine mixed-type amount strings (parse 'Freight Included in Commodity Cost'-style "
                            "sentinels into explicit flags), review duplicate document/amount groups for double "
                            "payment or double shipment, and treat negative amounts as credits/losses rather "
                            "than discarding rows silently."
                        ),
                        affected_columns=f16_cols,
                    )
                )

            # 17. Nigrini Benford first-digit audit on the resolved monetary
            #     column. Fires only above the n>=100 digit-test reliability
            #     guard and only on nonconformity (MAD > 0.015); honest
            #     silence otherwise.
            benford_digits = [
                d
                for d in (_benford_first_digit(abs(v)) for v in amount_vals)
                if d is not None
            ]
            if len(benford_digits) >= _BENFORD_MIN_N:
                mad, chi2, observed = _benford_mad_and_chi2(benford_digits)
                if mad > _BENFORD_MAD_NONCONFORMITY:
                    over = sorted(
                        (
                            (d, round(100.0 * (observed[d] - _BENFORD_FIRST_DIGIT_PROBS[d - 1]), 2))
                            for d in range(1, 10)
                        ),
                        key=lambda t: -abs(t[1]),
                    )[:3]
                    findings.append(
                        _make_finding(
                            finding_id="SC_FINDING_17_BENFORD_FIRST_DIGIT_AUDIT",
                            title=(
                                f"Benford First-Digit Nonconformity in `{amount_col}` (MAD {mad:.4f} > "
                                f"{_BENFORD_MAD_NONCONFORMITY})"
                            ),
                            severity="warning",
                            metric_name="benford_first_digit_audit",
                            metric_value={
                                "amount_column": amount_col,
                                "amount_resolution_basis": amount_basis,
                                "n_digits": len(benford_digits),
                                "benford_mad": mad,
                                "mad_nonconformity_threshold": _BENFORD_MAD_NONCONFORMITY,
                                "chi_square_statistic": chi2,
                                "observed_digit_shares_pct": {
                                    d: round(100.0 * observed[d], 2) for d in range(1, 10)
                                },
                                "benford_expected_shares_pct": {
                                    d: round(100.0 * _BENFORD_FIRST_DIGIT_PROBS[d - 1], 2) for d in range(1, 10)
                                },
                                "largest_deviations_pct": over,
                                "reliability_guard": f"n >= {_BENFORD_MIN_N} digit-test floor satisfied",
                            },
                            interpretation=(
                                f"First significant digits of `{amount_col}` "
                                f"({f'value-sniffed ({amount_basis})' if amount_basis == 'value_sniffed_distribution' else 'name-token matched'} "
                                f"column, n={len(benford_digits)}) deviate from Benford's Law with MAD {mad:.4f} "
                                f"(nonconformity above {_BENFORD_MAD_NONCONFORMITY}); largest deviations: "
                                + ", ".join(f"digit {d}: {dev:+.2f}pp" for d, dev in over)
                                + ". Fabricated, threshold-split, or repeated amounts leave digit-print anomalies."
                            ),
                            recommended_action=(
                                "Drill into the over-represented leading-digit bands for threshold splitting, "
                                "round-number, and duplicated-amount patterns; verify the amount column "
                                "semantic (it was resolved by value sniffing, not by name) before enforcement."
                            ),
                            affected_columns=[amount_col],
                        )
                    )

        if len(findings) < 2 and profile.columns:
            findings.append(
                _make_finding(
                    finding_id="SC_FINDING_00_SCHEMA_READINESS",
                    title="Supply Chain Node & Mass-Balance Invariant Profile",
                    severity="insight",
                    metric_name="profiled_column_count",
                    metric_value={"column_count": profile.column_count, "row_count": profile.row_count},
                    interpretation=f"Profiled {profile.column_count} supply chain schema columns across {profile.row_count} rows.",
                    recommended_action="Enforce node-level mass balance, UoM homogeneity, and asset GroupKFold isolation.",
                    affected_columns=[c.name for c in profile.columns[:5]],
                )
            )

        return findings

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return competition-proven supply chain & manufacturing insights prioritized by sub-domain."""
        insights = [ins.model_copy(deep=True) for ins in COMPETITION_INSIGHTS_LIBRARY]
        if sub_domain == "inventory_optimization_and_replenishment":
            insights.sort(key=lambda x: 0 if "ABC-XYZ" in x.source_competition_or_benchmark else 1)
        elif sub_domain == "manufacturing_quality_oee_and_predictive_maintenance":
            insights.sort(
                key=lambda x: 0
                if ("Bosch" in x.source_competition_or_benchmark or "NASA" in x.source_competition_or_benchmark)
                else 1
            )
        return insights

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return the step-by-step execution workflow for the detected sub-domain."""
        sub_cfg = SUB_DOMAINS.get(sub_domain, SUB_DOMAINS["inventory_optimization_and_replenishment"])
        return list(sub_cfg["workflow"])
