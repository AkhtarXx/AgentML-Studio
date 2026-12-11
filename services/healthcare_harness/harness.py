"""Healthcare, Clinical Outcomes, ICU Telemetry & Medical Claims Industry Data Analysis Harness."""

from __future__ import annotations

import math
import random
import re
from datetime import date, datetime
from typing import Any

import numpy as np

from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.gate_spec import is_age_column
from libs.harness_core.models import (
    AgentChecklistItem,
    AnalysisAngle,
    CompetitionInsight,
    CriticalityLevel,
    DatasetProfile,
    DomainFinding,
    FieldGuidance,
    GateCheckResult,
    IndustryType,
    QualityGate,
)
from services.healthcare_harness.playbooks import (
    get_sub_domain_playbook,
)

_NULL_STRINGS: frozenset[str] = frozenset({"", "n/a", "na", "null", "none", "nan", "-", "--", "nil"})

# Round 5 (P0-3 / real-data fixes): UCI/healthcare exports use '?' as their
# standard missing marker (diabetes-130 `weight` 96.9% '?', CKD `rbc` 38% '?'),
# and it is absent from every null vocabulary above. Sentinel-aware missingness
# scans use this extended set so '?'-heavy lab panels stop reporting 0.0% missing.
_MISSING_SENTINEL_STRINGS: frozenset[str] = _NULL_STRINGS | frozenset({"?", "missing", "unknown"})
_EXPLICIT_SENTINEL_MARKERS: frozenset[str] = frozenset({"?", "na", "none"})

# HIPAA age-band pattern ('[90-100)' style, as in UCI diabetes-130) and the
# defensive leading-number pattern for '?'-contaminated numeric strings
# ('60?' -> 60, '48' -> 48). Age cells that parse as neither number nor band
# ('?ty') make the Safe Harbor >89 aggregation UNCERTIFIABLE.
_AGE_BAND_RE: re.Pattern[str] = re.compile(
    r"^[\[(]\s*(\d+(?:\.\d+)?)\s*[-,]\s*(\d+(?:\.\d+)?)\s*[\])]\s*$"
)
_LEADING_NUM_RE: re.Pattern[str] = re.compile(r"^\s*[+-]?\d+(?:\.\d+)?")
# Lab-value vocabulary columns that are order/utilization COUNTS, not measured
# values ('num_lab_procedures'): never valid informative-missingness targets.
_LAB_COUNT_COL_RE: re.Pattern[str] = re.compile(r"(^|_)num_|_procedures|n_lab")
_BARE_ID_COL_RE: re.Pattern[str] = re.compile(
    r"(^|_)(contact\w*|phone\w*|tel|telephone|mobile|cell|ssn|social\w*|tax_?id|ref)(_|$)", re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Round 7 (P0.7 honesty + P1.6 temporal + P1.7 calibration & power):
# shared vocabularies for the free-text PHI caveat, the MIMIC/PhysioNet DUA
# schema warning, the 5-digit ZIP population-rule warning, temporal-column
# classification (full dates vs Safe-Harbor year-only), and the
# clinician-action proxy feature screen (Epic Sepsis Model / Kamran 2024).
# ---------------------------------------------------------------------------
# Free-text/notes columns: name tokens that mark narrative text, complemented
# by the profiler's long-string "text" dtype. A regex PHI screen can never
# certify free text (best LLM de-identification recall < 1.0), so these
# columns make the Safe Harbor claim explicitly NOT certified.
_FREE_TEXT_NAME_TOKENS: frozenset[str] = frozenset(
    {"note", "notes", "comment", "comments", "desc", "descr", "description", "text", "narrative", "memo"}
)
_FREETEXT_NOT_CERTIFIED_MSG: str = (
    "free text NOT certified — manual review required (45 CFR 164.514)"
)

# MIMIC / eICU credentialed-schema identifier family (PhysioNet DUA 1.5.0).
_MIMIC_CREDENTIALED_ID_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "hadm_id",
    "icustay_id",
    "patientunitstayid",
)
_MIMIC_SCHEMA_MIN_COEXIST: int = 2

# 5-digit ZIP (or ZIP+4) value shapes; the Safe Harbor 20,000-population
# ZIP-3 rule needs a census table this harness does not carry.
_ZIP5_VALUE_RE: re.Pattern[str] = re.compile(r"^\d{5}(-\d{4})?$")
_ZIP_NAME_TOKENS: frozenset[str] = frozenset({"zip", "zipcode", "postal", "postcode"})
_ZIP_EXCLUDE_NAME_TOKENS: frozenset[str] = frozenset({"id", "uid", "nbr", "number", "count", "no"})

# Temporal vocabulary: name tokens that mark a column as a candidate event
# time. Everything is then gated on ACTUAL value parsing, so duration/count
# columns named time_in_hospital or ICULOS never classify as timestamps.
_TEMPORAL_NAME_TOKENS: frozenset[str] = frozenset(
    {"date", "time", "timestamp", "datetime", "dt", "year", "charttime", "admittime", "dischtime"}
)
_TEMPORAL_DOB_COLUMNS: frozenset[str] = frozenset({"dob", "date_of_birth", "birth_date", "birthday"})
_YEAR_ONLY_RE: re.Pattern[str] = re.compile(r"^\s*(\d{4})\s*$")
_YEAR_MIN: int = 1850
_YEAR_MAX: int = 2100

# EHR system-change break (Nestor 2019): a level shift in column missingness
# across the time median signals a data-generating-regime change (e.g. the
# 2008 CareVue -> MetaVision migration). Thresholds are conventions: the
# missingness delta must be large AND both halves deep enough to be meaningful.
_EHR_BREAK_MIN_ROWS_PER_HALF: int = 8
_EHR_BREAK_MISSING_DELTA: float = 0.30

# Clinician-action proxy features (Epic Sepsis Model lesson, Wong 2021 /
# Kamran NEJM AI 2024): order/treatment-derived columns that encode the
# clinician's own suspicion when the target is sepsis/deterioration/mortality.
_PROXY_TARGET_SUBSTRINGS: tuple[str, ...] = ("sepsis", "deterior", "mortality", "death", "expire", "died")
_PROXY_TARGET_EXCLUDE_SUBSTRINGS: tuple[str, ...] = ("prob", "risk", "pred", "score")
_PROXY_PATTERN_LABELS: tuple[tuple[str, str], ...] = (
    ("antibiotic", "antibiotic"),
    ("culture", "culture"),
    ("lactate", "lactate"),
    ("vasopressor", "vasopressor"),
    ("iv_fluid", "iv_fluid"),
)
_PROXY_ORDER_GLOB: str = "*_order*"

# Calibration & power audit (P1.7): pure-python bootstrap AUROC CI and the
# events-per-variable (EPV) overfitting screen (Wynants 2020 / PROBAST).
_AUC_BOOTSTRAP_N_RESAMPLES: int = 200
_AUC_BOOTSTRAP_SEED: int = 20260101
_N_POS_RELIABLE_MIN: int = 20
_EPV_MIN: float = 10.0

# Wave 2 (R1 item 4): Van Calster 2019 / TRIPOD+AI calibration minimums -
# slope/intercept are validated estimates only at >=100 events AND >=100
# non-events, and flexible calibration curves need >=200/200 (the external-
# validation rules of thumb: Collins et al. 2016; Van Calster et al., BMC Med
# 2019;17:230). Below a floor the estimate still drives the small-n
# miscalibration screen (no loosening) but is reported descriptive-only with
# a named event-floor reason.
_CAL_SLOPE_EVENT_FLOOR: int = 100
_CAL_CURVE_EVENT_FLOOR: int = 200

# Wave 2 (R1 item 5): validation-side pmsampsize-style precision targets.
# Riley et al., Stat Med 2021;40(19):4230-4251 ("Minimum sample size for
# external validation of a clinical prediction model with a binary outcome")
# target a 95% CI width of <= 0.2 for the calibration slope and <= 0.1 for
# the c-statistic; their worked example required 9,835 participants
# (177 events), driven by the slope criterion.
_SLOPE_CI_WIDTH_TARGET: float = 0.20
_CSTAT_CI_WIDTH_TARGET: float = 0.10
_Z95: float = 1.959963984540054
_ID_NAME_TOKENS: frozenset[str] = frozenset({"id", "uid", "uuid", "guid", "key", "nbr", "no", "number", "count"})


class HealthcareHarness(BaseIndustryHarness):
    """Domain harness for Clinical Outcomes/Readmission, ICU Sepsis Telemetry, and Medical Claims."""

    industry: IndustryType = IndustryType.HEALTHCARE

    HEALTHCARE_KEYWORDS: dict[str, float] = {
        "patient": 0.24,
        "patient_id": 0.28,
        "subject_id": 0.28,
        "hadm_id": 0.28,
        "icustay_id": 0.28,
        "charttime": 0.24,
        "encounter": 0.22,
        "admission": 0.22,
        "discharge": 0.22,
        "readmission": 0.28,
        "icd10": 0.28,
        "icd_code": 0.28,
        "diagnosis": 0.24,
        "cpt_code": 0.28,
        "drg": 0.26,
        "drg_code": 0.26,
        "hcpcs": 0.26,
        "hcpcs_code": 0.26,
        "claim_id": 0.22,
        "provider_npi": 0.28,
        "npi": 0.24,
        "heart_rate": 0.26,
        "systolic_bp": 0.26,
        "diastolic_bp": 0.26,
        "sbp": 0.24,
        "dbp": 0.24,
        "spo2": 0.28,
        "o2sat": 0.28,
        "resp_rate": 0.24,
        "respiratory_rate": 0.24,
        "lactate": 0.26,
        "sofa": 0.28,
        "sepsis": 0.28,
        "sepsislabel": 0.30,
        "hospital_expire_flag": 0.28,
        "icu": 0.26,
        "length_of_stay": 0.24,
        "charlson": 0.28,
        "comorbidity": 0.26,
        "mortality": 0.26,
        "triage": 0.22,
        "mrn": 0.24,
        "wbc": 0.22,
        "creatinine": 0.22,
        "troponin": 0.24,
        "billed_amount": 0.18,
        "allowed_amount": 0.22,
        "iculos": 0.28,
        "admittime": 0.26,
        "dischtime": 0.26,
        "patientunitstayid": 0.28,
        "apache_iv_score": 0.28,
        "gcs_score": 0.26,
        "attending_npi": 0.28,
        "prescriber_npi": 0.28,
        "icd10_principal_dx": 0.28,
        "icd10_dx": 0.28,
        "ecog_status": 0.26,
        "tumor_stage": 0.26,
        "survival_months": 0.26,
        "rx_claim_id": 0.26,
        "ndc_code": 0.28,
        "daily_mme_dose": 0.28,
        "esi_triage_level": 0.28,
        "door_to_doc_min": 0.24,
        "lwbs_outcome": 0.24,
        "egfr_value": 0.28,
        "uacr_mg_g": 0.26,
        "hba1c_pct": 0.26,
        "esrd_outcome": 0.26,
        "asa_class": 0.26,
        "operative_duration_min": 0.24,
        "ssi_30d_outcome": 0.28,
        "intake_phq9_score": 0.28,
        "followup_phq9_score": 0.28,
        "gad7_score": 0.26,
        "accession_id": 0.24,
        "modality_ct_mri": 0.26,
        "ai_critical_prob": 0.24,
        "gestational_age_weeks": 0.26,
        "birth_weight_g": 0.24,
        "adl_score": 0.24,
        "fall_risk_score": 0.24,
        "potassium_mmol": 0.26,
        "hemolysis_index": 0.28,
        # UCI diabetes_130 / CMS De-SynPUF / MIMIC longitudinal EHR identifiers
        "patient_nbr": 0.28,
        "desynpuf_id": 0.28,
        "time_in_hospital": 0.24,
        # UCI heart_failure_clinical_records cardiology schema
        "ejection_fraction": 0.26,
        "death_event": 0.26,
        "anaemia": 0.22,
        "platelets": 0.22,
        # Kaggle stroke_prediction / UCI chronic_kidney_disease clinical risk factors
        "stroke": 0.28,
        "hypertension": 0.22,
        "heart_disease": 0.22,
        "glucose": 0.22,
        "hemoglobin": 0.22,
        "blood_urea": 0.22,
        "albumin": 0.20,
        "specific_gravity": 0.20,
        "blood_pressure": 0.22,
        # UCI breast_cancer_wisconsin_diagnostic cytology schema
        "radius_mean": 0.22,
        "texture_mean": 0.22,
        "perimeter_mean": 0.22,
        "smoothness": 0.20,
        "compactness": 0.20,
        "concavity": 0.22,
        "fractal_dimension": 0.22,
        "malignant": 0.26,
        "benign": 0.24,
        "tumor": 0.26,
        "biopsy": 0.24,
        # FDA FAERS adverse drug event pharmacovigilance schema
        "drug_name": 0.20,
        "adverse": 0.22,
        "indication": 0.20,
        "reaction": 0.18,
        "meddra": 0.22,
        # HHS/NHSN hospital capacity & utilization census schema
        "hospital": 0.20,
        "occupancy_rate": 0.20,
        "occupied_beds": 0.22,
        "licensed_beds": 0.22,
        "ed_visits": 0.24,
    }

    # Exact short column names from PhysioNet / MIMIC-IV (matched on exact token equality)
    EXACT_SHORT_CLINICAL_COLS: dict[str, float] = {
        "hr": 0.24,
        "map": 0.22,
        "temp": 0.20,
        "resp": 0.22,
        "dod": 0.22,
        "los": 0.22,
    }

    SUB_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
        "clinical_outcomes_and_readmission": (
            "readmission",
            "readmitted",
            "admission",
            "discharge",
            "length_of_stay",
            "los",
            "charlson",
            "comorbidity",
            "lace",
            "mortality",
            "hospital_expire_flag",
            "hadm_id",
            "encounter",
            "inpatient",
            "prior_admissions",
            "death",
            "death_event",
            "ejection_fraction",
            "stroke",
        ),
        "icu_telemetry_and_sepsis_deterioration": (
            "heart_rate",
            "systolic_bp",
            "diastolic_bp",
            "sbp",
            "dbp",
            "spo2",
            "o2sat",
            "resp_rate",
            "respiratory_rate",
            "temp_c",
            "lactate",
            "sofa",
            "news2",
            "sepsis",
            "sepsislabel",
            "icustay_id",
            "charttime",
            "icu",
            "wbc",
            "creatinine",
            "troponin",
            "shock_index",
            "map",
        ),
        "medical_claims_and_billing_integrity": (
            "claim_id",
            "claim",
            "cpt_code",
            "cpt",
            "hcpcs",
            "hcpcs_code",
            "drg",
            "drg_code",
            "ms_drg",
            "provider_npi",
            "npi",
            "billed_amount",
            "allowed_amount",
            "paid_amount",
            "upcoding",
            "unbundling",
            "payer",
            "copay",
        ),
    }

    # HIPAA Safe Harbor de-identification standard: 45 CFR 164.514(b)(2)(i) enumerates 18
    # identifier categories (A)-(R). Column-name patterns below cover all 18 categories;
    # category (R) ("any other unique identifying number/code") is handled by the separate
    # high-cardinality surrogate-id quarantine spec (bare `id`, biopsy_id, image_id, ...) so
    # per-row study keys are dropped as noise without false-firing the blocker gate.
    PHI_COLUMN_PATTERNS: tuple[str, ...] = (
        # (A) Names
        "patient_name",
        "full_name",
        "first_name",
        "last_name",
        "middle_name",
        "maiden_name",
        # (B) Geographic subdivisions smaller than a State
        "street_address",
        "home_address",
        "zip_code",
        "postal_code",
        "patient_city",
        "home_city",
        "birth_city",
        "residence_city",
        "county_name",
        "patient_county",
        "residence_county",
        "precinct",
        # (C) All date elements except year (dob); ages > 89 must be aggregated to 90+
        "dob",
        "dob_exact",
        "date_of_birth",
        # (D) Telephone numbers / (E) Fax numbers
        "phone_number",
        "phone",
        "telephone",
        "fax_number",
        "fax",
        # (F) Email addresses
        "patient_email",
        "email",
        # (G) Social Security numbers / (H) Medical record numbers
        "ssn",
        "social_security",
        "mrn",
        "medical_record_number",
        # (I) Health plan beneficiary numbers / (J) Account numbers
        "beneficiary_id",
        "beneficiary_number",
        "health_plan_beneficiary",
        "medicare_beneficiary_id",
        "subscriber_id",
        "member_id",
        "account_number",
        "account_no",
        "patient_account",
        # (K) Certificate / license numbers
        "license_number",
        "license_no",
        "driver_license",
        # (L) Vehicle identifiers and license plates
        "vehicle_id",
        "vin_number",
        "license_plate",
        "plate_number",
        # (M) Device identifiers and serial numbers
        "device_id",
        "device_serial",
        "serial_number",
        "imei_number",
        # (N) Web URLs / (O) IP addresses
        "url",
        "ip_address",
        "ip_addr",
        # (P) Biometric identifiers / (Q) Full-face photos and comparable images
        "biometric_id",
        "fingerprint_id",
        "voiceprint",
        "retinal_scan",
        "iris_scan",
        "patient_photo",
        "facial_image",
        "full_face_photo",
        "photo_id",
    )

    # Value-level PHI scan: unanchored regexes so embedded identifiers match, e.g.
    # "SSN: 123-45-6789" inside an innocently-named free-text column.
    PHI_VALUE_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
        (
            "ssn",
            re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
        ),
        (
            "phone",
            re.compile(r"(?<!\d)\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"),
        ),
        (
            "email",
            re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        ),
        (
            "ipv4",
            re.compile(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])"),
        ),
    )

    # 45 CFR 164.514(b)(2)(i)(C): ages over 89 must be aggregated into a single "90+"
    # category; a literal recorded age of 91+ proves the aggregation rule was not applied
    # (90 itself is the aggregate bucket value).
    SAFE_HARBOR_AGE_LIMIT: float = 90.0
    SAFE_HARBOR_CATEGORY_COUNT: int = 18

    LEAKAGE_COLUMN_PATTERNS: tuple[str, ...] = (
        "discharge_disposition",
        "discharge_status",
        "autopsy_flag",
        "autopsy",
        "death_date",
        "time_of_death",
        "morgue_transfer",
        "post_discharge",
        "cause_of_death",
    )

    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Compute affinity score in [0.0, 1.0] for Healthcare, Clinical & Medical Claims datasets."""
        col_names_lower = [c.name.lower() for c in profile.columns]
        joined_cols = " ".join(col_names_lower)
        dataset_name_lower = (profile.dataset_name or "").lower()
        search_corpus = f"{dataset_name_lower} {joined_cols}"

        score = 0.0
        for kw, weight in self.HEALTHCARE_KEYWORDS.items():
            for col in col_names_lower:
                if kw == col or kw in col:
                    score += weight
                    break
            else:
                if kw in dataset_name_lower:
                    score += weight * 0.65

        for short_col, weight in self.EXACT_SHORT_CLINICAL_COLS.items():
            if short_col in col_names_lower:
                score += weight

        # Structural clinical, PhysioNet/MIMIC & CMS claims pair bonuses
        has_patient = any(
            any(k in c for k in ("patient", "subject_id", "beneficiary", "mrn", "hadm_id", "icustay_id"))
            for c in col_names_lower
        )
        has_clinical = any(
            any(
                k in c
                for k in (
                    "diagnosis",
                    "icd",
                    "admission",
                    "readmission",
                    "encounter",
                    "mortality",
                    "hospital_expire_flag",
                    "length_of_stay",
                    "charlson",
                )
            )
            or c in ("los", "dod")
            for c in col_names_lower
        )
        if has_patient and has_clinical:
            score += 0.30

        vital_indicators = (
            "heart_rate",
            "systolic_bp",
            "diastolic_bp",
            "sbp",
            "dbp",
            "spo2",
            "o2sat",
            "resp_rate",
            "lactate",
            "sofa",
            "sepsis",
        )
        has_vitals = sum(
            1
            for v in vital_indicators
            if any(v in c for c in col_names_lower)
        ) + sum(1 for sc in ("hr", "map", "resp", "temp") if sc in col_names_lower)
        if has_vitals >= 2:
            score += 0.35

        has_claims = any(
            any(k in c for k in ("claim", "npi", "allowed_amount", "billed_amount")) for c in col_names_lower
        ) and any(any(k in c for k in ("cpt", "icd", "drg", "hcpcs")) for c in col_names_lower)
        if has_claims:
            score += 0.35

        # Cross-domain negative discrimination when no healthcare features exist
        non_healthcare_terms = (
            "gl_account",
            "je_id",
            "trial_balance",
            "fico",
            "days_past_due",
            "loan_id",
            "cart_id",
            "sku_id",
            "warehouse_id",
            "compa_ratio",
            "years_at_company",
            "monthly_income",
        )
        if any(t in search_corpus for t in non_healthcare_terms) and not (
            has_patient or has_vitals >= 2 or has_claims
        ):
            score *= 0.20

        return round(max(0.0, min(1.0, score)), 4)

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Classify into clinical_outcomes_and_readmission, icu_telemetry_and_sepsis_deterioration, or medical_claims_and_billing_integrity."""
        col_names_lower = [c.name.lower() for c in profile.columns]
        dataset_name_lower = (profile.dataset_name or "").lower()

        scores: dict[str, float] = {
            "clinical_outcomes_and_readmission": 0.0,
            "icu_telemetry_and_sepsis_deterioration": 0.0,
            "medical_claims_and_billing_integrity": 0.0,
        }

        for sub_domain, keywords in self.SUB_DOMAIN_KEYWORDS.items():
            for kw in keywords:
                for col in col_names_lower:
                    if kw == col or kw in col:
                        scores[sub_domain] += 1.5
                if kw in dataset_name_lower:
                    scores[sub_domain] += 1.0

        for short_vital in ("hr", "map", "resp", "temp"):
            if short_vital in col_names_lower:
                scores["icu_telemetry_and_sepsis_deterioration"] += 1.5

        # Boost ICU telemetry when vitals + sepsis/lactate/sofa/charttime appear
        if any(
            any(k in c for k in ("heart_rate", "spo2", "o2sat", "systolic_bp", "sbp")) or c == "hr"
            for c in col_names_lower
        ) and any(
            any(k in c for k in ("lactate", "sepsis", "sofa", "icu", "resp_rate", "charttime")) or c in ("resp", "map")
            for c in col_names_lower
        ):
            scores["icu_telemetry_and_sepsis_deterioration"] += 3.5

        # Boost Medical Claims when CPT/DRG/HCPCS + billed/allowed/claim/NPI appear
        if any(any(k in c for k in ("cpt", "hcpcs", "claim", "npi", "drg")) for c in col_names_lower) and any(
            any(k in c for k in ("billed", "allowed", "paid", "claim", "npi", "upcoding")) for c in col_names_lower
        ):
            scores["medical_claims_and_billing_integrity"] += 3.5

        # Boost Clinical Outcomes & Readmission when readmission / length_of_stay / charlson / hadm_id appear
        if any(
            any(k in c for k in ("readmission", "length_of_stay", "charlson", "lace", "hospital_expire_flag"))
            for c in col_names_lower
        ):
            scores["clinical_outcomes_and_readmission"] += 3.0

        best = max(scores, key=lambda k: scores[k])
        if scores[best] <= 0.0:
            return "clinical_outcomes_and_readmission"
        return best

    @classmethod
    def _value_level_phi_columns(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None = None,
    ) -> dict[str, set[str]]:
        """Scan profile sample values (and optional rows) for embedded PHI values.

        Returns a mapping of category (ssn / phone / email / ipv4) to the set of
        column names containing matching values. Unanchored regexes catch embedded
        identifiers such as 'SSN: 123-45-6789' inside free-text columns.
        """
        hits: dict[str, set[str]] = {}
        for col in profile.columns:
            for sv in col.sample_values:
                if isinstance(sv, str):
                    for cat, pattern in cls.PHI_VALUE_PATTERNS:
                        if pattern.search(sv):
                            hits.setdefault(cat, set()).add(col.name)
        if rows:
            for r in rows:
                for k, v in r.items():
                    if isinstance(v, str):
                        for cat, pattern in cls.PHI_VALUE_PATTERNS:
                            if pattern.search(v):
                                hits.setdefault(cat, set()).add(k)

        # Separator-less SSN (9 digits) / phone (10 digits) — only in identifier-ish
        # columns, since bare digit runs elsewhere are usually amounts or codes.
        for col in profile.columns:
            if not _BARE_ID_COL_RE.search(col.name):
                continue
            values = list(col.sample_values) + [r.get(col.name) for r in (rows or [])]
            for v in values:
                if isinstance(v, bool) or not isinstance(v, (str, int)):
                    continue
                digits = str(v).strip()
                if digits.isdigit() and len(digits) == 9:
                    hits.setdefault("ssn", set()).add(col.name)
                elif digits.isdigit() and (len(digits) == 10 or (len(digits) == 11 and digits[0] == "1")):
                    hits.setdefault("phone", set()).add(col.name)

        # IPv4 octet sanity: only keep genuine dotted-quad addresses (0-255 each),
        # so version-like or other dotted strings do not false-fire.
        quad_re = re.compile(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])")
        for col_name in list(hits.get("ipv4", set())):
            col_obj = profile.get_column(col_name)
            candidates: list[str] = [sv for sv in (col_obj.sample_values if col_obj else []) if isinstance(sv, str)]
            if rows:
                candidates += [str(r.get(col_name)) for r in rows if isinstance(r.get(col_name), str)]
            genuine = any(
                all(0 <= int(octet) <= 255 for octet in quad.split("."))
                for quad in quad_re.findall(" ".join(candidates))
            )
            if not genuine:
                hits["ipv4"].discard(col_name)
                if not hits["ipv4"]:
                    del hits["ipv4"]
        return hits

    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        """Match dataset columns into (what_is_critical, what_to_ignore) for healthcare analytics."""
        critical_specs: list[dict[str, Any]] = [
            {
                "field_pattern": r"(patient_id|patient_nbr|subject_id|beneficiary_id|desynpuf_id|encounter_id|hadm_id|admission_id|icustay_id)",
                "keywords": (
                    "patient_id",
                    "patient_nbr",
                    "subject_id",
                    "beneficiary_id",
                    "desynpuf_id",
                    "encounter_id",
                    "hadm_id",
                    "admission_id",
                    "icustay_id",
                ),
                "exact_matches": (),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Links multiple hospital admissions (hadm_id), ICU stays (icustay_id), and claims to the same underlying "
                    "patient (patient_id/subject_id); essential for longitudinal features and strict patient-level GroupKFold."
                ),
                "handling_instruction": (
                    "Use patient_id/subject_id as the group key in GroupKFold(groups=patient_id) and to aggregate prior admissions "
                    "(e.g., 6-month ED visit count, days since last discharge); NEVER pass raw ID integers as model features."
                ),
                "pitfalls": [
                    "Random row-level train/test splitting across encounters, leaking patient-specific chronic baselines into test folds",
                ],
            },
            {
                "field_pattern": r"(heart_rate|hr|systolic_bp|diastolic_bp|sbp|dbp|map|spo2|o2sat|resp_rate|resp|temp_c|temp|sofa|news2|shock_index)",
                "keywords": (
                    "heart_rate",
                    "systolic_bp",
                    "diastolic_bp",
                    "sbp",
                    "dbp",
                    "map",
                    "spo2",
                    "o2sat",
                    "resp_rate",
                    "respiratory_rate",
                    "temp_c",
                    "sofa",
                    "news2",
                    "shock_index",
                ),
                "exact_matches": ("hr", "resp", "temp"),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Bedside physiological vital signs and organ dysfunction scores govern hemodynamic stability, "
                    "Shock Index (HR / SBP), Mean Arterial Pressure (MAP), and Sepsis-3 acute deterioration trajectories."
                ),
                "handling_instruction": (
                    "Enforce physiological plausibility bounds first (0 < HR <= 300, 0 < SpO2/O2Sat <= 100, SBP > DBP > 0); "
                    "engineer rolling 6h/12h slopes, Shock Index (HR/SBP), and Pulse Pressure (SBP - DBP) using strictly causal windows."
                ),
                "pitfalls": [
                    "Retaining sensor drop-out zeros (e.g. HR=0 or SpO2=105) or using bi-directional spline interpolation across time",
                ],
            },
            {
                "field_pattern": r"(lactate|wbc|creatinine|bilirubin|platelets|troponin|glucose|hba1c|bun|blood_culture|lab_)",
                "keywords": (
                    "lactate",
                    "wbc",
                    "creatinine",
                    "bilirubin",
                    "platelets",
                    "troponin",
                    "glucose",
                    "hba1c",
                    "bun",
                    "blood_culture",
                    "lab_",
                ),
                "exact_matches": (),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Biomarker values and their ordering cadence reflect both physiological organ stress (e.g. lactate > 2.0 mmol/L) "
                    "and bedside clinician suspicion (informative missingness)."
                ),
                "handling_instruction": (
                    "Before any imputation, create binary `_is_ordered` flags, 6h order frequency counts, and "
                    "`hours_since_last_measurement` decay features; then apply causal carry-forward imputation."
                ),
                "pitfalls": [
                    "Global mean/median imputation on lab panels, which destroys the clinician-suspicion signal encoded in missingness",
                ],
            },
            {
                "field_pattern": r"(icd10|icd_code|diagnosis|primary_diag|cpt_code|hcpcs|hcpcs_code|drg|drg_code|ms_drg|charlson|elixhauser|comorbidity|lace_score)",
                "keywords": (
                    "icd10",
                    "icd_code",
                    "diagnosis",
                    "primary_diag",
                    "cpt_code",
                    "hcpcs",
                    "drg",
                    "ms_drg",
                    "charlson",
                    "elixhauser",
                    "comorbidity",
                    "lace",
                ),
                "exact_matches": (),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Standardized clinical coding defines case-mix severity, Charlson/Elixhauser comorbidity burden, "
                    "LACE readmission score, and procedure reimbursement tiers."
                ),
                "handling_instruction": (
                    "Roll up high-cardinality ICD-10 codes into hierarchical 3-character clinical chapters or validated "
                    "Charlson/Elixhauser comorbidity weights; audit CPT/DRG/HCPCS codes for upcoding and NCCI unbundling."
                ),
                "pitfalls": [
                    "One-hot encoding tens of thousands of raw 7-character ICD-10 codes without clinical hierarchy grouping",
                ],
            },
            {
                "field_pattern": r"(admission_date|admit_time|charttime|service_date|dos|length_of_stay|los_days|prior_admissions|days_since_last_discharge|time_in_hospital|survival_months)",
                "keywords": (
                    "admission_date",
                    "admit_time",
                    "charttime",
                    "service_date",
                    "dos",
                    "length_of_stay",
                    "los",
                    "prior_admissions",
                    "days_since_last",
                    "time_in_hospital",
                    "survival_months",
                ),
                "exact_matches": (),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Establishes clinical chronology (charttime/admission_date), Length of Stay (LOS), bounce-back recency, "
                    "and time-to-event survival horizons."
                ),
                "handling_instruction": (
                    "Verify admission_date <= discharge_date; compute days since previous discharge and prior 6-month ED visit count."
                ),
                "pitfalls": [
                    "Using final completed Length of Stay as a feature for early-admission (Day-1) clinical triage models",
                ],
            },
            {
                "field_pattern": r"(claim_id|provider_npi|npi|specialty|billed_amount|allowed_amount|paid_amount)",
                "keywords": (
                    "claim_id",
                    "provider_npi",
                    "npi",
                    "specialty",
                    "billed_amount",
                    "allowed_amount",
                    "paid_amount",
                ),
                "exact_matches": (),
                "criticality": CriticalityLevel.RECOMMENDED,
                "reason": (
                    "Core medical claims adjudication fields required for Paid <= Allowed <= Billed validation and "
                    "specialty peer-group upcoding/unbundling Z-score audits."
                ),
                "handling_instruction": (
                    "Assert 0 <= paid_amount <= allowed_amount <= billed_amount; group by (provider_npi, specialty) "
                    "to compute peer-normalized billing intensity Z-scores."
                ),
                "pitfalls": [
                    "Comparing provider billing distributions across mismatched medical specialties (e.g. Oncology vs Family Practice)",
                ],
            },
            {
                "field_pattern": r"(readmission_30d|is_readmitted|readmitted|mortality|hospital_expire_flag|in_hospital_mortality|sepsis_label|sepsislabel|claim_fraud|stroke|death_event|serious_outcome|esrd_outcome)",
                "keywords": (
                    "readmission",
                    "is_readmitted",
                    "readmitted",
                    "mortality",
                    "hospital_expire_flag",
                    "sepsis_label",
                    "sepsislabel",
                    "sepsis_flag",
                    "claim_fraud",
                    "stroke",
                    "death_event",
                    "serious_outcome",
                    "esrd_outcome",
                ),
                "exact_matches": (),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Primary clinical or program-integrity outcome target governing evaluation metrics (PR-AUC, AUROC, Brier calibration, Cox hazard)."
                ),
                "handling_instruction": (
                    "Account for class imbalance (PR-AUC + calibration curve) and competing risks (in-hospital death vs 30-day readmission)."
                ),
                "pitfalls": [
                    "Optimizing uncalibrated accuracy or ROC-AUC alone on low-prevalence sepsis or claims fraud targets",
                ],
            },
        ]

        ignore_specs: list[dict[str, Any]] = [
            {
                "field_pattern": (
                    r"(ssn|social_security|patient_name|first_name|last_name|full_name|dob|dob_exact|"
                    r"street_address|phone_number|beneficiary_id|account_number|license_number|vehicle_id|"
                    r"device_serial|url|ip_address|biometric|photo)"
                ),
                "keywords": self.PHI_COLUMN_PATTERNS,
                "exact_matches": (),
                "value_scan": True,
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": (
                    "HIPAA Safe Harbor 18-Identifier Protected Health Information (PHI) violation risk; direct "
                    "identifiers must never be ingested into analytical models or agent prompts."
                ),
                "handling_instruction": (
                    "Drop or replace with irreversible de-identified surrogate tokens immediately; convert exact "
                    "DOB into age (capped at 90+); columns carrying embedded SSN/phone/email/IP values in free "
                    "text must be redacted or removed as well."
                ),
                "pitfalls": [
                    "Exposing raw patient SSNs, full names, Medical Record Numbers (MRNs), or embedded "
                    "identifiers inside notes/address columns in modeling tables or LLM prompts",
                ],
            },
            {
                "field_pattern": r"(^id$|biopsy_id|image_id|slide_id|specimen_no|accession_no)",
                "keywords": ("biopsy_id", "image_id", "slide_id"),
                "exact_matches": ("id",),
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": (
                    "High-cardinality per-row surrogate identifiers (bare `id`, biopsy/image specimen keys) encode row "
                    "identity and cannot generalize across patients."
                ),
                "handling_instruction": (
                    "Use only for entity joins or deduplication; never feed raw digit-encoded ids as model features."
                ),
                "pitfalls": [
                    "Passing raw digit-encoded `id` values as numeric features, leaking row ordering into predictions",
                ],
            },
            {
                "field_pattern": r"(discharge_disposition|discharge_status|autopsy_flag|death_date|dod|time_of_death|morgue_transfer|post_discharge)",
                "keywords": self.LEAKAGE_COLUMN_PATTERNS,
                "exact_matches": ("dod",),
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": (
                    "Severe post-outcome target leakage: discharge_disposition ('Expired', 'Hospice'), death_date / dod, and "
                    "autopsy_flag directly encode the mortality or readmission endpoint after the clinical event."
                ),
                "handling_instruction": (
                    "Quarantine and drop from all predictive feature matrices; use only for retrospective ground-truth label verification."
                ),
                "pitfalls": [
                    "Leaving discharge_disposition or dod in an in-hospital mortality or readmission model, producing artificial 0.99+ AUROC",
                ],
            },
            {
                "field_pattern": r"(final_drg_post_audit|collections_agency_id|remittance_voucher_no|ehr_ui_theme|bed_barcode|hl7_msg_guid)",
                "keywords": (
                    "final_drg_post_audit",
                    "collections_agency",
                    "remittance_voucher",
                    "ehr_ui_theme",
                    "bed_barcode",
                    "hl7_msg_guid",
                    "print_job_id",
                ),
                "exact_matches": (),
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": (
                    "Post-adjudication administrative settlement artefacts and EHR hardware/UI telemetry carry noise or retrospective leakage."
                ),
                "handling_instruction": "Drop during schema preprocessing.",
                "pitfalls": ["Using post-audit DRG adjustments that were unavailable at the time of clinical care"],
            },
        ]

        what_is_critical: list[FieldGuidance] = []
        for spec in critical_specs:
            matched = [
                col.name
                for col in profile.columns
                if any(kw in col.name.lower() for kw in spec["keywords"])
                or col.name.lower() in spec["exact_matches"]
            ]
            what_is_critical.append(
                FieldGuidance(
                    field_pattern=spec["field_pattern"],
                    matched_columns=matched,
                    criticality=spec["criticality"],
                    reason=spec["reason"],
                    handling_instruction=spec["handling_instruction"],
                    pitfalls=spec["pitfalls"],
                )
            )

        # Round 5: protected demographic attributes (race/ethnicity joins
        # sex/gender) get column-aware fairness guidance — token-exact matching
        # only, so substrings like 'trace_id' can never collide with 'race'.
        protected_cols = self._protected_attribute_columns(profile)
        if protected_cols:
            what_is_critical.append(
                FieldGuidance(
                    field_pattern=r"(^|_)(race|ethnicity|sex|gender)($|_)",
                    matched_columns=protected_cols,
                    criticality=CriticalityLevel.RECOMMENDED,
                    reason=(
                        "Protected demographic attributes (race/ethnicity, sex/gender) drive documented outcome "
                        "disparities (e.g. race-based readmission gaps in diabetes-130-style cohorts) and must be "
                        "audited — but never fed directly into clinical scoring models."
                    ),
                    handling_instruction=(
                        "Exclude from the predictive feature matrix; retain in an off-model fairness audit frame and "
                        "report per-group outcome rates, the four-fifths (80%) disparate-impact ratio, and per-group "
                        "calibration (slope/ECE) before deployment."
                    ),
                    pitfalls=[
                        "Feeding protected attributes or close demographic proxies directly into automated clinical "
                        "decision models without a disparate-treatment/disparate-impact review.",
                    ],
                )
            )

        what_to_ignore: list[FieldGuidance] = []
        phi_value_matched = self._value_level_phi_columns(profile)
        for spec in ignore_specs:
            matched = [
                col.name
                for col in profile.columns
                if any(kw in col.name.lower() for kw in spec["keywords"])
                or col.name.lower() in spec["exact_matches"]
                or (
                    spec.get("value_scan")
                    and col.name in {c for cols in phi_value_matched.values() for c in cols}
                )
            ]
            what_to_ignore.append(
                FieldGuidance(
                    field_pattern=spec["field_pattern"],
                    matched_columns=matched,
                    criticality=spec["criticality"],
                    reason=spec["reason"],
                    handling_instruction=spec["handling_instruction"],
                    pitfalls=spec["pitfalls"],
                )
            )

        return what_is_critical, what_to_ignore

    def get_analysis_angles(
        self, profile: DatasetProfile, sub_domain: str
    ) -> list[AnalysisAngle]:
        """Return 6 prioritized high-impact clinical, ICU telemetry, and medical claims analysis angles."""
        angles: list[AnalysisAngle] = [
            AnalysisAngle(
                angle_id="physiological_deterioration_and_shock_index",
                title="Physiological Vital Sign Deterioration, Shock Index & SOFA/NEWS2 Trajectory",
                business_question=(
                    "Do hemodynamic ratios (Shock Index = HR / SBP, Mean Arterial Pressure, Pulse Pressure) and "
                    "rolling 6h/12h SOFA/NEWS2 deltas provide early warning of sepsis or ICU decompensation?"
                ),
                methodology=(
                    "Enforce biological bounds on vitals, then compute Shock Index (HR / SBP), Modified Shock Index (HR / MAP), "
                    "Pulse Pressure (SBP - DBP), and causal rolling slopes/volatility over 3h, 6h, and 12h lookback windows. "
                    "Track acute SOFA score increases (>= 2 points) across organ systems."
                ),
                statistical_or_domain_checks=[
                    "Biological Plausibility Filter: 0 < HR <= 300, 0 < SpO2 <= 100, SBP > DBP > 0",
                    "Hemodynamic Shock Threshold Test: Shock Index > 0.9 and MAP < 65 mmHg",
                    "Sepsis-3 Organ Dysfunction Criterion: rolling 24h delta_SOFA >= 2",
                    "Causal Imputation Check: zero lookahead interpolation across future vital measurements",
                ],
                key_metrics=[
                    "Shock Index (HR / SBP) & Mean Arterial Pressure (MAP mmHg)",
                    "Early Warning Median Lead Time (Hours before Onset)",
                    "PhysioNet Clinical Utility Score & PR-AUC",
                    "Rolling 6h Vital Sign Slope & Instability Index",
                ],
                priority=1 if sub_domain == "icu_telemetry_and_sepsis_deterioration" else 2,
            ),
            AnalysisAngle(
                angle_id="informative_missingness_and_lab_ordering_intensity",
                title="Informative Missingness & Clinician Lab-Ordering Suspicion Audit",
                business_question=(
                    "How strongly does the frequency and timing of selective lab orders (lactate, troponin, blood cultures, WBC) "
                    "predict acute clinical outcomes compared to raw imputed biomarker values?"
                ),
                methodology=(
                    "Quantify non-random missingness (MNAR) across laboratory panels by constructing binary `_is_ordered` indicators, "
                    "cumulative lab order counts in the last 6h/24h, and `hours_since_last_measurement` decay features prior to "
                    "causal forward-fill imputation."
                ),
                statistical_or_domain_checks=[
                    "Missingness-Outcome Mutual Information & Odds Ratio Test (Ordered vs Unordered Labs)",
                    "Lab Ordering Acceleration Check: 6h order rate vs 24h baseline order rate",
                    "Hyperlactatemia Progression Check: Initial Lactate > 2.0 mmol/L and 6h Lactate Clearance %",
                ],
                key_metrics=[
                    "Lab Order Frequency Lift (Odds Ratio for Outcome when Ordered)",
                    "Hours-Since-Last-Measurement Median & IQR",
                    "Lactate Clearance Rate (% per 6h)",
                    "Informative Missingness Feature Importance Share (%)",
                ],
                priority=1 if sub_domain == "icu_telemetry_and_sepsis_deterioration" else 2,
            ),
            AnalysisAngle(
                angle_id="readmission_risk_and_comorbidity_stratification",
                title="30-Day Readmission Risk (LACE / Charlson) & Prior-Utilization Velocity",
                business_question=(
                    "Which patient cohorts drive 30-day unplanned hospital readmissions, and how do LACE scores, "
                    "Charlson/Elixhauser comorbidity indices, and days-since-last-discharge interact?"
                ),
                methodology=(
                    "Compute the composite LACE score (Length of stay, Acuity of admission, Charlson comorbidity, ED visits in past 6 months) "
                    "and prior utilization velocity (`days_since_prev_discharge`, `admissions_last_12m`). Evaluate discrimination and "
                    "Brier calibration under strict `GroupKFold(groups=patient_id)`."
                ),
                statistical_or_domain_checks=[
                    "Patient-Level GroupKFold Leakage Verification (0 shared patient_ids between train and test)",
                    "LACE Score >= 10 High-Risk Stratification & Calibration Slope/Intercept + Brier Reliability Test",
                    "Bounce-Back Recency Decay Analysis (7-day, 14-day, and 30-day readmission hazard)",
                ],
                key_metrics=[
                    "30-Day Unplanned Readmission Rate (%) & RSRR",
                    "LACE Score & Charlson Comorbidity Index (CCI)",
                    "Out-of-Fold Patient-Grouped AUROC, PR-AUC & Brier Score",
                    "Top-Decile Readmission Capture Lift",
                ],
                priority=1 if sub_domain == "clinical_outcomes_and_readmission" else 2,
            ),
            AnalysisAngle(
                angle_id="survival_analysis_and_competing_risks",
                title="Kaplan-Meier / Cox Proportional Hazards Survival & Competing-Risk Analysis",
                business_question=(
                    "How do time-to-readmission or time-to-mortality hazards evolve over follow-up when accounting for "
                    "right-censored patients and competing mortality risks?"
                ),
                methodology=(
                    "Estimate non-parametric Kaplan-Meier survival curves and semi-parametric Cox Proportional Hazards "
                    "(or Fine-Gray subdistribution hazard models treating post-discharge death as a competing risk for readmission). "
                    "Test proportional hazards assumptions via Schoenfeld residuals."
                ),
                statistical_or_domain_checks=[
                    "Log-Rank Test across Comorbidity & Acuity Strata",
                    "Schoenfeld Residuals Proportional Hazards Assumption Test",
                    "Fine-Gray Competing-Risk Cumulative Incidence Function (Mortality vs Readmission)",
                    "Harrell's Concordance Index (C-Index) on Right-Censored Follow-Up",
                ],
                key_metrics=[
                    "Harrell's C-Index (Concordance)",
                    "Hazard Ratios (HR with 95% CI) for Key Clinical Drivers",
                    "30-Day / 90-Day Cumulative Incidence Function (%)",
                    "Right-Censoring Rate (%)",
                ],
                priority=2 if sub_domain == "clinical_outcomes_and_readmission" else 3,
            ),
            AnalysisAngle(
                angle_id="claims_upcoding_unbundling_and_drg_creep",
                title="Medical Claims Upcoding, NCCI Unbundling & DRG Creep Anomaly Detection",
                business_question=(
                    "Are specific rendering providers or facilities systematically upcoding E&M visits (99215/99291), "
                    "unbundling NCCI procedure panels, or billing impossible daily service hours (>24h/day)?"
                ),
                methodology=(
                    "Benchmark each provider_npi against specialty and geographic peers using Z-scores on high-complexity "
                    "CPT/MS-DRG share and average allowed amount per beneficiary. Screen same-day (patient_id, provider_npi, service_date) "
                    "claims for NCCI unbundling, Allowed > Billed violations, and daily RVU time exceeding 24 hours."
                ),
                statistical_or_domain_checks=[
                    "Claims Financial Ceiling Check: 0 <= Paid_Amount <= Allowed_Amount <= Billed_Amount",
                    "Specialty-Normalized Upcoding Z-Score Test (|Z| > 3.0 on top-tier CPT/DRG codes)",
                    "Same-Day NCCI Unbundling & Split-Claim Duplicate Pair Detection",
                    "Provider Daily Timed-Procedure Capacity Check (sum of daily CPT hours <= 24h)",
                ],
                key_metrics=[
                    "Specialty Peer-Group Upcoding Z-Score",
                    "Suspected Unbundling & Overpayment Exposure ($)",
                    "Provider Impossible-Day (>24h Billed) Count",
                    "Allowed-to-Billed & Paid-to-Allowed Ratio",
                ],
                priority=1 if sub_domain == "medical_claims_and_billing_integrity" else 3,
            ),
            AnalysisAngle(
                angle_id="hipaa_deidentification_and_clinical_leakage_audit",
                title="HIPAA Safe Harbor PHI Audit & Post-Discharge Target Leakage Verification",
                business_question=(
                    "Is the dataset free of unmasked HIPAA Safe Harbor 18-identifier PHI and retrospective "
                    "post-discharge/post-mortality target leakage?"
                ),
                methodology=(
                    "Scan all column schemas and sample cell payloads for direct PHI (SSN patterns, patient names, exact DOBs, MRNs) "
                    "and post-outcome leakage attributes (`discharge_disposition`, `death_date`, `dod`, `autopsy_flag`). Verify demographic "
                    "subgroup calibration and k-anonymity."
                ),
                statistical_or_domain_checks=[
                    "HIPAA 18-Identifier Regex & Schema Scan (SSN, MRN, Name, Address, Exact DOB > 89 yrs)",
                    "Post-Outcome Feature-Target Leakage Screen (Single-feature AUROC > 0.95 check)",
                    "Demographic Subgroup Calibration & Equal Opportunity TPR Parity Check",
                ],
                key_metrics=[
                    "Unmasked PHI Column / Cell Count (Target: 0)",
                    "Quarantined Post-Outcome Leakage Feature Count",
                    "Subgroup Calibration Slope & ECE (Expected Calibration Error)",
                ],
                priority=1,
            ),
        ]
        return sorted(angles, key=lambda a: a.priority)

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return the 11 mandatory healthcare quality gates.

        Six core blocker/integrity gates, the three typed promotion gates
        (right-censoring survival mandate, rare-outcome class-imbalance metric
        mandate, and outcome calibration metric mandate) that were promoted
        from findings in Round 3 per the SOTA_ROADMAP / research R2, plus the
        two Round 7 gates: the temporal validation mandate (P1.6) and the
        clinician-action proxy feature screen (L09 F1-F2, Epic/Kamran).
        """
        return [
            QualityGate(
                gate_id="hipaa_phi_unmasked_identifier",
                name="HIPAA Safe Harbor Unmasked PHI Blocker Gate",
                severity="blocker",
                check_description=(
                    "Blocks analysis if unmasked Protected Health Information (PHI) is present: screens all 18 "
                    "Safe Harbor identifier categories (45 CFR 164.514(b)(2)(i)(A)-(R)) - names, geography "
                    "smaller than state, non-year date elements, unaggregated ages >89, phone/fax, email, SSN, "
                    "MRN, health-plan beneficiary/account numbers, certificate/license, vehicle, device "
                    "serials, URLs, IPs, biometrics, photos - plus value-level SSN/phone/email/IPv4 regex "
                    "scans of string cells (embedded values like 'SSN: 123-45-6789' are caught). The age>89 "
                    "screen parses numeric strings ('90'), HIPAA bands ('[90-100)' - Safe Harbor applies to "
                    "banded ages too) and '?'-contaminated cells ('60?'); a non-null unparseable age value "
                    "('?ty') makes the gate FAIL LOUD because the aggregation rule cannot be certified. "
                    "Honesty limits (Round 7, P0.7): free-text/notes columns (name tokens note/comment/desc/"
                    "text or long-string dtype) are reported as NOT certified - regex screens cannot clear "
                    "narrative text, so manual review is required (45 CFR 164.514) - and 5-digit ZIP values "
                    "are warned because the 20,000-population ZIP-3 rule is unimplemented in this harness."
                ),
                validation_logic=(
                    "No columns match the 18 Safe Harbor identifier patterns, no sample cells match "
                    "SSN/phone/email/IPv4 value patterns, no unaggregated age >89 is present (ages must "
                    "parse as numbers or bands; an unparseable age column fails the gate - never skipped), "
                    "and any free-text/notes column leaves the Safe Harbor claim explicitly NOT certified"
                ),
                remediation=(
                    "De-identify per HIPAA Safe Harbor (45 CFR 164.514): drop or cryptographic-hash direct "
                    "identifiers, reduce non-year date elements, and aggregate all ages over 89 into a "
                    "single 90+ category. Alternatives: expert determination (164.514(b)(1)) or a Limited "
                    "Data Set excluding the 16 direct identifiers under a Data Use Agreement (164.514(e))."
                ),
            ),
            QualityGate(
                gate_id="discharge_post_outcome_leakage",
                name="Discharge Disposition & Post-Outcome Target Leakage Blocker Gate",
                severity="blocker",
                check_description=(
                    "Detects retrospective post-outcome columns (discharge_disposition, death_date, dod, autopsy_flag, "
                    "morgue_transfer, post_discharge_code) that directly leak in-hospital mortality or readmission."
                ),
                validation_logic="Feature set excludes discharge_disposition, death_date, dod, autopsy_flag, and post-outcome billing codes",
                remediation=(
                    "Drop all post-discharge and post-mortality columns from the feature matrix before training or evaluating clinical models."
                ),
            ),
            QualityGate(
                gate_id="physiological_vital_sign_impossibility",
                name="Physiological Vital Sign Plausibility Blocker Gate",
                severity="blocker",
                check_description=(
                    "Flags biologically impossible vital sign measurements (heart_rate/HR <= 0 or > 300, spo2/O2Sat > 100 or <= 0, "
                    "systolic_bp/SBP <= diastolic_bp/DBP or <= 0, temp_c/Temp < 20 or > 46, resp_rate/Resp <= 0 or > 120)."
                ),
                validation_logic="0 < HR <= 300, 0 < SpO2 <= 100, SBP > DBP > 0, 20 <= Temp_C <= 46, 0 < Resp_Rate <= 120",
                remediation=(
                    "Treat out-of-bounds vital sign readings as sensor detachment/artefact nulls and impute via causal carry-forward."
                ),
            ),
            QualityGate(
                gate_id="patient_level_group_kfold_enforcement",
                name="Patient-Level Longitudinal GroupKFold Split Gate",
                severity="warning",
                check_description=(
                    "Checks whether patients have multiple encounters/rows (`patient_id`/`subject_id` repeats) and enforces "
                    "`GroupKFold(groups=patient_id)` to prevent same-patient data leakage across train/test splits."
                ),
                validation_logic="If count(distinct patient_id) < row_count, cross-validation MUST partition by patient_id",
                remediation=(
                    "Switch from random K-Fold to GroupKFold(groups=patient_id) or StratifiedGroupKFold so all encounters "
                    "for a patient stay in the same fold."
                ),
            ),
            QualityGate(
                gate_id="informative_missingness_lab_orders",
                name="Clinical Lab Order Informative Missingness Gate",
                severity="info",
                check_description=(
                    "Detects missingness in clinical laboratory columns (lactate, troponin, wbc, creatinine, blood_culture) "
                    "where the decision to order a lab test is an informative proxy for clinician suspicion."
                ),
                validation_logic=(
                    "If a lab-value column carries missing cells (null, 'NA'/'None', or the UCI '?' sentinel), "
                    "preserve binary _is_ordered and hours_since_last_lab features"
                ),
                remediation=(
                    "Do not drop or naively mean-impute missing labs; add binary `_is_ordered` and order-frequency features first."
                ),
            ),
            QualityGate(
                gate_id="claims_upcoding_or_allowed_exceeds_billed",
                name="Medical Claims Adjudication & Upcoding Integrity Gate",
                severity="warning",
                check_description=(
                    "Checks medical claims for independently verifiable financial ceiling violations "
                    "(allowed_amount > billed_amount, paid_amount > allowed_amount, negative charges). "
                    "Pre-labeled upcoding/unbundling flag columns are reported as UNVERIFIED vendor labels: "
                    "upcoding detection itself is delegated to the (provider_npi, specialty) peer-group "
                    "Z-score and same-day unbundling cluster audits, never to parroting the label column."
                ),
                validation_logic="0 <= paid_amount <= allowed_amount <= billed_amount; pre-labeled flag columns are annotations to verify, not evidence",
                remediation=(
                    "Quarantine claims where allowed or paid amounts exceed billed charges; audit high "
                    "|Z|-score providers against same-specialty peers and same-day (patient, provider, date) "
                    "claim clusters for NCCI unbundling instead of trusting pre-labeled flags."
                ),
            ),
            QualityGate(
                gate_id="survival_right_censoring_analysis_mandate",
                name="Right-Censoring Survival-Analysis Mandate Gate",
                severity="warning",
                check_description=(
                    "Detects right-censored records - ongoing or lost-to-follow-up stays whose future "
                    "events are unobserved at the data cut - via three semantic signals: explicit censor "
                    "flag columns, (survival/follow-up time + 0/1 event indicator) pairs where event=0 "
                    "rows are censored, and ongoing-stay date logic (admission present while discharge "
                    "is missing at the data-cut reference)."
                ),
                validation_logic="No censored records: no censor flag = 1 rows, no event/time pairs with unobserved events, and no open admission-without-discharge rows",
                remediation=(
                    "Analyze time-to-event with Kaplan-Meier / Cox proportional hazards (Fine-Gray "
                    "competing risks when post-discharge death competes with readmission); never label "
                    "ongoing censored stays as non-events in a binary classifier."
                ),
            ),
            QualityGate(
                gate_id="class_imbalance_metric_mandate",
                name="Rare-Outcome Class-Imbalance Metric Mandate Gate",
                severity="warning",
                check_description=(
                    "Detects severe class imbalance from ACTUAL target value counts (semantic, not "
                    "column-name triggers): any complete 0/1-valued column with n >= 8 rows whose "
                    "minority class share is <= 10% makes plain accuracy and ROC-AUC optimistically "
                    "misleading at real clinical prevalence."
                ),
                validation_logic="All complete binary outcome columns (n >= 8) have minority class share > 10%",
                remediation=(
                    "Evaluate with PR-AUC / average precision and Brier-calibrated probabilities under "
                    "patient-grouped CV; use stratified or focal-loss sampling. Never report unbalanced "
                    "accuracy or ROC-AUC alone for a rare-event target."
                ),
            ),
            QualityGate(
                gate_id="outcome_calibration_metric_mandate",
                name="Outcome Calibration Metric Mandate Gate (calibration mandate — Van Calster 2019; TRIPOD+AI is a reporting checklist, not this gate)",
                severity="warning",
                check_description=(
                    "When a risk-score/probability column meets a binary outcome (>= 3 events on each "
                    "side, n >= 8), computes the Brier score, 10-bin Expected Calibration Error, the "
                    "calibration slope/intercept (with its observed-information SE) via a Newton-Raphson "
                    "logistic fit of the outcome on logit(p) (separation-guarded; ECE auto-fail applies "
                    "at n >= 40), the explicit O/E (observed/expected) ratio with a 95% CI, and a "
                    "decile-anchored flexible calibration curve with pointwise Wilson CIs, and mandates "
                    "full calibration reporting. Van Calster 2019 / TRIPOD+AI event floors are enforced: "
                    "slope/intercept are validated estimates only at >= 100 events AND >= 100 "
                    "non-events (below the floor they are reported descriptive-only with a named "
                    "event-floor reason), and the flexible curve is suppressed below >= 200/200. Round "
                    "7 (P1.7) adds the power audit: a pure-python bootstrap AUROC with a 95% CI (200 "
                    "resamples), an n_pos<20 reliability flag (no CI method is safe with few positives, "
                    "especially near AUC=1), and the events-per-variable (EPV) overfitting screen "
                    "n_events / n_predictors < 10 (Wynants 2020 living review / PROBAST: low EPV was a "
                    "leading risk-of-bias driver). Wave 2 (R1 item 5) adds the validation-side "
                    "pmsampsize-style CI-width audit: the expected 95% CI width of the calibration "
                    "slope and c-statistic at the observed n and event count, flagged per named "
                    "criterion (slope precision, c-statistic precision) as unusable below the Riley "
                    "Stat Med 2021 targets (width <= 0.2 slope, <= 0.1 c-statistic; worked example: "
                    "9,835 participants / 177 events)."
                ),
                validation_logic=(
                    "Brier score <= 1.5x the prevalence-only baseline, ECE <= 0.10 (n >= 40), calibration "
                    "slope within 0.5 of the ideal 1.0, O/E ratio 95% CI covering 1, and (when a "
                    "probability column meets a binary outcome) events per variable >= 10; expected "
                    "validation CI widths within the Riley 2021 targets for the calibration slope and "
                    "c-statistic"
                ),
                remediation=(
                    "Report calibration-in-the-large intercept (target 0), calibration slope (target 1) "
                    "with its SE, the O/E ratio with a 95% CI, a flexible calibration curve, and Brier "
                    "score; recalibrate with isotonic/Platt scaling. Respect the event floors "
                    "(slope/intercept validated only at >= 100 events AND >= 100 non-events; flexible "
                    "curves at >= 200/200). Do NOT use the Hosmer-Lemeshow test (uninformative, low "
                    "power; Van Calster 2019) and never judge clinical usefulness from AUROC alone "
                    "(Epic Sepsis Model: AUROC 0.63, 67% of sepsis missed, alerts on 18% of "
                    "hospitalizations - Wong, JAMA IM 2021). For underpowered models (EPV < 10, n_pos < "
                    "20, or a flagged unusable-precision criterion), shrink predictors (penalization), "
                    "reduce the predictor count, enlarge the validation cohort, or present the estimate "
                    "as preliminary with its CI - never a bare point estimate."
                ),
            ),
            QualityGate(
                gate_id="temporal_validation_mandate",
                name="Temporal Validation Mandate Gate (chronological split + calibration-over-time)",
                severity="warning",
                check_description=(
                    "Detects timestamp columns (admission/discharge/charttime/service/census/visit dates "
                    "or any temporal tag, gated on ACTUAL value parsing so duration/count columns like "
                    "time_in_hospital never misclassify). Month-or-finer dates mandate a chronological "
                    "(time-ordered) split plus calibration-over-time reporting; Safe-Harbor year-only "
                    "dates cannot support either, so the gate labels the dataset as carrying "
                    "'no temporal validity evidence' instead of passing. A level shift in column "
                    "missingness across the time median additionally reports an EHR-system-change break "
                    "(Nestor 2019: models decayed across the 2008 CareVue->MetaVision migration)."
                ),
                validation_logic=(
                    "Full timestamps present -> chronological (train-earlier/test-later) split and "
                    "calibration-over-time are required; year-only dates -> the dataset is labeled "
                    "'no temporal validity evidence' (the gate does not pass)"
                ),
                remediation=(
                    "Split chronologically (train on earlier periods, test on later ones) and report "
                    "calibration-over-time (Brier and calibration slope per time slice) - calibration "
                    "drifts before AUROC does. When the data is Safe-Harbor year-only, label results as "
                    "carrying no temporal validity evidence and obtain dates under a Limited Data Set/DUA "
                    "before making stability claims. On an EHR system change, validate leave-site-out / "
                    "leave-era-out and aggregate raw features into concept-level clinical features "
                    "(Nestor et al., MLHC 2019)."
                ),
            ),
            QualityGate(
                gate_id="clinician_action_proxy_feature",
                name="Clinician-Action Proxy Feature Gate (order/treatment leakage on sepsis, deterioration & mortality targets)",
                severity="warning",
                check_description=(
                    "Detects clinician-action proxy features - order/treatment-derived columns matching "
                    "*_order*, antibiotic*, culture*, lactate*, vasopressor*, or iv_fluid* - when the "
                    "target is sepsis/deterioration/mortality-like. Sepsis-3 onset is itself defined from "
                    "culture + antibiotic orders, so order features leak by construction: the Epic Sepsis "
                    "Model read the clinician's suspicion and its external AUROC was 0.63 vs 0.76-0.83 "
                    "claimed (Wong, JAMA IM 2021), dropping further when scored before treatment "
                    "indicators (Kamran, NEJM AI 2024)."
                ),
                validation_logic=(
                    "No *_order*/antibiotic*/culture*/lactate*/vasopressor*/iv_fluid* columns accompany a "
                    "sepsis/deterioration/mortality-like target"
                ),
                remediation=(
                    "Re-score before the first order: evaluate the model using only data available prior "
                    "to the first clinician order (pre-onset/pre-recognition scoring windows), and exclude "
                    "order-derived features from real-time alerting evaluation (Kamran et al., NEJM AI "
                    "2024: ESM performance drops once post-recognition scores are excluded). Report both "
                    "encounter-level and horizon-level metrics with the scoring window stated."
                ),
            ),
        ]

    # ------------------------------------------------------------------
    # Shared semantic detectors backing the typed promotion gates (H2) and the
    # clinical-utility screening finding (H3). Detection is value/role based,
    # not literal column-name triggered.
    # ------------------------------------------------------------------

    _CENSOR_FLAG_EXACTS: tuple[str, ...] = (
        "censored_flag",
        "censoring_flag",
        "censor_flag",
        "censoring_indicator",
    )
    _EVENT_COL_EXACTS: tuple[str, ...] = ("event_flag", "death_event", "vital_status", "status")
    _EVENT_COL_SUBSTRINGS: tuple[str, ...] = ("event", "expire")
    _TIME_COL_EXACTS: tuple[str, ...] = (
        "time",
        "survival_months",
        "survival_days",
        "survival_time",
        "survival_weeks",
        "followup_months",
        "followup_days",
        "followup_time",
        "follow_up_days",
        "followup_duration",
        "time_to_event",
        "time_to_event_days",
    )
    _TIME_COL_SUBSTRINGS: tuple[str, ...] = ("survival", "time_to_event", "followup")
    _ADMISSION_COL_EXACTS: tuple[str, ...] = (
        "admission_date",
        "admit_date",
        "admit_time",
        "admission_time",
        "admittime",
        "admitted_on",
    )
    _DISCHARGE_COL_EXACTS: tuple[str, ...] = (
        "discharge_date",
        "discharge_time",
        "dischtime",
        "discharged_on",
        "discharge_dt",
    )

    # ------------------------------------------------------------------
    # Round 5 shared detectors (real-data fixes):
    #   - _coerce_numeric_string: defensive numeric coercion for '?'-contaminated
    #     cells (consumes the core harness's coerce_numeric_values helper when
    #     the concurrently-shipping core-agent-r5 has landed; hasattr-guarded,
    #     never blocking).
    #   - _parse_age_cell / _scan_safe_harbor_ages: FAIL-LOUD Safe Harbor >89
    #     screen that survives string ages ('48'), bands ('[90-100)') and
    #     garbage ('?ty', '60?').
    #   - _sentinel_missing_rates: '?'/'NA'/'None' missing-marker scan.
    #   - _multiclass_target_columns: string / 3-class outcome detection.
    #   - _protected_attribute_columns / _four_fifths_disparity: race/ethnicity
    #     + sex/gender fairness machinery (four-fifths guidance).
    # ------------------------------------------------------------------

    _CORE_COERCE_NUMERIC: Any = None  # lazily resolved from libs.harness_core

    @classmethod
    def _coerce_numeric_string(cls, raw: str) -> float | None:
        """Coerce a numeric-looking string to float, tolerating '?' contamination.

        Order: the core profiler's ``coerce_numeric_values`` (P0-3 helper, consumed
        when the concurrently-shipped core-agent-r5 has landed; list-in API), then a
        plain float parse, then leading-digit extraction ('60?' -> 60, '90+' -> 90).
        Returns None for values with no numeric prefix ('?ty', '?').
        """
        if cls._CORE_COERCE_NUMERIC is None:
            try:  # core-agent-r5 helper; consume when present, never block
                from libs.harness_core.profiler import coerce_numeric_values as _core_coerce

                cls._CORE_COERCE_NUMERIC = _core_coerce
            except Exception:  # pragma: no cover - core not landed yet
                cls._CORE_COERCE_NUMERIC = False
        core_fn = cls._CORE_COERCE_NUMERIC or None
        if callable(core_fn):
            try:
                coerced_list, _unparsable_count = core_fn([raw])
            except Exception:
                coerced_list = []
            if coerced_list:
                fv = float(coerced_list[0])
                return None if (math.isnan(fv) or math.isinf(fv)) else fv
            # core parser reports the cell unparsable -> fall through to the
            # local defensive leading-digit extraction below.
        s = raw.strip()
        if not s or s.lower() in _NULL_STRINGS:
            return None
        try:
            fv = float(s)
            return None if (math.isnan(fv) or math.isinf(fv)) else fv
        except ValueError:
            pass
        m = _LEADING_NUM_RE.match(s)
        if m:
            try:
                fv = float(m.group(0))
                return None if (math.isnan(fv) or math.isinf(fv)) else fv
            except ValueError:
                return None
        return None

    @classmethod
    def _parse_age_cell(cls, raw: Any) -> dict[str, Any]:
        """Parse one age cell into {"kind": ..., "value": ..., "lo": ..., "hi": ...}.

        kinds: "null" (empty/missing), "numeric" (incl. defensively coerced
        numeric-looking strings), "band" (HIPAA-style '[90-100)' ranges), or
        "unparseable" (non-null values that carry no age information at all,
        e.g. '?ty' or a bare '?').
        """
        if raw is None or (isinstance(raw, str) and raw.strip().lower() in _NULL_STRINGS):
            return {"kind": "null", "value": None}
        if isinstance(raw, bool):
            return {"kind": "unparseable", "value": None}
        if isinstance(raw, (int, float)):
            fv = float(raw)
            if math.isnan(fv) or math.isinf(fv):
                return {"kind": "null", "value": None}
            return {"kind": "numeric", "value": fv}
        if isinstance(raw, str):
            s = raw.strip()
            if not s or s.lower() in _NULL_STRINGS:
                return {"kind": "null", "value": None}
            m = _AGE_BAND_RE.match(s)
            if m:
                return {"kind": "band", "value": None, "lo": float(m.group(1)), "hi": float(m.group(2))}
            fv = cls._coerce_numeric_string(s)
            if fv is not None:
                return {"kind": "numeric", "value": fv}
            return {"kind": "unparseable", "value": None}
        return {"kind": "unparseable", "value": None}

    @classmethod
    def _scan_safe_harbor_ages(cls, rows: list[dict[str, Any]], age_col: str) -> dict[str, Any]:
        """FAIL-LOUD Safe Harbor age>89 scan over one age column.

        Returns counts/examples for three hazards:
          - numeric_over_limit: literal ages > 90 (Safe Harbor aggregate is 90+,
            so 91+ proves aggregation was not applied; 90 itself is the bucket),
          - band_over_limit: HIPAA-banded ages whose band contains >89 members
            (lo >= 90 or hi > 90, e.g. '[90-100)') - banding evades a
            float-only screen while still encoding >89 information,
          - unparseable: non-null cells that cannot be certified at all
            ('?ty', '?') - each could hide a >89 age, so the gate must FAIL,
            never silently skip.
        Policy note: the core fail-loud contract (coerce_numeric_values doc)
        sets a MAJORITY-unparseable floor for generic gates; this Safe Harbor
        compliance screen is deliberately stricter - ANY unparseable age makes
        the >89 aggregation uncertifiable, because a single unreadable cell can
        hide the very >89 value the rule exists to catch (real CKD: 9/400 '?'
        ages + one 90-year-old previously produced zero gate failures).
        """
        numeric_over: list[tuple[int, float]] = []
        band_over: list[tuple[int, float, float, str]] = []
        unparseable: list[tuple[int, str]] = []
        kinds: dict[str, int] = {"numeric": 0, "band": 0, "null": 0, "unparseable": 0}
        for idx, r in enumerate(rows):
            parsed = cls._parse_age_cell(r.get(age_col))
            kinds[parsed["kind"]] += 1
            if parsed["kind"] == "numeric" and parsed["value"] is not None:
                if parsed["value"] > cls.SAFE_HARBOR_AGE_LIMIT:
                    numeric_over.append((idx, parsed["value"]))
            elif parsed["kind"] == "band":
                lo, hi = parsed["lo"], parsed["hi"]
                if lo >= cls.SAFE_HARBOR_AGE_LIMIT or hi > cls.SAFE_HARBOR_AGE_LIMIT:
                    band_over.append((idx, lo, hi, str(r.get(age_col)).strip()))
            elif parsed["kind"] == "unparseable":
                unparseable.append((idx, str(r.get(age_col)).strip()[:24]))
        if kinds["numeric"] > 0 and kinds["band"] > 0:
            fmt = "mixed_numeric_and_banded"
        elif kinds["band"] > 0:
            fmt = "banded"
        elif kinds["numeric"] > 0:
            fmt = "numeric"
        elif kinds["unparseable"] > 0:
            fmt = "unparseable"
        else:
            fmt = "null_only"
        return {
            "age_column": age_col,
            "evaluated_rows": len(rows),
            "format": fmt,
            "kind_counts": kinds,
            "numeric_over_limit": numeric_over,
            "band_over_limit": band_over,
            "unparseable": unparseable,
        }

    @staticmethod
    def _sentinel_missing_rates(rows: list[dict[str, Any]], columns: list[str]) -> dict[str, float]:
        """Per-column % of cells carrying an explicit missing sentinel ('?', 'NA', 'None')."""
        rates: dict[str, float] = {}
        n = len(rows)
        if n == 0:
            return rates
        for col in columns:
            cnt = 0
            for r in rows:
                v = r.get(col)
                if v is None:
                    continue
                if isinstance(v, str) and v.strip().lower() in _EXPLICIT_SENTINEL_MARKERS:
                    cnt += 1
            if cnt:
                rates[col] = round(cnt * 100.0 / n, 2)
        return dict(sorted(rates.items(), key=lambda kv: -kv[1]))

    @staticmethod
    def _is_missing_cell(value: Any) -> bool:
        """Missing per the sentinel-aware vocabulary: nulls, null-strings, AND '?', 'unknown', 'missing'."""
        if value is None:
            return True
        return isinstance(value, str) and value.strip().lower() in _MISSING_SENTINEL_STRINGS

    # Outcome-ish column hints for multi-class/string target detection (name
    # driven, then validated against actual low-cardinality class values).
    _MULTICLASS_TARGET_EXACTS: tuple[str, ...] = (
        "readmitted",
        "readmitted_30d",
        "diagnosis",
        "class",
        "classification",
        "outcome",
        "label",
        "target",
    )
    _MULTICLASS_TARGET_SUBSTRINGS: tuple[str, ...] = (
        "readmit",
        "readmission",
        "outcome",
        "mortality",
        "death",
        "expire",
        "sepsis_label",
        "no_show",
        "diagnos",
        "classification",
    )

    @classmethod
    def _multiclass_target_columns(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]],
        min_rows: int = 8,
        max_classes: int = 6,
    ) -> dict[str, dict[str, Any]]:
        """Detect string / multi-class OUTCOME targets the binary 0/1 machinery cannot see.

        A column qualifies when its name marks it as an outcome, its values do
        NOT all parse as 0/1 (so the binary imbalance screen is silent), and it
        carries 2..max_classes distinct classes. Returns per-column class
        distribution + minority-class stats for the macro-F1 / AUC-ovr mandate.
        """
        result: dict[str, dict[str, Any]] = {}
        if not rows or len(rows) < min_rows:
            return result
        resolved_hint = None
        meta = getattr(profile, "metadata", None) or {}
        if isinstance(meta, dict):
            rt = meta.get("resolved_target")
            if isinstance(rt, dict) and isinstance(rt.get("column"), str):
                resolved_hint = rt["column"]
            elif isinstance(rt, str):
                resolved_hint = rt
        for col in profile.columns:
            cl = col.name.lower()
            name_hint = (
                col.name == resolved_hint
                or cl in cls._MULTICLASS_TARGET_EXACTS
                or any(s in cl for s in cls._MULTICLASS_TARGET_SUBSTRINGS)
            )
            if not name_hint:
                continue
            vals: list[str] = []
            all_binary_numeric = True
            for r in rows:
                raw = r.get(col.name)
                if cls._is_missing_cell(raw):
                    all_binary_numeric = False
                    continue
                if isinstance(raw, bool):
                    vals.append("true" if raw else "false")
                    all_binary_numeric = False
                    continue
                if isinstance(raw, (int, float)):
                    if float(raw) in (0.0, 1.0):
                        vals.append(str(int(raw)))
                    else:
                        vals.append(str(raw))
                        all_binary_numeric = False
                    continue
                s = str(raw).strip()
                vals.append(s)
                if s not in ("0", "1"):
                    all_binary_numeric = False
            if all_binary_numeric:
                continue  # complete 0/1 numeric target: binary machinery covers it
            dist: dict[str, int] = {}
            for v in vals:
                dist[v] = dist.get(v, 0) + 1
            if not (2 <= len(dist) <= max_classes):
                continue
            n = sum(dist.values())
            if n < min_rows:
                continue
            minority_class, minority_n = min(dist.items(), key=lambda kv: kv[1])
            # Readmission-style targets: the clinically ADVERSE class is the
            # early-readmission one ('<30'), which may not be the statistical
            # minority — disparity screening must use the adverse class.
            adverse_class = minority_class
            if any(h in cl for h in ("readmit", "readmission")):
                early = next(
                    (k for k in dist if k.startswith("<") or k.startswith("less_than") or "early" in k.lower()),
                    None,
                )
                if early is not None:
                    adverse_class = early
            result[col.name] = {
                "n_classes": len(dist),
                "class_distribution": dict(sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))),
                "class_share_pct": {k: round(v * 100.0 / n, 2) for k, v in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))},
                "minority_class": minority_class,
                "minority_class_pct": round(minority_n * 100.0 / n, 2),
                "adverse_class": adverse_class,
                "evaluated_rows": n,
            }
        return result

    # Protected demographic attributes for fairness machinery (race/ethnicity
    # joins sex/gender here; four-fifths guidance applies to both).
    PROTECTED_ATTRIBUTE_EXACTS: tuple[str, ...] = ("race", "ethnicity", "sex", "gender")
    PROTECTED_ATTRIBUTE_SUBSTRINGS: tuple[str, ...] = ("race", "ethnic", "gender", "sex")

    # Outcome columns eligible for protected-attribute pairing in the
    # four-fifths scan (outcome-hinted names only, never every 0/1 column).
    _FAIRNESS_OUTCOME_HINTS: tuple[str, ...] = (
        "outcome",
        "label",
        "readmit",
        "readmission",
        "readmitted",
        "mortality",
        "death",
        "expire",
        "sepsis",
        "stroke",
        "fraud",
        "no_show",
        "diagnosis",
        "classification",
    )

    @classmethod
    def _protected_attribute_columns(cls, profile: DatasetProfile) -> list[str]:
        cols: list[str] = []
        for col in profile.columns:
            cl = col.name.lower()
            if cl in cls.PROTECTED_ATTRIBUTE_EXACTS or any(s in cl for s in cls.PROTECTED_ATTRIBUTE_SUBSTRINGS):
                cols.append(col.name)
        return cols

    @staticmethod
    def _four_fifths_disparity(
        rows: list[dict[str, Any]],
        protected_col: str,
        outcome_col: str,
        positive_values: set[str],
        min_group_n: int = 2,
    ) -> dict[str, Any] | None:
        """Four-fifths (80%) disparate-impact screening of one protected x outcome pair.

        Favorable rate = share of the outcome's "adverse/positive" class per
        protected group; DIR = lowest group rate / highest group rate. A DIR
        below 0.80 is the EEOC four-fifths screening trigger (rule of thumb,
        not proof - significance testing and risk adjustment follow).
        """
        group_pos: dict[str, int] = {}
        group_n: dict[str, int] = {}
        for r in rows:
            pv = r.get(protected_col)
            if pv is None or str(pv).strip().lower() in _MISSING_SENTINEL_STRINGS:
                continue
            ov = r.get(outcome_col)
            if ov is None or str(ov).strip().lower() in _MISSING_SENTINEL_STRINGS:
                continue
            g = str(pv).strip()
            group_n[g] = group_n.get(g, 0) + 1
            ov_s = str(ov).strip()
            if isinstance(ov, bool):
                ov_s = "1" if ov else "0"
            elif isinstance(ov, (int, float)) and float(ov) in (0.0, 1.0):
                ov_s = str(int(ov))
            if ov_s in positive_values:
                group_pos[g] = group_pos.get(g, 0) + 1
        groups = {g: (group_pos.get(g, 0), n) for g, n in group_n.items() if n >= min_group_n}
        if len(groups) < 2:
            return None
        rates = {g: p / n for g, (p, n) in groups.items()}
        max_g = max(rates, key=lambda g: rates[g])
        min_g = min(rates, key=lambda g: rates[g])
        dir_ratio = rates[min_g] / rates[max_g] if rates[max_g] > 0 else 0.0
        return {
            "outcome_column": outcome_col,
            "per_group_positive_rate_pct": {g: round(r * 100.0, 2) for g, r in sorted(rates.items())},
            "per_group_n": {g: groups[g][1] for g in sorted(groups)},
            "disparate_impact_ratio": round(dir_ratio, 4),
            "lowest_rate_group": min_g,
            "highest_rate_group": max_g,
            "four_fifths_breach": dir_ratio < 0.80,
        }

    @classmethod
    def _detect_censoring_signals(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> dict[str, Any] | None:
        """Semantically detect right-censoring of ongoing/lost-to-follow-up records.

        Detection methods, in priority order:
        1. ``censor_flag_column`` - explicit censored/censoring flag column (value 1 = censored).
        2. ``event_time_pair`` - (survival/follow-up duration + 0/1 event indicator) pair;
           rows with event=0 are right-censored at their observed time.
        3. ``ongoing_stay_date_logic`` - admission present while discharge is missing
           (stay still open at the data-cut reference date).

        Returns None when no censoring signal exists.
        """
        if not rows:
            return None

        def _match(exacts: tuple[str, ...], substrings: tuple[str, ...] = ()) -> list[str]:
            matched: list[str] = []
            for col in profile.columns:
                cl = col.name.lower()
                if cl in exacts or any(s in cl for s in substrings):
                    matched.append(col.name)
            return matched

        # 1. explicit censor flag column
        censor_cols = _match(cls._CENSOR_FLAG_EXACTS, ("censor",))
        for cc in censor_cols:
            parsed = [cls._to_float(r.get(cc)) for r in rows]
            valid = [v for v in parsed if v is not None]
            if valid:
                return {
                    "detection_method": "censor_flag_column",
                    "censoring_column": cc,
                    "censored_row_count": sum(1 for v in valid if v == 1.0),
                    "evaluated_rows": len(valid),
                    "indicator_columns": [cc],
                }

        # 2. (duration, event) pair: event=0 rows are right-censored
        time_cols = _match(cls._TIME_COL_EXACTS, cls._TIME_COL_SUBSTRINGS)
        event_cols = _match(cls._EVENT_COL_EXACTS, cls._EVENT_COL_SUBSTRINGS)
        if time_cols and event_cols:
            tc = time_cols[0]
            ec = event_cols[0]
            times = [cls._to_float(r.get(tc)) for r in rows]
            events = [cls._to_float(r.get(ec)) for r in rows]
            pair_rows = [
                (t, e) for t, e in zip(times, events) if t is not None and t > 0 and e is not None and e in (0.0, 1.0)
            ]
            if len(pair_rows) == len(rows):
                censored_n = sum(1 for _, e in pair_rows if e == 0.0)
                if censored_n > 0:
                    return {
                        "detection_method": "event_time_pair",
                        "censoring_column": ec,
                        "censored_row_count": censored_n,
                        "evaluated_rows": len(pair_rows),
                        "indicator_columns": [tc, ec],
                    }

        # 3. ongoing-stay date logic: admission present, discharge missing at data cut
        admission_cols = _match(cls._ADMISSION_COL_EXACTS)
        discharge_cols = _match(cls._DISCHARGE_COL_EXACTS)
        if admission_cols and discharge_cols:
            adc = admission_cols[0]
            dcc = discharge_cols[0]
            ongoing = 0
            admitted = 0
            for r in rows:
                adm = r.get(adc)
                if adm is None or str(adm).strip().lower() in _NULL_STRINGS:
                    continue
                admitted += 1
                dis = r.get(dcc)
                if dis is None or str(dis).strip().lower() in _NULL_STRINGS:
                    ongoing += 1
            if ongoing > 0:
                return {
                    "detection_method": "ongoing_stay_date_logic",
                    "censoring_column": dcc,
                    "censored_row_count": ongoing,
                    "evaluated_rows": admitted,
                    "indicator_columns": [adc, dcc],
                }

        return None

    @classmethod
    def _binary_outcome_columns(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
        min_rows: int = 8,
    ) -> dict[str, list[float]]:
        """Detect complete 0/1-valued columns from ACTUAL value counts (semantic role detection)."""
        result: dict[str, list[float]] = {}
        if not rows or len(rows) < min_rows:
            return result
        for col in profile.columns:
            parsed: list[float] = []
            complete = True
            for r in rows:
                raw = r.get(col.name)
                if isinstance(raw, bool):
                    parsed.append(1.0 if raw else 0.0)
                    continue
                fv = cls._to_float(raw)
                if fv in (0.0, 1.0):
                    parsed.append(fv)
                else:
                    complete = False
                    break
            if complete and len(parsed) == len(rows) and len(set(parsed)) >= 1:
                result[col.name] = parsed
        return result

    @classmethod
    def _probability_columns(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> list[str]:
        """Detect risk-score / predicted-probability columns (name hint + values in [0,1])."""
        prob_cols: list[str] = []
        if not rows:
            return prob_cols
        for col in profile.columns:
            cl = col.name.lower()
            if not any(h in cl for h in ("prob", "risk", "predicted")):
                continue
            vals: list[float] = []
            complete = True
            for r in rows:
                fv = cls._to_float(r.get(col.name))
                if fv is None or not (0.0 <= fv <= 1.0):
                    complete = False
                    break
                vals.append(fv)
            if complete and len(vals) == len(rows) and len(set(vals)) >= 2:
                prob_cols.append(col.name)
        return prob_cols

    @staticmethod
    def _logit_calibration_fit(
        x: "np.ndarray", y: "np.ndarray"
    ) -> tuple[float, float, float] | None:
        """Newton-Raphson logistic fit of the outcome on the logit of the predictions.

        Returns ``(intercept, slope, slope_se)`` where ``slope_se`` is the
        observed-Fisher-information SE of the slope (the square root of the
        [1,1] element of the inverse Hessian at the MLE) - the standard error
        that Riley et al. (Stat Med 2021;40:4230-4251) target with a 95% CI
        width of <= 0.2 in validation sample-size calculations, and the same
        quantity Collins et al. demand be reported next to every slope point
        estimate.

        Returns None on degenerate designs: zero logit variance, one-class
        outcomes, a singular Hessian, or quasi-separation (|slope| > 10, the
        pre-existing guard - the joint MLE diverges there).
        """
        if float(x.std()) <= 1e-9 or not (0.0 < float(np.mean(y)) < 1.0):
            return None
        X = np.column_stack([np.ones_like(x), x])
        beta = np.zeros(2)
        hess = np.zeros((2, 2))
        for _ in range(60):
            eta = np.clip(X @ beta, -30.0, 30.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = np.clip(mu * (1.0 - mu), 1e-6, None)
            grad = X.T @ (y - mu)
            hess = X.T @ (X * w[:, None])
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                return None
            beta = beta + step
            if float(np.max(np.abs(step))) < 1e-10:
                break
        slope = float(beta[1])
        intercept = float(beta[0])
        if abs(slope) > 10.0:
            # (Quasi-)separated design: the joint MLE diverges, so the slope is
            # not estimable (perfectly discriminating model on a small sample).
            return None
        slope_se: float | None = None
        try:
            cov = np.linalg.inv(hess)
            se = float(np.sqrt(cov[1, 1]))
            if np.isfinite(se) and se > 0.0:
                slope_se = se
        except np.linalg.LinAlgError:
            slope_se = None
        return intercept, slope, slope_se

    @staticmethod
    def _flexible_calibration_curve(
        p: "np.ndarray", y: "np.ndarray", n_bins: int = 10
    ) -> list[dict[str, Any]]:
        """Decile-anchored flexible calibration curve with pointwise Wilson CIs.

        TRIPOD+AI / Van Calster 2019 ask for a flexible (non-parametric)
        calibration curve; the deterministic pure-NumPy realisation here is the
        standard reliability-diagram form: rank-partitioned equal-count bins on
        the predicted risk, each carrying the mean prediction, the observed
        event rate, and a pointwise Wilson score interval (Wilson 1927) for
        that rate - so every point of the curve exposes its own sampling
        uncertainty. The event floor (>=200/200, enforced by the caller)
        guarantees each bin a usable event count.
        """
        order = np.argsort(p, kind="stable")
        points: list[dict[str, Any]] = []
        chunks = np.array_split(order, n_bins)
        for bin_index, idx in enumerate(chunks):
            n_b = int(idx.size)
            if n_b == 0:
                continue
            mean_pred = float(p[idx].mean())
            obs = float(y[idx].mean())
            z = _Z95
            denom = 1.0 + z * z / n_b
            centre = (obs + z * z / (2.0 * n_b)) / denom
            half = (
                z
                * float(np.sqrt(obs * (1.0 - obs) / n_b + z * z / (4.0 * n_b * n_b)))
                / denom
            )
            points.append(
                {
                    "bin": bin_index,
                    "n": n_b,
                    "mean_predicted": round(mean_pred, 4),
                    "observed_rate": round(obs, 4),
                    "ci_low": round(max(0.0, centre - half), 4),
                    "ci_high": round(min(1.0, centre + half), 4),
                }
            )
        return points

    @classmethod
    def _calibration_metrics(cls, probs: list[float], outcomes: list[float]) -> dict[str, Any]:
        """Pure-NumPy calibration audit per Van Calster 2019 / TRIPOD+AI.

        Returns Brier score, 10-bin ECE, the calibration slope/intercept from a
        Newton-Raphson logistic fit of the outcome on logit(p) (with the
        observed-information SE of the slope), the explicit observed/expected
        (O/E) ratio with a 95% CI, and a decile-anchored flexible calibration
        curve with pointwise Wilson CIs. The Hosmer-Lemeshow test is
        deliberately NOT computed (uninformative p-value, low power).

        O/E CI provenance: the SMR-style Poisson log-normal interval
        O/E * exp(+- z / sqrt(O)) used by external-validation reviews (e.g.
        Collins et al., BMC Med 2016;17:230); with O = 0 events the exact
        two-sided 95% Poisson upper limit 3.689 / E is reported instead.

        Event floors (Van Calster 2019 / TRIPOD+AI minimums, Wave 2 / R1 item
        4): slope/intercept are validated estimates only at >= 100 events AND
        >= 100 non-events; flexible calibration curves need >= 200/200. Below a
        floor the slope/intercept are still returned as DESCRIPTIVE values -
        they keep driving the pre-existing small-n (n>=8, >=3/3 classes)
        miscalibration screen, because suppressing that screen would LOOSEN an
        existing gate - but they are flagged ``descriptive_only`` with a named
        event-floor reason, and the flexible curve is suppressed outright
        (bin-level rates are pure noise below the floor).

        Note on temperature scaling: it is the single-parameter Platt
        recalibration for neural-network logits (Guo et al., ICML 2017). This
        platform has no neural model families (naive / linear / logistic +
        optional LightGBM); for those families Platt/isotonic scaling and the
        slope/intercept recalibration audited here are the applicable
        recalibration family, so temperature scaling is deliberately absent.
        """
        p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(outcomes, dtype=float)
        n = float(p.size)
        n_pos = int(round(float(y.sum())))
        n_neg = int(n) - n_pos
        brier = float(np.mean((p - y) ** 2))
        prevalence = float(np.mean(y))
        baseline_brier = prevalence * (1.0 - prevalence)

        ece = 0.0
        for b in range(10):
            lo = b / 10.0
            if b < 9:
                mask = (p >= lo) & (p < lo + 0.1)
            else:
                mask = (p >= 0.9) & (p <= 1.0)
            n_b = int(mask.sum())
            if n_b:
                ece += (n_b / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))

        x = np.log(p / (1.0 - p))
        slope: float | None = None
        intercept: float | None = None
        slope_se: float | None = None
        fit = cls._logit_calibration_fit(x, y)
        if fit is not None:
            intercept, slope, slope_se = fit

        # Explicit O/E (calibration-in-the-large) with the SMR-style CI.
        observed_events = float(y.sum())
        expected_events = float(p.sum())
        oe: float | None = None
        oe_lo: float | None = None
        oe_hi: float | None = None
        if expected_events > 0.0:
            oe = observed_events / expected_events
            if observed_events >= 1.0:
                half = _Z95 / float(np.sqrt(observed_events))
                oe_lo = oe * float(np.exp(-half))
                oe_hi = oe * float(np.exp(half))
            else:
                # Exact two-sided 95% Poisson upper limit for 0 observed events.
                oe_lo = 0.0
                oe_hi = 3.689 / expected_events

        # Flexible calibration curve behind its 200/200 event floor.
        curve_floor_met = n_pos >= _CAL_CURVE_EVENT_FLOOR and n_neg >= _CAL_CURVE_EVENT_FLOOR
        curve: list[dict[str, Any]] | None = None
        curve_floor_reason: str | None = (
            None
            if curve_floor_met
            else (
                f"flexible calibration curve suppressed: {n_pos} events / {n_neg} non-events "
                f"is below the >= {_CAL_CURVE_EVENT_FLOOR}/{_CAL_CURVE_EVENT_FLOOR} event floor where "
                "flexible curves are estimable (Van Calster 2019 / TRIPOD+AI minimums)"
            )
        )
        if curve_floor_met:
            curve = cls._flexible_calibration_curve(p, y)

        slope_floor_met = n_pos >= _CAL_SLOPE_EVENT_FLOOR and n_neg >= _CAL_SLOPE_EVENT_FLOOR
        slope_floor_reason: str | None = (
            None
            if slope_floor_met
            else (
                f"calibration slope/intercept reported as descriptive only: {n_pos} events / "
                f"{n_neg} non-events is below the >= {_CAL_SLOPE_EVENT_FLOOR}/{_CAL_SLOPE_EVENT_FLOOR} "
                "event floor where slope/intercept estimates are meaningful (Van Calster 2019 / "
                "TRIPOD+AI minimums)"
            )
        )

        reasons: list[str] = []
        # 10-bin ECE is statistically unstable below ~40 rows (per-bin outcome rates
        # are 0/1 coin flips); below that threshold rely on slope + Brier.
        if n >= 40 and ece > 0.10:
            reasons.append(f"ECE {ece:.3f} exceeds the 0.10 tolerance")
        if slope is not None and abs(slope - 1.0) > 0.5:
            reasons.append(f"calibration slope {slope:.2f} deviates more than 0.5 from the ideal 1.0")
        if oe is not None and oe_lo is not None and oe_hi is not None and (oe_hi < 1.0 or oe_lo > 1.0):
            direction = "over-prediction (model claims more events than occur)" if oe_hi < 1.0 else "under-prediction (model misses events)"
            reasons.append(
                f"O/E ratio {oe:.2f} (95% CI [{oe_lo:.2f}, {oe_hi:.2f}]) excludes 1 - systematic {direction}"
            )
        if baseline_brier > 0.0 and brier > 1.5 * baseline_brier:
            reasons.append(
                f"Brier {brier:.3f} exceeds 1.5x the prevalence-only baseline {baseline_brier:.3f}"
            )
        return {
            "n": int(n),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "brier_score": round(brier, 4),
            "expected_calibration_error": round(ece, 4),
            "calibration_slope": round(slope, 4) if slope is not None else None,
            "calibration_intercept": round(intercept, 4) if intercept is not None else None,
            "calibration_slope_se": round(slope_se, 4) if slope_se is not None else None,
            "calibration_slope_event_floor_met": slope_floor_met,
            "calibration_slope_event_floor": _CAL_SLOPE_EVENT_FLOOR,
            "calibration_slope_reporting": (
                "validated_estimate" if slope_floor_met else "descriptive_only_below_event_floor"
            ),
            "calibration_slope_event_floor_reason": slope_floor_reason,
            "observed_events": int(observed_events),
            "expected_events": round(expected_events, 2),
            "observed_expected_ratio": round(oe, 4) if oe is not None else None,
            "observed_expected_ci_low": round(oe_lo, 4) if oe_lo is not None else None,
            "observed_expected_ci_high": round(oe_hi, 4) if oe_hi is not None else None,
            "calibration_curve": curve,
            "calibration_curve_event_floor_met": curve_floor_met,
            "calibration_curve_event_floor": _CAL_CURVE_EVENT_FLOOR,
            "calibration_curve_reporting": (
                "reported_with_pointwise_cis" if curve_floor_met else "suppressed_below_event_floor"
            ),
            "calibration_curve_event_floor_reason": curve_floor_reason,
            "outcome_prevalence": round(prevalence, 4),
            "prevalence_only_brier_baseline": round(baseline_brier, 4),
            "miscalibration_reasons": reasons,
        }

    @staticmethod
    def _alert_burden_metrics(probs: list[float], outcomes: list[float]) -> dict[str, Any]:
        """Alert-burden / net-benefit screening (Vickers 2006 decision-curve framing).

        The Epic Sepsis Model lesson (Wong, JAMA Intern Med 2021: AUROC 0.63, 67% of
        sepsis missed, alerts fired on 18% of hospitalizations) is why discrimination
        alone must never be the deployment criterion.
        """
        n = len(probs)
        n_pos = sum(1 for o in outcomes if o == 1.0)
        prevalence = (n_pos / n) if n else 0.0

        alerts_05 = sum(1 for v in probs if v >= 0.5)
        tp_05 = sum(1 for v, o in zip(probs, outcomes) if v >= 0.5 and o == 1.0)
        sens_05 = (tp_05 / n_pos) if n_pos else None
        ppv_05 = (tp_05 / alerts_05) if alerts_05 else None

        k = max(1, int(round(0.1 * n)))
        order = sorted(range(n), key=lambda i: probs[i], reverse=True)
        tp_k = sum(1 for i in order[:k] if outcomes[i] == 1.0)
        sens_k = (tp_k / n_pos) if n_pos else None

        best_threshold: float | None = None
        best_nb = float("-inf")
        nb_treat_all_at_best: float | None = None
        for step in range(1, 19):
            t = step / 20.0
            tp = sum(1 for v, o in zip(probs, outcomes) if v >= t and o == 1.0)
            fp = sum(1 for v, o in zip(probs, outcomes) if v >= t and o == 0.0)
            nb_model = (tp / n) - (fp / n) * (t / (1.0 - t))
            nb_all = prevalence - (1.0 - prevalence) * (t / (1.0 - t))
            if nb_model > best_nb:
                best_nb = nb_model
                best_threshold = t
                nb_treat_all_at_best = nb_all

        return {
            "n_rows": n,
            "outcome_prevalence_pct": round(prevalence * 100.0, 2),
            "alert_burden_pct_at_threshold_0_5": round((alerts_05 / n) * 100.0, 2) if n else 0.0,
            "sensitivity_at_threshold_0_5": round(sens_05, 4) if sens_05 is not None else None,
            "ppv_at_threshold_0_5": round(ppv_05, 4) if ppv_05 is not None else None,
            "top_k_alert_budget": k,
            "sensitivity_at_top_10pct_alerts": round(sens_k, 4) if sens_k is not None else None,
            "best_net_benefit_threshold": best_threshold,
            "best_net_benefit": round(best_nb, 4) if best_nb > float("-inf") else None,
            "treat_all_net_benefit_at_best_threshold": round(nb_treat_all_at_best, 4)
            if nb_treat_all_at_best is not None
            else None,
        }

    # Lab-value column vocabulary for informative-missingness scans. Substrings
    # cover the abbreviated UCI clinical panels (rbc/rbcc/wbcc/hemo, bgr via
    # 'glu', A1Cresult via 'a1c'); count columns (num_lab_procedures) are
    # excluded because order counts are utilization metadata, not lab values.
    _LAB_VALUE_EXACTS: tuple[str, ...] = (
        "lactate",
        "wbc",
        "wbcc",
        "creatinine",
        "bilirubin",
        "platelets",
        "troponin",
        "blood_culture",
        "abg",
        "hemoglobin",
        "glucose",
        "rbc",
        "rbcc",
        "red_blood_cells",
    )
    _LAB_VALUE_SUBSTRINGS: tuple[str, ...] = (
        "lactate",
        "troponin",
        "creatinine",
        "bilirubin",
        "wbc",
        "rbc",
        "hemo",
        "glu",
        "a1c",
        "lab_",
        "white_blood_cell",
        "red_blood_cell",
        "blood_cell",
    )

    @classmethod
    def _lab_value_columns(cls, profile: DatasetProfile) -> list[str]:
        cols: list[str] = []
        for col in profile.columns:
            cl = col.name.lower()
            if _LAB_COUNT_COL_RE.search(cl):
                continue
            if cl in cls._LAB_VALUE_EXACTS or any(s in cl for s in cls._LAB_VALUE_SUBSTRINGS):
                cols.append(col.name)
        return cols

    # ------------------------------------------------------------------
    # Round 7 detectors (P0.7 honesty + P1.6 temporal + P1.7 power + the
    # Epic/Kamran clinician-action proxy screen). All detection is value or
    # vocabulary based and fails loud / refuses to certify rather than
    # silently passing (the class-level fail-loud contract).
    # ------------------------------------------------------------------

    @staticmethod
    def _name_tokens(name: str) -> set[str]:
        """Lowercased word tokens of a column name ('chief_complaint' -> {chief, complaint, chief_complaint})."""
        lowered = str(name).lower()
        return {p for p in re.split(r"[^a-z0-9]+", lowered) if p}

    @classmethod
    def _free_text_columns(cls, profile: DatasetProfile) -> list[str]:
        """Free-text/notes columns: name tokens note/comment/desc/text or the profiler's long-string dtype."""
        cols: list[str] = []
        for col in profile.columns:
            if cls._name_tokens(col.name) & _FREE_TEXT_NAME_TOKENS or col.dtype == "text":
                cols.append(col.name)
        return cols

    @classmethod
    def _five_digit_zip_columns(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> dict[str, dict[str, Any]]:
        """Columns carrying 5-digit ZIP (or ZIP+4) values.

        A column qualifies when at least 2 and >= 50% of its non-null sample
        values are ZIP-shaped. Non-zip-named numeric columns are skipped
        (5-digit integers are usually identifiers), and id/count-named columns
        are excluded so surrogate keys never masquerade as geography.
        """
        hits: dict[str, dict[str, Any]] = {}
        if not rows:
            return hits
        for col in profile.columns:
            tokens = cls._name_tokens(col.name)
            zip_named = bool(tokens & _ZIP_NAME_TOKENS)
            if tokens & _ZIP_EXCLUDE_NAME_TOKENS and not zip_named:
                continue
            n_non_null = 0
            n_zip = 0
            for r in rows:
                v = r.get(col.name)
                if v is None or (isinstance(v, str) and not v.strip()):
                    continue
                n_non_null += 1
                if isinstance(v, str) and _ZIP5_VALUE_RE.match(v.strip()):
                    n_zip += 1
                elif (
                    zip_named
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and float(v).is_integer()
                    and 10000.0 <= float(v) <= 99999.0
                ):
                    n_zip += 1
            if n_zip >= 2 and n_non_null and (n_zip / n_non_null) >= 0.5:
                hits[col.name] = {
                    "zip_shaped_values": n_zip,
                    "non_null_values": n_non_null,
                    "zip_shaped_pct": round(100.0 * n_zip / n_non_null, 2),
                    "zip_named_column": zip_named,
                }
        return hits

    @classmethod
    def _mimic_credentialed_columns(cls, profile: DatasetProfile) -> list[str]:
        """MIMIC/eICU credentialed-schema identifier columns present in the schema."""
        return [
            col.name
            for col in profile.columns
            if col.name.lower() in _MIMIC_CREDENTIALED_ID_COLUMNS
        ]

    @classmethod
    def _parse_temporal_cell(cls, raw: Any) -> tuple[str, Any]:
        """Classify one cell as ("full", parsed) / ("year_only", year) / ("none", None).

        'full' means month-or-finer granularity (supports chronological
        ordering); bare 4-digit years are Safe-Harbor-compatible year-only
        values. Durations/counts (time_in_hospital, survival_months, ICULOS)
        never parse and classify as "none".
        """
        if raw is None or isinstance(raw, bool):
            return ("none", None)
        if isinstance(raw, (datetime, date)):
            return ("full", raw)
        if isinstance(raw, (int, float)):
            if math.isnan(float(raw)) or math.isinf(float(raw)):
                return ("none", None)
            raw_str = str(int(raw)) if float(raw).is_integer() else None
            if raw_str is None:
                return ("none", None)
        elif isinstance(raw, str):
            s = raw.strip()
            if not s or s.lower() in _NULL_STRINGS:
                return ("none", None)
            raw_str = s
        else:
            return ("none", None)
        m = _YEAR_ONLY_RE.match(raw_str)
        if m:
            year = int(m.group(1))
            if _YEAR_MIN <= year <= _YEAR_MAX:
                return ("year_only", year)
            return ("none", None)
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%Y-%m", "%Y/%m/%d", "%m/%d/%Y", "%d.%m.%Y"):
            try:
                return ("full", datetime.strptime(raw_str, fmt))
            except ValueError:
                continue
        try:
            return ("full", datetime.fromisoformat(raw_str))
        except ValueError:
            return ("none", None)

    @classmethod
    def _temporal_column_scan(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Classify temporal columns into full timestamps vs Safe-Harbor year-only dates.

        A column is a candidate when its name tokens are temporal (date/time/
        timestamp/datetime/dt/year/charttime/admittime/dischtime) or its
        dtype is "datetime"; dob-style birth dates are PHI, not event times.
        Candidates are then gated on ACTUAL value parsing, and a column only
        classifies as usable when it carries >= 2 distinct parsed values
        (a constant timestamp cannot order anything).
        """
        scan: dict[str, Any] = {
            "full": [],
            "year_only": [],
            "unparseable_candidates": [],
            "distinct_values_by_column": {},
        }
        if not rows:
            return scan
        for col in profile.columns:
            cl = col.name.lower()
            if cl in _TEMPORAL_DOB_COLUMNS:
                continue
            if not (cls._name_tokens(col.name) & _TEMPORAL_NAME_TOKENS or col.dtype == "datetime"):
                continue
            full_vals: set[Any] = set()
            year_vals: set[int] = set()
            any_parsed = False
            for r in rows:
                kind, parsed = cls._parse_temporal_cell(r.get(col.name))
                if kind == "full":
                    any_parsed = True
                    full_vals.add(parsed)
                elif kind == "year_only":
                    any_parsed = True
                    year_vals.add(parsed)
            if len(full_vals) >= 2:
                scan["full"].append(col.name)
                scan["distinct_values_by_column"][col.name] = len(full_vals)
            elif len(year_vals) >= 2:
                scan["year_only"].append(col.name)
                scan["distinct_values_by_column"][col.name] = len(year_vals)
            elif any_parsed or len(full_vals) + len(year_vals) >= 1:
                # temporal-named but constant/unorderable in the sample: an
                # honest "cannot classify" bucket, never a mandate trigger.
                scan["unparseable_candidates"].append(col.name)
        return scan

    @classmethod
    def _ehr_system_change_scan(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
        full_temporal_cols: list[str],
    ) -> dict[str, Any] | None:
        """Level-shift scan in column missingness/rate across the time median (Nestor 2019).

        Splits the time-ordered rows at the median timestamp of the first
        full timestamp column and flags columns whose missingness rate jumps
        by >= 30 percentage points between halves (with >= 8 rows per half) -
        the signature of an EHR system change such as the 2008
        CareVue -> MetaVision migration, under which all tested MIMIC models
        decayed (Nestor et al., MLHC 2019).
        """
        if not rows or not full_temporal_cols:
            return None
        t_col = full_temporal_cols[0]
        stamped: list[tuple[datetime, dict[str, Any]]] = []
        for r in rows:
            kind, parsed = cls._parse_temporal_cell(r.get(t_col))
            if kind == "full" and isinstance(parsed, datetime):
                stamped.append((parsed, r))
            elif kind == "full" and isinstance(parsed, date):
                stamped.append((datetime(parsed.year, parsed.month, parsed.day), r))
        if len(stamped) < 2 * _EHR_BREAK_MIN_ROWS_PER_HALF:
            return None
        stamped.sort(key=lambda kv: kv[0])
        mid = len(stamped) // 2
        early, late = stamped[:mid], stamped[mid:]
        median_time = stamped[mid][0].isoformat(sep=" ", timespec="minutes")
        level_shifts: list[dict[str, Any]] = []
        for col in profile.columns:
            if col.name == t_col:
                continue
            early_missing = sum(1 for _, r in early if cls._is_missing_cell(r.get(col.name)))
            late_missing = sum(1 for _, r in late if cls._is_missing_cell(r.get(col.name)))
            rate_early = early_missing / len(early)
            rate_late = late_missing / len(late)
            delta = abs(rate_early - rate_late)
            if delta >= _EHR_BREAK_MISSING_DELTA:
                level_shifts.append(
                    {
                        "column": col.name,
                        "missing_rate_before_median_pct": round(rate_early * 100.0, 2),
                        "missing_rate_after_median_pct": round(rate_late * 100.0, 2),
                        "abs_missing_rate_delta_pct": round(delta * 100.0, 2),
                    }
                )
        if not level_shifts:
            return None
        return {
            "time_column": t_col,
            "median_timestamp": median_time,
            "rows_before_median": len(early),
            "rows_after_median": len(late),
            "min_rows_per_half_convention": _EHR_BREAK_MIN_ROWS_PER_HALF,
            "missing_rate_delta_convention_pct": round(_EHR_BREAK_MISSING_DELTA * 100.0, 1),
            "level_shift_columns": level_shifts,
        }

    @classmethod
    def _clinician_action_proxy_scan(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Detect clinician-action proxy features on sepsis/deterioration/mortality targets.

        Proxy columns match *_order* / antibiotic* / culture* / lactate* /
        vasopressor* / iv_fluid* (the Epic Sepsis Model's clinician-suspicion
        channels). Score/probability columns never count as the target.
        """
        scan: dict[str, Any] = {"target_column": None, "proxy_columns": []}
        target: str | None = None
        for col in profile.columns:
            cl = col.name.lower()
            if not any(s in cl for s in _PROXY_TARGET_SUBSTRINGS):
                continue
            if any(s in cl for s in _PROXY_TARGET_EXCLUDE_SUBSTRINGS):
                continue  # sepsis_pred_prob / mortality_risk_score: scores, not targets
            if rows:
                distinct = {
                    str(r.get(col.name)).strip()
                    for r in rows
                    if r.get(col.name) is not None and str(r.get(col.name)).strip().lower() not in _NULL_STRINGS
                }
                if len(distinct) > 6:
                    continue  # high-cardinality narrative column that merely mentions sepsis/death
            target = col.name
            break
        if target is None:
            return scan
        proxies: list[str] = []
        for col in profile.columns:
            if col.name == target:
                continue
            cl = col.name.lower()
            if "_order" in cl or cl.startswith("order"):
                proxies.append(col.name)
                continue
            if any(label in cl for _label, label in _PROXY_PATTERN_LABELS):
                proxies.append(col.name)
        scan["target_column"] = target
        scan["proxy_columns"] = proxies
        return scan

    # ------------------------------------------------------------------
    # P1.7 calibration & power: pure-python bootstrap AUROC CI + EPV screen.
    # ------------------------------------------------------------------

    @staticmethod
    def _auc_mann_whitney(probs: list[float], outcomes: list[float]) -> float | None:
        """AUROC via midranks (Mann-Whitney U), pure python, tie-safe."""
        n_pos = sum(1 for y in outcomes if y == 1.0)
        n_neg = len(outcomes) - n_pos
        if n_pos == 0 or n_neg == 0:
            return None
        scores = sorted(probs)
        midrank: dict[float, float] = {}
        i = 0
        while i < len(scores):
            j = i
            while j < len(scores) and scores[j] == scores[i]:
                j += 1
            midrank[scores[i]] = (i + 1 + j) / 2.0  # average of ranks i+1 .. j
            i = j
        rank_sum_pos = sum(midrank[p] for p, y in zip(probs, outcomes) if y == 1.0)
        return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    @classmethod
    def _auc_bootstrap_ci(
        cls,
        probs: list[float],
        outcomes: list[float],
        n_resamples: int = _AUC_BOOTSTRAP_N_RESAMPLES,
        seed: int = _AUC_BOOTSTRAP_SEED,
    ) -> dict[str, Any]:
        """Bootstrap AUROC with a 95% percentile CI (default 200 resamples, pure python).

        Deterministic: the RNG is seeded, so identical inputs always yield an
        identical interval. Resamples with a single-class draw are skipped.
        """
        point = cls._auc_mann_whitney(probs, outcomes)
        stats: dict[str, Any] = {
            "auc": round(point, 4) if point is not None else None,
            "auc_ci_low": None,
            "auc_ci_high": None,
            "bootstrap_resamples": n_resamples,
        }
        if point is None:
            return stats
        rng = random.Random(seed)
        n = len(probs)
        aucs: list[float] = []
        for _ in range(n_resamples):
            idx = [rng.randrange(n) for _ in range(n)]
            b_auc = cls._auc_mann_whitney(
                [probs[i] for i in idx], [outcomes[i] for i in idx]
            )
            if b_auc is not None:
                aucs.append(b_auc)
        if aucs:
            aucs.sort()
            lo = aucs[int(0.025 * (len(aucs) - 1))]
            hi = aucs[int(0.975 * (len(aucs) - 1))]
            stats["auc_ci_low"] = round(lo, 4)
            stats["auc_ci_high"] = round(hi, 4)
        return stats

    @classmethod
    def _expected_validation_precision(
        cls,
        probs: list[float],
        outcomes: list[float],
    ) -> dict[str, Any] | None:
        """Expected 95% CI widths of the calibration slope and c-statistic (Wave 2).

        Validation-side pmsampsize-style audit (R1 item 5): given the observed
        n and event count of a SCORED validation cohort (a probability column
        meeting a binary outcome), compute the CI width each headline
        performance estimate can support, so "your slope / c-statistic CI will
        be unusable" is said BEFORE the point estimates get reported bare.
        Collins et al. found ~30% of published external-validation
        c-statistics carried no CI at all (BMC Med Res Methodol 2016); Riley
        et al. (Stat Med 2021;40(19):4230-4251) is the worked-example basis:
        9,835 participants / 177 events were required to land the two
        published precision targets, with the calibration-slope criterion
        driving the sample size. Effective n = min(events, non-events) is the
        binding quantity (Riley et al.).

        Formula provenance:
        - c-statistic: the Hanley-McNeil large-sample SE (Hanley & McNeil,
          Radiology 1982;143:29-36, Q1=A/(2-A), Q2=2A^2/(1+A); the same
          relationship Riley et al. and Newcombe apply for validation sizing)
          evaluated at the observed c and the observed class counts; expected
          width = 2 * z95 * SE. Usable at <= _CSTAT_CI_WIDTH_TARGET (0.1).
        - calibration slope: the observed-Fisher-information SE of the slope
          from the Newton-Raphson recalibration fit on the actual scores
          (inverse-Hessian element; see _logit_calibration_fit); expected
          width = 2 * z95 * SE. Usable at <= _SLOPE_CI_WIDTH_TARGET (0.2).

        Both widths are closed-form and deterministic - no bootstrap variance
        enters the expected values (the seeded 200-resample bootstrap AUROC CI
        already runs alongside in the power audit and reports the OBSERVED
        interval; this audit states the precision the cohort can support).
        """
        n = len(probs)
        n_pos = sum(1.0 for v in outcomes if v == 1.0)
        n_neg = n - n_pos
        if n == 0 or n_pos < 1 or n_neg < 1:
            return None
        criteria: list[dict[str, Any]] = []

        p_arr = np.asarray(probs, dtype=float)
        y_arr = np.asarray(outcomes, dtype=float)
        p_clip = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
        x = np.log(p_clip / (1.0 - p_clip))
        fit = cls._logit_calibration_fit(x, y_arr)
        slope_se = fit[2] if fit is not None else None
        if slope_se is not None:
            slope_width = 2.0 * _Z95 * slope_se
            criteria.append(
                {
                    "criterion": "calibration_slope_precision",
                    "metric": "calibration_slope",
                    "point_estimate": round(fit[1], 4),
                    "standard_error": round(slope_se, 4),
                    "expected_ci_width": round(slope_width, 4),
                    "target_max_ci_width": _SLOPE_CI_WIDTH_TARGET,
                    "precision_usable": bool(slope_width <= _SLOPE_CI_WIDTH_TARGET),
                }
            )

        auc = cls._auc_mann_whitney(probs, outcomes)
        if auc is not None:
            a = float(auc)
            q1 = a / (2.0 - a)
            q2 = 2.0 * a * a / (1.0 + a)
            var_c = (
                a * (1.0 - a)
                + (n_pos - 1.0) * (q1 - a * a)
                + (n_neg - 1.0) * (q2 - a * a)
            ) / (n_pos * n_neg)
            se_c = float(np.sqrt(max(var_c, 0.0)))
            c_width = 2.0 * _Z95 * se_c
            criteria.append(
                {
                    "criterion": "c_statistic_precision",
                    "metric": "c_statistic",
                    "point_estimate": round(a, 4),
                    "standard_error": round(se_c, 4),
                    "expected_ci_width": round(c_width, 4),
                    "target_max_ci_width": _CSTAT_CI_WIDTH_TARGET,
                    "precision_usable": bool(c_width <= _CSTAT_CI_WIDTH_TARGET),
                }
            )

        if not criteria:
            return None
        return {
            "n_rows": n,
            "n_events": int(n_pos),
            "n_non_events": int(n_neg),
            "effective_n": int(min(n_pos, n_neg)),
            "criteria": criteria,
            "any_criterion_unusable": any(not c["precision_usable"] for c in criteria),
            "precision_targets_provenance": (
                "Riley et al., Stat Med 2021;40(19):4230-4251: 95% CI width <= 0.2 for the "
                "calibration slope, <= 0.1 for the c-statistic (worked example: 9,835 "
                "participants / 177 events); c-statistic SE per Hanley & McNeil, Radiology "
                "1982;143:29-36; slope SE = observed Fisher information of the logistic "
                "recalibration fit on the scored cohort"
            ),
        }

    @classmethod
    def _candidate_predictor_columns(cls, profile: DatasetProfile, exclude: set[str]) -> list[str]:
        """Candidate model-predictor columns: non-ID, non-free-text, excluding outcome/score columns."""
        predictors: list[str] = []
        for col in profile.columns:
            if col.name in exclude:
                continue
            tokens = cls._name_tokens(col.name)
            if col.dtype == "identifier" or tokens & _ID_NAME_TOKENS:
                continue
            if col.dtype == "text":
                continue
            predictors.append(col.name)
        return predictors

    @classmethod
    def _calibration_power_audit(
        cls,
        profile: DatasetProfile,
        rows: list[dict[str, Any]],
        outcome_col: str,
        prob_cols: list[str],
        y_vals: list[float],
    ) -> dict[str, Any]:
        """Power audit for a (score, binary outcome) pair: AUROC CI, n_pos flag, EPV screen."""
        n_pos = int(sum(1.0 for v in y_vals if v == 1.0))
        predictors = cls._candidate_predictor_columns(profile, set(prob_cols) | {outcome_col})
        n_pred = len(predictors)
        epv = (n_pos / n_pred) if n_pred else None
        audit: dict[str, Any] = {
            "outcome_column": outcome_col,
            "n_positive": n_pos,
            "n_pos_lt_20": bool(n_pos < _N_POS_RELIABLE_MIN),
            "n_pos_reliable_min": _N_POS_RELIABLE_MIN,
            "n_predictors": n_pred,
            "predictor_columns": predictors,
            "events_per_variable": round(epv, 2) if epv is not None else None,
            "epv_lt_10": bool(epv is not None and epv < _EPV_MIN),
            "epv_threshold": _EPV_MIN,
            "auc_bootstrap_by_column": {},
            # Wave 2 (R1 item 5): expected CI widths of the calibration slope /
            # c-statistic at the observed n and event count (validation-side
            # pmsampsize-style audit, closed-form and deterministic).
            "validation_ci_width_audit": {},
        }
        for pc in prob_cols:
            p_vals: list[float] = []
            complete = True
            for r in rows:
                fv = cls._to_float(r.get(pc))
                if fv is None:
                    complete = False
                    break
                p_vals.append(float(fv))
            if not complete:
                continue
            audit["auc_bootstrap_by_column"][pc] = cls._auc_bootstrap_ci(p_vals, y_vals)
            precision = cls._expected_validation_precision(p_vals, y_vals)
            if precision is not None:
                audit["validation_ci_width_audit"][pc] = precision
        return audit

    @staticmethod
    def _format_power_audit(audit: dict[str, Any]) -> str:
        """Render the power-audit sentences shared by the gate's pass/fail details."""
        bits: list[str] = []
        for pc, auc_stats in audit.get("auc_bootstrap_by_column", {}).items():
            if auc_stats.get("auc") is None:
                continue
            ci_lo = auc_stats.get("auc_ci_low")
            ci_hi = auc_stats.get("auc_ci_high")
            ci_txt = (
                f" with 95% bootstrap CI [{ci_lo}, {ci_hi}] ({auc_stats['bootstrap_resamples']} resamples)"
                if ci_lo is not None and ci_hi is not None
                else ""
            )
            bits.append(f"AUROC of {pc}={auc_stats['auc']}{ci_txt}")
        if audit.get("n_pos_lt_20"):
            bits.append(
                f"n_pos={audit['n_positive']} < {audit['n_pos_reliable_min']}: too few positives - no CI method is "
                "reliable with this few events (especially near AUROC=1); treat the point estimate and its CI as fragile"
            )
        epv = audit.get("events_per_variable")
        if audit.get("epv_lt_10"):
            bits.append(
                f"events per variable = {audit['n_positive']}/{audit['n_predictors']} = {epv} < 10 - overfitting "
                "risk (Wynants et al., BMJ 2020 living review / PROBAST: low events-per-variable was a leading "
                "risk-of-bias driver in clinical prediction models); shrink or reduce predictors"
            )
        elif epv is not None:
            bits.append(
                f"events per variable = {audit['n_positive']}/{audit['n_predictors']} = {epv} (>= 10 convention met)"
            )
        # Wave 2 (R1 item 5): validation-side CI-width audit - "given your n and
        # event count, here is the CI width your slope / c-statistic can support."
        for pc, precision in (audit.get("validation_ci_width_audit") or {}).items():
            for criterion in precision.get("criteria", []):
                verdict = (
                    "usable precision"
                    if criterion["precision_usable"]
                    else "UNUSABLE precision - the point estimate cannot carry a defensible interval"
                )
                bits.append(
                    f"expected 95% CI width of the {criterion['metric']} for {pc} = "
                    f"{criterion['expected_ci_width']} (target <= {criterion['target_max_ci_width']}: "
                    f"{verdict}; Riley et al., Stat Med 2021 - their worked example needed 9,835 "
                    f"participants / 177 events, effective n = {precision['effective_n']})"
                )
        return "; ".join(bits)

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate all 6 healthcare quality gates against DatasetProfile and sample_rows."""
        rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
        results: list[GateCheckResult] = []

        def find_cols(exact_names: tuple[str, ...], substrings: tuple[str, ...] = ()) -> list[str]:
            matched: list[str] = []
            for col in profile.columns:
                cl = col.name.lower()
                if cl in exact_names or any(s in cl for s in substrings):
                    matched.append(col.name)
            return matched

        # ------------------------------------------------------------------
        # Gate 1: HIPAA / PHI Unmasked Identifier Blocker (45 CFR 164.514(b)(2)(i)(A)-(R))
        # ------------------------------------------------------------------
        phi_cols = find_cols(self.PHI_COLUMN_PATTERNS, self.PHI_COLUMN_PATTERNS)

        # Value-level PHI scan (unanchored regexes catch embedded SSN/phone/email/IPv4
        # values inside free-text or innocently-named string columns).
        phi_value_hits = self._value_level_phi_columns(profile, rows)
        phi_value_cols = sorted({c for cols in phi_value_hits.values() for c in cols})

        # Safe Harbor (C): ages > 89 must be aggregated into a single 90+ category.
        # Round 5 FAIL-LOUD fix: the scan now parses string ages ('48', '90'),
        # HIPAA bands ('[90-100)') and '?'-contaminated cells ('60?'), and when
        # the age column exists but holds non-null values that cannot be parsed
        # ('?ty'), the gate FAILS with an explicit certification failure instead
        # of silently skipping the >89 aggregation check (the CKD bug: a 90-year-
        # old hid behind '?'-coerced strings and no PHI gate fired).
        age_cols = [c.name for c in profile.columns if is_age_column(c.name)]
        age_over_limit_rows: list[str] = []
        age_band_over_limit_rows: list[str] = []
        age_unparseable_rows: list[str] = []
        age_over_limit_col: str | None = None
        age_scan: dict[str, Any] | None = None
        for ac in age_cols:
            # No rows: fall back to the profile's sample values so ages still get scanned.
            col_obj = profile.get_column(ac)
            scan_rows = rows or [{ac: v} for v in (col_obj.sample_values if col_obj else [])]
            if not scan_rows:
                continue
            age_scan = self._scan_safe_harbor_ages(scan_rows, ac)
            for idx, ag in age_scan["numeric_over_limit"]:
                age_over_limit_rows.append(f"row {idx}: {ac}={ag:g}")
            for idx, lo, hi, raw in age_scan["band_over_limit"]:
                age_band_over_limit_rows.append(f"row {idx}: {ac}='{raw}' (band {lo:g}-{hi:g} contains ages >89)")
            for idx, raw in age_scan["unparseable"]:
                age_unparseable_rows.append(f"row {idx}: {ac}='{raw}'")
            if age_over_limit_rows or age_band_over_limit_rows or age_unparseable_rows:
                age_over_limit_col = ac
                break

        all_phi_cols = list(
            dict.fromkeys(
                phi_cols
                + phi_value_cols
                + self._free_text_columns(profile)
                + ([age_over_limit_col] if age_over_limit_col else [])
            )
        )
        # Round 7 (P0.7c): 5-digit ZIP values anywhere in the sample get the
        # Safe Harbor population-rule warning appended to the gate details.
        zip_hits = self._five_digit_zip_columns(profile, rows)
        if all_phi_cols:
            detail_bits: list[str] = []
            if phi_cols:
                detail_bits.append(f"identifier column(s): {', '.join(phi_cols)}")
            if phi_value_cols:
                cats = ", ".join(f"{cat} value(s)" for cat in sorted(phi_value_hits))
                detail_bits.append(f"value-level PHI pattern(s) [{cats}] in column(s): {', '.join(phi_value_cols)}")
            free_text_cols = self._free_text_columns(profile)
            if free_text_cols:
                detail_bits.append(
                    f"free-text/notes column(s) ({', '.join(free_text_cols)}): {_FREETEXT_NOT_CERTIFIED_MSG} - "
                    "a regex PHI screen cannot clear narrative text (best LLM de-identification recall < 1.0; "
                    "institution-specific abbreviations and internal codes evade patterns); run a validated "
                    "de-identification tool and report recall before claiming Safe Harbor"
                )
            if zip_hits:
                detail_bits.append(
                    f"5-digit ZIP-shaped values in column(s) {', '.join(zip_hits)} - the Safe Harbor "
                    "20,000-population ZIP-3 rule is unimplemented in this screen; use 3-digit ZIP or "
                    "suppress geography smaller than state"
                )
            if age_over_limit_rows:
                detail_bits.append(
                    f"unaggregated age(s) >89 ({'; '.join(age_over_limit_rows[:3])}) - Safe Harbor requires "
                    "ages over 89 to be aggregated into a single 90+ category"
                )
            if age_band_over_limit_rows:
                detail_bits.append(
                    f"banded age column with a >89 top band ({'; '.join(age_band_over_limit_rows[:3])}) - Safe Harbor "
                    "applies to banded ages too: banding evades a numeric screen while still encoding >89 information; "
                    "collapse every band containing ages over 89 into the single '90+' category"
                )
            if age_unparseable_rows:
                detail_bits.append(
                    f"age column unparseable — cannot certify Safe Harbor age>89 aggregation "
                    f"({len(age_unparseable_rows)}/{age_scan['evaluated_rows'] if age_scan else 0} sampled age values "
                    f"could not be parsed, e.g. {', '.join(age_unparseable_rows[:3])}) - every unparseable age could "
                    "hide a >89 value, so the aggregation rule cannot be verified"
                )
            results.append(
                GateCheckResult(
                    gate_id="hipaa_phi_unmasked_identifier",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"HIPAA Safe Harbor PHI violation: {'; '.join(detail_bits)}. "
                        "Per 45 CFR 164.514(b)(2), drop/hash direct identifiers, reduce non-year date "
                        "elements, aggregate ages >89 into 90+, or use a Limited Data Set under a Data "
                        "Use Agreement / expert determination instead."
                    ),
                    affected_columns=all_phi_cols,
                )
            )
        elif not rows and not any(c.sample_values for c in profile.columns):
            results.append(
                GateCheckResult(
                    gate_id="hipaa_phi_unmasked_identifier",
                    passed=True,
                    severity="blocker",
                    details=(
                        "Column-name PHI screen only: no identifier column names found, but no row or "
                        "sample values were supplied, so value-level PHI and age>89 aggregation were NOT "
                        "scanned. Safe Harbor is NOT certified - re-run with sample_rows."
                    ),
                    affected_columns=[],
                )
            )
        else:
            zip_note = (
                f" HOWEVER: 5-digit ZIP-shaped values detected in column(s) {', '.join(zip_hits)} - "
                "the Safe Harbor 20,000-population ZIP-3 rule is unimplemented in this screen; "
                "use 3-digit ZIP or suppress geography smaller than state (see the "
                "hc_finding_safe_harbor_zip_population_rule warning)."
                if zip_hits
                else ""
            )
            results.append(
                GateCheckResult(
                    gate_id="hipaa_phi_unmasked_identifier",
                    passed=True,
                    severity="blocker",
                    details=(
                        f"All {self.SAFE_HARBOR_CATEGORY_COUNT}/18 HIPAA Safe Harbor identifier categories screened: "
                        "no unmasked identifier columns, no value-level SSN/phone/email/IP patterns, "
                        "and no unaggregated ages >89 detected (age>89 aggregation screen certified: "
                        "no unparseable age values, no >89 age bands)." + zip_note
                    ),
                    affected_columns=list(zip_hits.keys()) if zip_hits else [],
                )
            )

        # ------------------------------------------------------------------
        # Gate 2: Discharge / Post-Outcome Target Leakage Blocker
        # ------------------------------------------------------------------
        leakage_cols = find_cols(self.LEAKAGE_COLUMN_PATTERNS + ("dod",), self.LEAKAGE_COLUMN_PATTERNS)
        if leakage_cols:
            results.append(
                GateCheckResult(
                    gate_id="discharge_post_outcome_leakage",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Post-outcome clinical target leakage detected in column(s): {', '.join(leakage_cols)}. "
                        "These fields are recorded at/after outcome determination and leak mortality or readmission."
                    ),
                    affected_columns=leakage_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="discharge_post_outcome_leakage",
                    passed=True,
                    severity="blocker",
                    details="No post-discharge disposition or mortality leakage columns detected.",
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 3: Physiological Vital Sign Impossibility Blocker
        # ------------------------------------------------------------------
        hr_cols = find_cols(("heart_rate", "hr", "pulse_rate"), ("heart_rate",))
        spo2_cols = find_cols(("spo2", "o2sat", "oxygen_saturation"), ("spo2", "o2sat"))
        sbp_cols = find_cols(("systolic_bp", "sbp", "sys_bp"), ("systolic_bp", "sbp"))
        dbp_cols = find_cols(("diastolic_bp", "dbp", "dia_bp"), ("diastolic_bp", "dbp"))
        temp_cols = find_cols(("temp_c", "temp", "temperature_c", "body_temp_c"), ("temp_c",))
        rr_cols = find_cols(("resp_rate", "resp", "respiratory_rate", "rr"), ("resp_rate", "respiratory_rate"))
        age_cols = [c.name for c in profile.columns if is_age_column(c.name)]

        vital_violations: list[str] = []
        affected_vitals: list[str] = []

        for idx, r in enumerate(rows):
            if hr_cols:
                hr = self._to_float(r.get(hr_cols[0]))
                if hr is not None and (hr <= 0.0 or hr > 300.0):
                    vital_violations.append(f"row {idx}: {hr_cols[0]}={hr} outside (0, 300]")
                    affected_vitals.append(hr_cols[0])
            if spo2_cols:
                sp = self._to_float(r.get(spo2_cols[0]))
                if sp is not None and (sp <= 0.0 or sp > 100.0):
                    vital_violations.append(f"row {idx}: {spo2_cols[0]}={sp} outside (0, 100]")
                    affected_vitals.append(spo2_cols[0])
            if sbp_cols and dbp_cols:
                sbp = self._to_float(r.get(sbp_cols[0]))
                dbp = self._to_float(r.get(dbp_cols[0]))
                if sbp is not None and (sbp <= 0.0 or sbp > 350.0):
                    vital_violations.append(f"row {idx}: {sbp_cols[0]}={sbp} implausible")
                    affected_vitals.append(sbp_cols[0])
                if dbp is not None and (dbp <= 0.0 or dbp > 250.0):
                    vital_violations.append(f"row {idx}: {dbp_cols[0]}={dbp} implausible")
                    affected_vitals.append(dbp_cols[0])
                if sbp is not None and dbp is not None and sbp <= dbp:
                    vital_violations.append(
                        f"row {idx}: {sbp_cols[0]} ({sbp}) <= {dbp_cols[0]} ({dbp}) inverted blood pressure"
                    )
                    affected_vitals.extend([sbp_cols[0], dbp_cols[0]])
            elif sbp_cols:
                sbp = self._to_float(r.get(sbp_cols[0]))
                if sbp is not None and (sbp <= 0.0 or sbp > 350.0):
                    vital_violations.append(f"row {idx}: {sbp_cols[0]}={sbp} implausible")
                    affected_vitals.append(sbp_cols[0])
            if temp_cols:
                tc = self._to_float(r.get(temp_cols[0]))
                if tc is not None and (tc < 20.0 or tc > 46.0):
                    vital_violations.append(f"row {idx}: {temp_cols[0]}={tc}C outside [20, 46]")
                    affected_vitals.append(temp_cols[0])
            if rr_cols:
                rr = self._to_float(r.get(rr_cols[0]))
                if rr is not None and (rr <= 0.0 or rr > 120.0):
                    vital_violations.append(f"row {idx}: {rr_cols[0]}={rr} outside (0, 120]")
                    affected_vitals.append(rr_cols[0])
            if age_cols:
                ag = self._to_float(r.get(age_cols[0]))
                if ag is not None and (ag <= 0.0 or ag > 120.0):
                    vital_violations.append(f"row {idx}: {age_cols[0]}={ag} outside plausible human age (0, 120]")
                    affected_vitals.append(age_cols[0])

        affected_vitals = list(dict.fromkeys(affected_vitals))
        if vital_violations:
            results.append(
                GateCheckResult(
                    gate_id="physiological_vital_sign_impossibility",
                    passed=False,
                    severity="blocker",
                    details=(
                        f"Physiological vital sign impossibility detected ({len(vital_violations)} violation(s)): "
                        f"{'; '.join(vital_violations[:4])}."
                    ),
                    affected_columns=affected_vitals,
                )
            )
        else:
            all_v_cols = list(dict.fromkeys(hr_cols + spo2_cols + sbp_cols + dbp_cols + temp_cols + rr_cols))
            results.append(
                GateCheckResult(
                    gate_id="physiological_vital_sign_impossibility",
                    passed=True,
                    severity="blocker",
                    details="All inspected vital sign measurements obey biological plausibility bounds.",
                    affected_columns=all_v_cols,
                )
            )

        # ------------------------------------------------------------------
        # Gate 4: Patient-Level GroupKFold Enforcement across Multiple Encounters
        # ------------------------------------------------------------------
        pat_cols = find_cols(
            ("patient_id", "subject_id", "beneficiary_id", "patient_nbr", "desynpuf_id"),
            ("patient_id", "subject_id", "beneficiary_id", "patient_nbr", "desynpuf_id"),
        )
        if pat_cols:
            p_col = pat_cols[0]
            p_schema = profile.get_column(p_col)
            has_repeats = False
            if rows:
                seen_pats = [
                    str(r.get(p_col)).strip()
                    for r in rows
                    if r.get(p_col) is not None and str(r.get(p_col)).strip().lower() not in _NULL_STRINGS
                ]
                if len(seen_pats) > len(set(seen_pats)):
                    has_repeats = True
            if p_schema and profile.row_count > 1 and 0 < p_schema.unique_count < profile.row_count:
                has_repeats = True

            if has_repeats:
                results.append(
                    GateCheckResult(
                        gate_id="patient_level_group_kfold_enforcement",
                        passed=False,
                        severity="warning",
                        details=(
                            f"Repeated patient identifier `{p_col}` detected across multiple encounters/timestamps. "
                            f"Random train/test splitting is prohibited; enforce GroupKFold(groups='{p_col}')."
                        ),
                        affected_columns=[p_col],
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="patient_level_group_kfold_enforcement",
                        passed=True,
                        severity="warning",
                        details=f"Patient identifier `{p_col}` is unique per row in sample; still group by `{p_col}` in production CV.",
                        affected_columns=[p_col],
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="patient_level_group_kfold_enforcement",
                    passed=True,
                    severity="info",
                    details="No explicit patient_id/subject_id column present.",
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 5: Informative Missingness in Lab Orders Check
        # Round 5: '?' (the standard UCI missing marker) now counts as missing,
        # so CKD-style panels (wbcc 26.5% '?') stop reporting 0.0% missingness;
        # order-COUNT columns (num_lab_procedures) are no longer mis-scanned as
        # lab values via the 'lab_' substring.
        # ------------------------------------------------------------------
        lab_cols = self._lab_value_columns(profile)
        missing_lab_cols: list[str] = []
        for lc in lab_cols:
            c_schema = profile.get_column(lc)
            if c_schema and c_schema.null_ratio > 0.0:
                missing_lab_cols.append(lc)
            elif rows and any(self._is_missing_cell(r.get(lc)) for r in rows):
                missing_lab_cols.append(lc)

        if missing_lab_cols:
            results.append(
                GateCheckResult(
                    gate_id="informative_missingness_lab_orders",
                    passed=False,
                    severity="info",
                    details=(
                        f"Informative missingness detected in clinical lab column(s) ({', '.join(missing_lab_cols)}), "
                        "counting null, 'NA'/'None' and '?' sentinel cells as not-ordered. "
                        "Preserve binary `_is_ordered` flags and `hours_since_last_lab` features before causal imputation."
                    ),
                    affected_columns=missing_lab_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="informative_missingness_lab_orders",
                    passed=True,
                    severity="info",
                    details="No missing lab values requiring informative-missingness indicator extraction in sample.",
                    affected_columns=lab_cols,
                )
            )

        # ------------------------------------------------------------------
        # Gate 6: Upcoding / Unbundling & Claims Financial Integrity Check
        # ------------------------------------------------------------------
        billed_cols = find_cols(("billed_amount", "charge_amount", "submitted_charge"), ("billed_amount", "submitted_charge"))
        allowed_cols = find_cols(("allowed_amount", "medicare_allowed"), ("allowed_amount",))
        paid_cols = find_cols(("paid_amount", "reimbursement_amount", "net_paid"), ("paid_amount",))
        # Pre-labeled upcoding/unbundling/DRG-creep flag columns are vendor labels, not
        # evidence: parroting them as anomalies is circular (the harness would merely
        # re-read the injected answer key). They are reported as UNVERIFIED labels; the
        # independent detection lives in the CMS claims finding (peer-group Z-scores,
        # same-day cluster scan) and the financial ceiling checks below.
        upcode_cols = find_cols(("upcoding_flag", "unbundling_flag", "drg_creep_flag"), ("upcoding", "unbundling"))

        claims_anomalies: list[str] = []
        affected_claims: list[str] = []

        for idx, r in enumerate(rows):
            b_val = self._to_float(r.get(billed_cols[0])) if billed_cols else None
            a_val = self._to_float(r.get(allowed_cols[0])) if allowed_cols else None
            p_val = self._to_float(r.get(paid_cols[0])) if paid_cols else None

            if b_val is not None and b_val < 0:
                claims_anomalies.append(f"row {idx}: negative {billed_cols[0]}={b_val}")
                affected_claims.append(billed_cols[0])
            if b_val is not None and a_val is not None and a_val > b_val + 0.01:
                claims_anomalies.append(
                    f"row {idx}: {allowed_cols[0]} ({a_val}) > {billed_cols[0]} ({b_val})"
                )
                affected_claims.extend([allowed_cols[0], billed_cols[0]])
            if a_val is not None and p_val is not None and p_val > a_val + 0.01:
                claims_anomalies.append(
                    f"row {idx}: {paid_cols[0]} ({p_val}) > {allowed_cols[0]} ({a_val})"
                )
                affected_claims.extend([paid_cols[0], allowed_cols[0]])

        affected_claims = list(dict.fromkeys(affected_claims))
        if claims_anomalies:
            results.append(
                GateCheckResult(
                    gate_id="claims_upcoding_or_allowed_exceeds_billed",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Medical claims billing integrity anomaly in {len(claims_anomalies)} case(s): "
                        f"{'; '.join(claims_anomalies[:3])}."
                    ),
                    affected_columns=affected_claims,
                )
            )
        else:
            flag_note = ""
            if upcode_cols:
                flag_note = (
                    f" Pre-labeled integrity flag column(s) present ({', '.join(upcode_cols)}): treat as "
                    "UNVERIFIED vendor labels and confirm with independent (provider_npi, specialty) "
                    "peer-group Z-score and same-day unbundling audits - do not parrot them as ground truth."
                )
            results.append(
                GateCheckResult(
                    gate_id="claims_upcoding_or_allowed_exceeds_billed",
                    passed=True,
                    severity="warning",
                    details=(
                        "Claims financial ceiling (0 <= Paid <= Allowed <= Billed) holds on all sampled rows."
                        + flag_note
                    ),
                    affected_columns=list(dict.fromkeys(billed_cols + allowed_cols + paid_cols + upcode_cols)),
                )
            )

        # ------------------------------------------------------------------
        # Gate 7 (typed promotion, H2): Survival Right-Censoring Analysis Mandate.
        # Semantic detection - NOT limited to literal censor* column names:
        #   (1) explicit censor flag columns, (2) (survival/follow-up time + 0/1 event)
        #   pairs where event=0 rows are censored, (3) ongoing-stay date logic
        #   (admission present while discharge is missing at the data cut).
        # ------------------------------------------------------------------
        censor_sig = self._detect_censoring_signals(profile, rows)
        if censor_sig and censor_sig["censored_row_count"] > 0:
            rate_pct = (
                round((censor_sig["censored_row_count"] / censor_sig["evaluated_rows"]) * 100.0, 2)
                if censor_sig["evaluated_rows"]
                else 0.0
            )
            results.append(
                GateCheckResult(
                    gate_id="survival_right_censoring_analysis_mandate",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Right-censoring detected via {censor_sig['detection_method']}: "
                        f"{censor_sig['censored_row_count']}/{censor_sig['evaluated_rows']} "
                        f"({rate_pct:.1f}%) records are ongoing/lost-to-follow-up whose future events are "
                        "unobserved at the data cut. Labeling them as outcome-negative events critically "
                        "biases binary classifiers. Remediation: analyze time-to-event with Kaplan-Meier / "
                        "Cox proportional hazards (Fine-Gray for competing risks such as post-discharge death); "
                        "never treat censored stays as non-events."
                    ),
                    affected_columns=censor_sig["indicator_columns"],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="survival_right_censoring_analysis_mandate",
                    passed=True,
                    severity="warning",
                    details=(
                        "No right-censoring signals: no censor flag columns, no event/time pairs with "
                        "unobserved events, and no open admission-without-discharge rows detected."
                    ),
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 8 (typed promotion, H2): Class-Imbalance Metric Mandate.
        # Detected from ACTUAL target value counts (any complete 0/1 column with
        # n >= 8 and minority share <= 10%), not from column-name triggers.
        # ------------------------------------------------------------------
        binary_cols = self._binary_outcome_columns(profile, rows, min_rows=8)
        imbalanced_outcomes: dict[str, dict[str, Any]] = {}
        for bname, bvals in binary_cols.items():
            n_pos = sum(bvals)
            n_rows = len(bvals)
            pos_rate = n_pos / n_rows
            minority_rate = min(pos_rate, 1.0 - pos_rate)
            if 0.0 < minority_rate <= 0.10:
                imbalanced_outcomes[bname] = {
                    "positive_rate_pct": round(pos_rate * 100.0, 2),
                    "minority_class_pct": round(minority_rate * 100.0, 2),
                    "n_positive": int(n_pos),
                    "n_rows": n_rows,
                }
        if imbalanced_outcomes:
            results.append(
                GateCheckResult(
                    gate_id="class_imbalance_metric_mandate",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Severe class imbalance detected from actual value counts in binary outcome "
                        f"column(s) {', '.join(imbalanced_outcomes)} (minority share <= 10%): plain accuracy "
                        "and ROC-AUC will be optimistically misleading at real clinical prevalence. "
                        "Remediation: evaluate with PR-AUC / average precision and Brier-calibrated "
                        "probabilities under patient-grouped CV; use stratified sampling or focal loss."
                    ),
                    affected_columns=list(imbalanced_outcomes),
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="class_imbalance_metric_mandate",
                    passed=True,
                    severity="warning",
                    details=(
                        "No severely imbalanced binary outcome columns (minority share <= 10%, n >= 8) "
                        "detected from actual value counts."
                    ),
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 9 (new, H2): Outcome Calibration Metric Mandate (Van Calster 2019 /
        # TRIPOD+AI): when a risk-score/probability column meets a binary outcome,
        # require Brier score, ECE, and calibration slope/intercept reporting.
        # NOTE: Hosmer-Lemeshow is intentionally NOT recommended (uninformative
        # p-value; see BMC Medicine 2019;17:230).
        # ------------------------------------------------------------------
        prob_cols = self._probability_columns(profile, rows)
        calibration_failures: list[dict[str, Any]] = []
        calibration_notes: list[str] = []
        power_audit: dict[str, Any] | None = None
        if prob_cols and binary_cols and len(rows) >= 8:
            # Calibration slope/intercept estimation needs events on BOTH sides
            # (>= 3 positives and >= 3 negatives) to be statistically meaningful.
            pairable = [c for c, vals in binary_cols.items() if 3 <= sum(vals) <= len(vals) - 3]
            outcome_col = next(
                (
                    c
                    for c in pairable
                    if any(h in c.lower() for h in ("outcome", "label", "mortality", "readmit", "fraud", "sepsis", "stroke", "death", "expire", "censor", "flag", "critical", "no_show"))
                ),
                pairable[0] if pairable else None,
            )
            if outcome_col is not None:
                y_vals = binary_cols[outcome_col]
                # Round 7 (P1.7): power audit for the (score, outcome) pair -
                # bootstrap AUROC CI, n_pos<20 flag, events-per-variable screen.
                power_audit = self._calibration_power_audit(
                    profile, rows, outcome_col, prob_cols, y_vals
                )
                for pc in prob_cols:
                    p_vals = [self._to_float(r.get(pc)) for r in rows]
                    if any(v is None for v in p_vals):
                        continue
                    cal = self._calibration_metrics([float(v) for v in p_vals], y_vals)
                    entry = {
                        "probability_column": pc,
                        "outcome_column": outcome_col,
                        **cal,
                        "auc_bootstrap": power_audit.get("auc_bootstrap_by_column", {}).get(pc),
                    }
                    if cal["miscalibration_reasons"]:
                        calibration_failures.append(entry)
                    else:
                        oe_txt = (
                            f", O/E={cal['observed_expected_ratio']}"
                            if cal["observed_expected_ratio"] is not None
                            else ""
                        )
                        calibration_notes.append(
                            f"{pc} vs {outcome_col}: Brier={cal['brier_score']}, "
                            f"ECE={cal['expected_calibration_error']}, slope={cal['calibration_slope']}"
                            f"{oe_txt}"
                        )
        epv_breach = bool(power_audit and power_audit.get("epv_lt_10"))
        if calibration_failures or epv_breach:
            first = calibration_failures[0] if calibration_failures else None
            if first is not None:
                slope_txt = (
                    f"calibration slope={first['calibration_slope']} (target 1.0)"
                    if first["calibration_slope"] is not None
                    else "calibration slope not estimable (separated design)"
                )
                if first["calibration_slope"] is not None and not first.get(
                    "calibration_slope_event_floor_met", True
                ):
                    slope_txt += (
                        " - reported as descriptive only, below the >=100/100 event floor where "
                        "slope estimates are meaningful (Van Calster 2019 / TRIPOD+AI)"
                    )
                oe = first.get("observed_expected_ratio")
                oe_txt = (
                    f", O/E={oe} (95% CI [{first.get('observed_expected_ci_low')}, "
                    f"{first.get('observed_expected_ci_high')}])"
                    if oe is not None
                    else ""
                )
                failure_text = (
                    f"Miscalibrated risk score(s) detected: {first['probability_column']} vs "
                    f"{first['outcome_column']} - Brier={first['brier_score']}, "
                    f"ECE={first['expected_calibration_error']}, "
                    f"{slope_txt}{oe_txt}; "
                    f"reasons: {'; '.join(first['miscalibration_reasons'])}. "
                )
            else:
                failure_text = "Calibration metrics are within tolerance, but the model is underpowered. "
            power_text = (
                " Power audit: " + self._format_power_audit(power_audit)
                if power_audit is not None
                else ""
            )
            results.append(
                GateCheckResult(
                    gate_id="outcome_calibration_metric_mandate",
                    passed=False,
                    severity="warning",
                    details=(
                        failure_text
                        + "Remediation: report calibration-in-the-large intercept (target 0), calibration "
                        "slope (target 1) with its SE, the O/E ratio with a 95% CI, a flexible "
                        "calibration curve, and the Brier score; recalibrate with isotonic/Platt scaling. "
                        "Respect the event floors (slope/intercept validated only at >=100 events AND "
                        ">=100 non-events, flexible curves at >=200/200 - Van Calster 2019 / TRIPOD+AI "
                        "minimums): below a floor the slope/intercept are descriptive only and the "
                        "flexible curve is suppressed. Do NOT use the Hosmer-Lemeshow test (uninformative; "
                        "Van Calster 2019) and never judge usefulness from AUROC alone (Epic Sepsis Model: "
                        "AUROC 0.63, 67% of sepsis missed, alerts on 18% of hospitalizations)."
                        + power_text
                    ),
                    affected_columns=sorted(
                        {
                            c
                            for f in calibration_failures
                            for c in (f["probability_column"], f["outcome_column"])
                        }
                        | (
                            {power_audit["outcome_column"]} if power_audit and epv_breach and "outcome_column" in power_audit else set()
                        )
                    ),
                    evidence={
                        "miscalibrated_pairs": calibration_failures,
                        "power_audit": power_audit,
                    },
                )
            )
        else:
            note = (
                " ".join(calibration_notes)
                if calibration_notes
                else "no risk-score/probability column paired with a complete binary outcome"
            )
            power_text = (
                " Power audit: " + self._format_power_audit(power_audit)
                if power_audit is not None
                else ""
            )
            results.append(
                GateCheckResult(
                    gate_id="outcome_calibration_metric_mandate",
                    passed=True,
                    severity="warning",
                    details=(
                        "Calibration mandate satisfied in sample: " + note + ". "
                        "Report calibration-in-the-large intercept (target 0), calibration slope (target 1) "
                        "with its SE, the O/E ratio with a 95% CI, a flexible calibration curve, and Brier "
                        "score per Van Calster 2019; respect the event floors (slope >=100/100, flexible "
                        "curves >=200/200) and avoid the Hosmer-Lemeshow test." + power_text
                    ),
                    affected_columns=[],
                    evidence={"power_audit": power_audit},
                )
            )

        # ------------------------------------------------------------------
        # Gate 10 (Round 7, P1.6): Temporal Validation Mandate. Full (month-or-
        # finer) timestamps -> chronological split + calibration-over-time
        # mandated; Safe-Harbor year-only dates -> the dataset is labeled
        # "no temporal validity evidence" (label, not pass).
        # ------------------------------------------------------------------
        temporal_scan = self._temporal_column_scan(profile, rows)
        if temporal_scan["full"]:
            results.append(
                GateCheckResult(
                    gate_id="temporal_validation_mandate",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Timestamp column(s) {', '.join(temporal_scan['full'])} carry month-or-finer dates: "
                        "temporal validation is mandated - use a chronological (time-ordered) split (train on "
                        "earlier periods, test on later ones) instead of random k-fold, and report "
                        "calibration-over-time (Brier score and calibration slope per time slice) because "
                        "calibration drifts before AUROC does. Random splits over timestamped clinical data "
                        "overstate performance; do not report pooled random-split metrics alone."
                    ),
                    affected_columns=list(temporal_scan["full"]),
                    evidence={
                        "full_timestamp_columns": temporal_scan["full"],
                        "year_only_columns": temporal_scan["year_only"],
                        "distinct_time_values_by_column": temporal_scan["distinct_values_by_column"],
                    },
                )
            )
        elif temporal_scan["year_only"]:
            results.append(
                GateCheckResult(
                    gate_id="temporal_validation_mandate",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Year-only date column(s) {', '.join(temporal_scan['year_only'])} (Safe-Harbor-stripped "
                        "to year granularity): no temporal validity evidence - chronological (time-ordered) "
                        "splits and calibration-over-time cannot be produced from year-only dates, so reported "
                        "performance carries no temporal validity evidence. This is a limitation label, not a "
                        "pass: never claim temporal robustness from year-only data."
                    ),
                    affected_columns=list(temporal_scan["year_only"]),
                    evidence={
                        "full_timestamp_columns": [],
                        "year_only_columns": temporal_scan["year_only"],
                        "distinct_year_values_by_column": temporal_scan["distinct_values_by_column"],
                    },
                )
            )
        elif temporal_scan["unparseable_candidates"]:
            results.append(
                GateCheckResult(
                    gate_id="temporal_validation_mandate",
                    passed=True,
                    severity="warning",
                    details=(
                        f"Temporal-named column(s) {', '.join(temporal_scan['unparseable_candidates'])} carry "
                        "no parseable, orderable dates in the sample (durations, counts, or constant values): "
                        "the chronological-split mandate is not triggered and no temporal claim is made."
                    ),
                    affected_columns=list(temporal_scan["unparseable_candidates"]),
                    evidence={"unparseable_candidates": temporal_scan["unparseable_candidates"]},
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="temporal_validation_mandate",
                    passed=True,
                    severity="warning",
                    details=(
                        "No timestamp columns detected: the chronological-split + calibration-over-time "
                        "mandate is not triggered for this dataset shape."
                    ),
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 11 (Round 7, L09 F1-F2): Clinician-Action Proxy Feature Gate.
        # Order/treatment-derived columns (*_order*, antibiotic*, culture*,
        # lactate*, vasopressor*, iv_fluid*) on a sepsis/deterioration/
        # mortality target leak the clinician's own suspicion (Epic Sepsis
        # Model: AUROC 0.63 external vs 0.76-0.83 claimed; worse still when
        # scored before treatment indicators - Kamran, NEJM AI 2024).
        # ------------------------------------------------------------------
        proxy_scan = self._clinician_action_proxy_scan(profile, rows)
        if proxy_scan["target_column"] and proxy_scan["proxy_columns"]:
            proxy_cols = proxy_scan["proxy_columns"]
            target_col = proxy_scan["target_column"]
            results.append(
                GateCheckResult(
                    gate_id="clinician_action_proxy_feature",
                    passed=False,
                    severity="warning",
                    details=(
                        "clinician-action proxy features — re-score before first order; AUROC inflated "
                        f"(Epic 0.63 external): column(s) {', '.join(proxy_cols)} are order/treatment-derived "
                        f"(patterns *_order*, antibiotic*, culture*, lactate*, vasopressor*, iv_fluid*) "
                        f"accompanying target `{target_col}`. Sepsis-3 onset is itself defined from culture + "
                        "antibiotic orders, so order features leak by construction (Kamran et al., NEJM AI "
                        "2024: Epic Sepsis Model AUROC 0.62 overall, dropping further when only pre-"
                        "recognition scores count; external validation 0.63 vs 0.76-0.83 claimed - Wong et "
                        "al., JAMA Intern Med 2021). Discrimination from these features reflects the "
                        "clinician's suspicion, not the model's."
                    ),
                    affected_columns=[target_col] + list(proxy_cols),
                    evidence={
                        "target_column": target_col,
                        "proxy_columns": proxy_cols,
                        "matched_patterns": ["*_order*", "antibiotic*", "culture*", "lactate*", "vasopressor*", "iv_fluid*"],
                    },
                )
            )
        elif proxy_scan["target_column"]:
            results.append(
                GateCheckResult(
                    gate_id="clinician_action_proxy_feature",
                    passed=True,
                    severity="warning",
                    details=(
                        f"Target `{proxy_scan['target_column']}` detected but no order/treatment-derived "
                        "columns (*_order*, antibiotic*, culture*, lactate*, vasopressor*, iv_fluid*) are "
                        "present: no clinician-action proxy leakage in this feature set."
                    ),
                    affected_columns=[proxy_scan["target_column"]],
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="clinician_action_proxy_feature",
                    passed=True,
                    severity="warning",
                    details=(
                        "No sepsis/deterioration/mortality-like target detected: the clinician-action "
                        "proxy screen is not applicable."
                    ),
                    affected_columns=[],
                )
            )

        return results

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[DomainFinding]:
        """Execute quantitative clinical, PhysioNet Shock Index, lab informative missingness, and CMS claims audits."""
        rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
        findings: list[DomainFinding] = []

        def find_cols(exact_names: tuple[str, ...], substrings: tuple[str, ...] = ()) -> list[str]:
            matched: list[str] = []
            for col in profile.columns:
                cl = col.name.lower()
                if cl in exact_names or any(s in cl for s in substrings):
                    matched.append(col.name)
            return matched

        hr_cols = find_cols(("heart_rate", "hr", "pulse_rate"), ("heart_rate",))
        sbp_cols = find_cols(("systolic_bp", "sbp", "sys_bp"), ("systolic_bp", "sbp"))
        dbp_cols = find_cols(("diastolic_bp", "dbp", "dia_bp"), ("diastolic_bp", "dbp"))
        map_cols = find_cols(("map", "mean_arterial_pressure"), ("mean_arterial",))
        spo2_cols = find_cols(("spo2", "o2sat", "oxygen_saturation"), ("spo2", "o2sat"))
        rr_cols = find_cols(("resp_rate", "resp", "respiratory_rate", "rr"), ("resp_rate", "respiratory_rate"))
        pat_cols = find_cols(
            ("patient_id", "subject_id", "beneficiary_id", "patient_nbr", "desynpuf_id"),
            ("patient_id", "subject_id", "beneficiary_id", "patient_nbr", "desynpuf_id"),
        )

        # ------------------------------------------------------------------
        # 1. PhysioNet Sepsis Shock Index (HR / SBP) & qSOFA / NEWS2 Deterioration Scan
        # ------------------------------------------------------------------
        if rows and (hr_cols or sbp_cols or spo2_cols or rr_cols):
            hr_col = hr_cols[0] if hr_cols else None
            sbp_col = sbp_cols[0] if sbp_cols else None
            dbp_col = dbp_cols[0] if dbp_cols else None
            map_col = map_cols[0] if map_cols else None
            sp_col = spo2_cols[0] if spo2_cols else None
            rr_col = rr_cols[0] if rr_cols else None
            p_col = pat_cols[0] if pat_cols else None

            shock_indices: list[float] = []
            high_shock_patients: list[str] = []
            hypotension_count = 0
            tachypnea_count = 0
            hypoxia_count = 0

            for idx, r in enumerate(rows):
                pid = str(r.get(p_col) or f"row_{idx}").strip()
                hr_val = self._to_float(r.get(hr_col)) if hr_col else None
                sbp_val = self._to_float(r.get(sbp_col)) if sbp_col else None
                dbp_val = self._to_float(r.get(dbp_col)) if dbp_col else None
                map_val = self._to_float(r.get(map_col)) if map_col else None
                sp_val = self._to_float(r.get(sp_col)) if sp_col else None
                rr_val = self._to_float(r.get(rr_col)) if rr_col else None

                if map_val is None and sbp_val is not None and dbp_val is not None and sbp_val > 0 and dbp_val > 0:
                    map_val = (sbp_val + 2.0 * dbp_val) / 3.0

                if hr_val is not None and sbp_val is not None and sbp_val > 0:
                    si = round(hr_val / sbp_val, 4)
                    shock_indices.append(si)
                    if si >= 0.90:
                        high_shock_patients.append(f"{pid}(SI={si:.2f})")

                if (sbp_val is not None and 0 < sbp_val <= 100.0) or (map_val is not None and 0 < map_val < 65.0):
                    hypotension_count += 1
                if rr_val is not None and rr_val >= 22.0:
                    tachypnea_count += 1
                if sp_val is not None and 0 < sp_val < 92.0:
                    hypoxia_count += 1

            max_si = round(max(shock_indices), 4) if shock_indices else 0.0
            mean_si = round(sum(shock_indices) / len(shock_indices), 4) if shock_indices else 0.0
            is_critical = len(high_shock_patients) > 0 or hypotension_count > 0 or hypoxia_count > 0

            findings.append(
                DomainFinding(
                    finding_id="hc_finding_shock_index_and_acuity",
                    title="PhysioNet Sepsis Shock Index (HR / SBP) & qSOFA / NEWS2 Acute Deterioration Scan",
                    severity="critical" if len(high_shock_patients) > 0 else ("warning" if is_critical else "insight"),
                    metric_name="shock_index_and_qsofa_deterioration",
                    metric_value={
                        "evaluated_rows": len(rows),
                        "mean_shock_index": mean_si,
                        "max_shock_index": max_si,
                        "shock_index_ge_0_90_count": len(high_shock_patients),
                        "high_shock_patients": high_shock_patients[:10],
                        "hypotension_sbp_le_100_count": hypotension_count,
                        "tachypnea_resp_ge_22_count": tachypnea_count,
                        "hypoxia_spo2_lt_92_count": hypoxia_count,
                    },
                    interpretation=(
                        f"Hemodynamic acuity scan across {len(rows)} row(s): Mean Shock Index={mean_si:.2f} "
                        f"(Max={max_si:.2f}), Shock Index >= 0.90 count={len(high_shock_patients)}, "
                        f"qSOFA Hypotension (SBP<=100/MAP<65)={hypotension_count}, "
                        f"Tachypnea (Resp>=22)={tachypnea_count}, Hypoxia (SpO2<92%)={hypoxia_count}."
                    ),
                    recommended_action=(
                        "Include Shock Index (HR/SBP), MAP, and rolling 6h qSOFA/NEWS2 deltas as top early-warning features."
                    ),
                    affected_columns=[c for c in (hr_col, sbp_col, dbp_col, map_col, sp_col, rr_col) if c],
                )
            )

        # ------------------------------------------------------------------
        # 2. Informative Missingness Lab Ordering Rate Analysis
        # Round 5: sentinel-aware ('?', 'NA', 'None' count as not-ordered) and
        # lab-value vocabulary (order-count columns excluded; max_glu_serum /
        # A1Cresult / rbc / wbcc style panels included).
        # ------------------------------------------------------------------
        lab_cols = self._lab_value_columns(profile)
        outcome_cols = find_cols(
            ("sepsis_label", "sepsislabel", "hospital_expire_flag", "mortality", "readmission_30d", "is_readmitted"),
            ("sepsis", "mortality", "expire_flag", "readmission"),
        )
        if lab_cols and rows:
            out_col = outcome_cols[0] if outcome_cols else None
            lab_missing_pct: dict[str, float] = {}
            lab_order_rate_pos: dict[str, float] = {}
            lab_order_rate_neg: dict[str, float] = {}

            pos_rows = [
                r for r in rows if out_col and self._to_float(r.get(out_col)) == 1.0
            ]
            neg_rows = [
                r for r in rows if out_col and self._to_float(r.get(out_col)) == 0.0
            ]

            for lc in lab_cols:
                missing_cnt = sum(1 for r in rows if self._is_missing_cell(r.get(lc)))
                lab_missing_pct[lc] = round((missing_cnt / len(rows)) * 100.0, 2)
                if pos_rows:
                    ord_pos = sum(1 for r in pos_rows if not self._is_missing_cell(r.get(lc)))
                    lab_order_rate_pos[lc] = round((ord_pos / len(pos_rows)) * 100.0, 2)
                if neg_rows:
                    ord_neg = sum(1 for r in neg_rows if not self._is_missing_cell(r.get(lc)))
                    lab_order_rate_neg[lc] = round((ord_neg / len(neg_rows)) * 100.0, 2)

            any_missing = any(pct > 0.0 for pct in lab_missing_pct.values())
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_informative_missingness_labs",
                    title="Informative Missingness & High-Acuity Lab Ordering Rate Analysis",
                    severity="warning" if any_missing else "insight",
                    metric_name="lab_missingness_and_order_rate_pct",
                    metric_value={
                        "lab_missing_pct": lab_missing_pct,
                        "outcome_positive_order_rate_pct": lab_order_rate_pos,
                        "outcome_negative_order_rate_pct": lab_order_rate_neg,
                        "sentinel_markers_treated_as_missing": sorted(_EXPLICIT_SENTINEL_MARKERS),
                    },
                    interpretation=(
                        f"Lab panel missingness scan across {', '.join(lab_cols)}: missingness={lab_missing_pct}. "
                        + (
                            f"Order rate in positive vs negative `{out_col}`: pos={lab_order_rate_pos} vs neg={lab_order_rate_neg}."
                            if out_col and (pos_rows or neg_rows)
                            else "Selective lab ordering reflects clinician suspicion (MNAR)."
                        )
                    ),
                    recommended_action=(
                        "Construct binary `<lab>_is_ordered` indicators and `hours_since_last_<lab>` features prior to causal forward-fill."
                    ),
                    affected_columns=lab_cols + ([out_col] if out_col else []),
                )
            )

        # ------------------------------------------------------------------
        # 3. Longitudinal Multi-Encounter Patient Overlap & Readmission Audit
        # ------------------------------------------------------------------
        if pat_cols and rows:
            p_col = pat_cols[0]
            pat_ids = [
                str(r.get(p_col)).strip()
                for r in rows
                if r.get(p_col) is not None and str(r.get(p_col)).strip().lower() not in _NULL_STRINGS
            ]
            unique_pats = len(set(pat_ids))
            total_rows = len(rows)
            overlap_ratio = round(1.0 - (unique_pats / total_rows), 4) if total_rows > 0 else 0.0

            readm_cols = find_cols(("readmission_30d", "is_readmitted"), ("readmission", "readmitted"))
            readm_rate: float | None = None
            readm_class_dist: dict[str, int] | None = None
            if readm_cols:
                rc = readm_cols[0]
                r_vals = [self._to_float(r.get(rc)) for r in rows]
                valid_r = [v for v in r_vals if v is not None]
                if valid_r:
                    readm_rate = round((sum(1 for v in valid_r if v > 0) / len(valid_r)) * 100.0, 2)
                else:
                    # Round 5: string readmission targets (UCI diabetes-130 uses
                    # '<30'/'>30'/'NO') previously produced readm_rate=None; the
                    # '<30' class IS the 30-day readmission share.
                    class_hits = {"<30": 0, ">30": 0, "no": 0}
                    total_cls = 0
                    for r in rows:
                        rv = r.get(rc)
                        if rv is None:
                            continue
                        s = str(rv).strip().lower()
                        total_cls += 1
                        if s in class_hits:
                            class_hits[s] += 1
                    if total_cls and any(class_hits.values()):
                        readm_class_dist = {k: v for k, v in class_hits.items() if v}
                        readm_rate = round(class_hits["<30"] * 100.0 / total_cls, 2)

            findings.append(
                DomainFinding(
                    finding_id="hc_finding_longitudinal_patient_overlap",
                    title="Longitudinal Multi-Encounter Patient Overlap & Readmission Density Audit",
                    severity="warning" if overlap_ratio > 0.0 else "insight",
                    metric_name="patient_encounter_overlap_ratio",
                    metric_value={
                        "total_rows": total_rows,
                        "unique_patients": unique_pats,
                        "repeat_encounter_overlap_ratio": overlap_ratio,
                        "readmission_30d_rate_pct": readm_rate,
                        **(
                            {"readmitted_class_distribution": readm_class_dist}
                            if readm_class_dist is not None
                            else {}
                        ),
                    },
                    interpretation=(
                        f"Dataset contains {total_rows} encounter/telemetry rows across {unique_pats} unique `{p_col}` "
                        f"entities (repeat-row overlap ratio={overlap_ratio:.1%})"
                        + (f", 30-day readmission rate={readm_rate:.1f}%." if readm_rate is not None else ".")
                        + (
                            f" Readmission target `{readm_cols[0]}` is multi-class ({readm_class_dist}); '<30' carries the 30-day readmission signal."
                            if readm_class_dist is not None
                            else ""
                        )
                    ),
                    recommended_action=(
                        f"Enforce GroupKFold(groups='{p_col}') so multiple records from the same patient never leak across CV folds."
                    ),
                    affected_columns=[p_col] + (readm_cols[:1] if readm_cols else []),
                )
            )

        # ------------------------------------------------------------------
        # 4. CMS Medical Claims Upcoding, Allowed > Billed & Charge Ratio Scan
        # ------------------------------------------------------------------
        billed_cols = find_cols(("billed_amount", "charge_amount", "submitted_charge"), ("billed_amount", "submitted_charge"))
        allowed_cols = find_cols(("allowed_amount", "medicare_allowed"), ("allowed_amount",))
        paid_cols = find_cols(("paid_amount", "reimbursement_amount", "net_paid"), ("paid_amount",))
        cpt_cols = find_cols(("cpt_code", "hcpcs_code", "hcpcs", "drg_code", "drg"), ("cpt", "hcpcs", "drg"))

        if rows and (billed_cols or allowed_cols or cpt_cols):
            b_col = billed_cols[0] if billed_cols else None
            a_col = allowed_cols[0] if allowed_cols else None
            p_col = paid_cols[0] if paid_cols else None
            c_col = cpt_cols[0] if cpt_cols else None

            ceiling_violations = 0
            high_complexity_count = 0
            charge_to_allowed_ratios: list[float] = []
            high_tier_codes = {"99215", "99205", "99291", "99292", "99285"}

            for r in rows:
                b_val = self._to_float(r.get(b_col)) if b_col else None
                a_val = self._to_float(r.get(a_col)) if a_col else None
                p_val = self._to_float(r.get(p_col)) if p_col else None
                c_val = str(r.get(c_col) or "").strip() if c_col else ""

                if c_val in high_tier_codes:
                    high_complexity_count += 1
                if (b_val is not None and a_val is not None and a_val > b_val + 0.01) or (
                    a_val is not None and p_val is not None and p_val > a_val + 0.01
                ) or (b_val is not None and b_val < 0):
                    ceiling_violations += 1
                if b_val is not None and a_val is not None and a_val > 0:
                    charge_to_allowed_ratios.append(round(b_val / a_val, 3))

            mean_markup = (
                round(sum(charge_to_allowed_ratios) / len(charge_to_allowed_ratios), 2)
                if charge_to_allowed_ratios
                else 0.0
            )
            high_tier_pct = round((high_complexity_count / len(rows)) * 100.0, 2)

            # ------------------------------------------------------------------
            # H4: independent (non-circular) upcoding detection.
            # (a) provider x specialty peer-group Z-scores on high-tier CPT share
            #     (|Z| > 3 flags a provider billing far above same-specialty peers).
            # (b) same-day (patient, provider, service_date) claim clusters -
            #     the classic NCCI split-billing / unbundling signature.
            # (c) pre-labeled upcoding/unbundling flag columns are reported as
            #     UNVERIFIED labels only - the audit no longer parrots them.
            # ------------------------------------------------------------------
            provider_cols = find_cols(
                ("provider_npi", "attending_npi", "prescriber_npi", "rendering_npi", "npi"), ()
            )
            specialty_cols = find_cols(("specialty", "provider_specialty", "speciality"), ())
            pre_labeled_flag_cols = find_cols(
                ("upcoding_flag", "unbundling_flag", "drg_creep_flag"), ("upcoding", "unbundling")
            )
            zscore_outliers: list[dict[str, Any]] = []
            same_day_clusters: list[str] = []
            if provider_cols:
                prov_col = provider_cols[0]
                spec_col = specialty_cols[0] if specialty_cols else None
                provider_stats: dict[str, dict[str, Any]] = {}
                for r in rows:
                    pv = str(r.get(prov_col) or "").strip()
                    if not pv or pv.lower() in _NULL_STRINGS:
                        continue
                    spec_val = (
                        str(r.get(spec_col)).strip()
                        if spec_col and r.get(spec_col) is not None
                        else "unknown"
                    )
                    entry = provider_stats.setdefault(pv, {"high_tier": 0, "total": 0, "specialty": spec_val})
                    entry["total"] += 1
                    if c_col and str(r.get(c_col) or "").strip() in high_tier_codes:
                        entry["high_tier"] += 1

                peer_groups: dict[str, list[str]] = {}
                for pv, entry in provider_stats.items():
                    peer_groups.setdefault(entry["specialty"], []).append(pv)
                for spec_name, provs in peer_groups.items():
                    shares = {
                        pv: provider_stats[pv]["high_tier"] / provider_stats[pv]["total"]
                        for pv in provs
                        if provider_stats[pv]["total"] > 0
                    }
                    if len(shares) < 3:
                        continue
                    vals = list(shares.values())
                    mean_share = sum(vals) / len(vals)
                    std_share = math.sqrt(sum((v - mean_share) ** 2 for v in vals) / len(vals))
                    if std_share < 1e-9:
                        continue
                    for pv, share in shares.items():
                        z = (share - mean_share) / std_share
                        if abs(z) > 3.0:
                            zscore_outliers.append(
                                {
                                    "provider": pv,
                                    "specialty": spec_name,
                                    "high_tier_cpt_pct": round(share * 100.0, 2),
                                    "peer_group_providers": len(shares),
                                    "peer_group_mean_pct": round(mean_share * 100.0, 2),
                                    "z_score": round(z, 3),
                                }
                            )
                zscore_outliers.sort(key=lambda o: -abs(o["z_score"]))

                date_cols = find_cols(
                    ("service_date", "date_of_service", "svc_date"), ("service_date",)
                )
                pat_col_local = pat_cols[0] if pat_cols else None
                if date_cols and pat_col_local:
                    dt_col = date_cols[0]
                    cluster_counts: dict[tuple[str, str, str], int] = {}
                    for r in rows:
                        pv = str(r.get(prov_col) or "").strip()
                        pidv = str(r.get(pat_col_local) or "").strip()
                        dv = str(r.get(dt_col) or "").strip()
                        if (
                            pv
                            and pidv
                            and dv
                            and pv.lower() not in _NULL_STRINGS
                            and pidv.lower() not in _NULL_STRINGS
                            and dv.lower() not in _NULL_STRINGS
                        ):
                            key = (pidv, pv, dv)
                            cluster_counts[key] = cluster_counts.get(key, 0) + 1
                    same_day_clusters = [
                        f"(patient={pid}, provider={prov}, service_date={d}): {cnt} same-day claim(s) - "
                        "possible NCCI split-billing / unbundling"
                        for (pid, prov, d), cnt in sorted(cluster_counts.items())
                        if cnt > 1
                    ]

            is_flagged = (
                ceiling_violations > 0
                or high_tier_pct >= 50.0
                or bool(zscore_outliers)
                or bool(same_day_clusters)
            )

            findings.append(
                DomainFinding(
                    finding_id="hc_finding_cms_claims_upcoding_and_integrity",
                    title="CMS Medical Claims Upcoding, Allowed > Billed & Charge Markup Scan",
                    severity="warning" if is_flagged else "insight",
                    metric_name="claims_adjudication_and_upcoding_scan",
                    metric_value={
                        "evaluated_claims": len(rows),
                        "ceiling_violation_count": ceiling_violations,
                        "high_complexity_cpt_count": high_complexity_count,
                        "high_complexity_cpt_pct": high_tier_pct,
                        "mean_billed_to_allowed_ratio": mean_markup,
                        "pre_labeled_flag_columns": pre_labeled_flag_cols,
                        "provider_specialty_zscore_outliers": zscore_outliers[:10],
                        "same_day_unbundling_clusters": same_day_clusters[:10],
                    },
                    interpretation=(
                        f"Audited {len(rows)} medical claim(s): Adjudication ceiling violations (Allowed>Billed or Paid>Allowed)="
                        f"{ceiling_violations}, High-complexity E&M CPT (99215/99291) share={high_tier_pct:.1f}%, "
                        f"Mean Billed-to-Allowed Markup={mean_markup:.2f}x, "
                        f"specialty peer-group upcoding Z-score outliers (|Z|>3)={len(zscore_outliers)}, "
                        f"same-day (patient, provider, date) unbundling clusters={len(same_day_clusters)}"
                        + (
                            f"; pre-labeled flag column(s) {', '.join(pre_labeled_flag_cols)} present but treated as UNVERIFIED labels"
                            if pre_labeled_flag_cols
                            else ""
                        )
                        + "."
                    ),
                    recommended_action=(
                        "Audit providers whose high-tier CPT share Z-score exceeds 3 versus same-specialty peers and "
                        "same-day (patient_id, provider_npi, service_date) claim clusters for NCCI unbundling; reconcile "
                        "ceiling violations with the payer. Full NCCI PTP/MUE edit tables remain out of scope - request "
                        "them from CMS when adjudicating flagged providers."
                        if is_flagged
                        else "Claims satisfy financial ceiling invariants and specialty peer-group Z-scores; benchmark provider intensity by specialty quarterly."
                    ),
                    affected_columns=[c for c in (b_col, a_col, p_col, c_col) if c],
                )
            )

        # ------------------------------------------------------------------
        # 5. Clinical Acuity Scores, Survival / LOS & High-Risk Biomarker Audit
        # ------------------------------------------------------------------
        score_cols = find_cols(
            (
                "lace_score",
                "charlson_comorbidity_index",
                "charlson_index",
                "charlson_comorbidity",
                "apache_iv_score",
                "sofa_score",
                "gcs_score",
                "esi_triage_level",
                "asa_class",
                "intake_phq9_score",
                "gad7_score",
                "fall_risk_score",
                "ecog_status",
                "daily_mme_dose",
                "egfr_value",
                "hba1c_pct",
                "hemolysis_index",
                "ai_critical_prob",
            ),
            (
                "lace",
                "charlson",
                "apache",
                "sofa",
                "gcs",
                "triage",
                "phq9",
                "gad7",
                "mme_dose",
                "egfr",
                "hba1c",
                "hemolysis",
                "critical_prob",
            ),
        )
        duration_cols = find_cols(
            (
                "los_days",
                "length_of_stay",
                "iculos",
                "survival_months",
                "days_supply",
                "door_to_doc_min",
                "read_turnaround_min",
                "operative_duration_min",
            ),
            ("los", "length_of_stay", "survival_months", "days_supply", "duration_min", "turnaround_min"),
        )
        if rows and (score_cols or duration_cols):
            metric_summary: dict[str, float] = {}
            high_risk_flags = 0
            for sc in (score_cols + duration_cols)[:6]:
                vals = [self._to_float(r.get(sc)) for r in rows]
                valid_vals = [v for v in vals if v is not None]
                if valid_vals:
                    mean_v = round(sum(valid_vals) / len(valid_vals), 2)
                    max_v = round(max(valid_vals), 2)
                    metric_summary[f"{sc}_mean"] = mean_v
                    metric_summary[f"{sc}_max"] = max_v
                    scl = sc.lower()
                    if ("lace" in scl and max_v >= 10) or ("charlson" in scl and max_v >= 3):
                        high_risk_flags += 1
                    elif ("mme_dose" in scl and max_v >= 90) or ("phq9" in scl and max_v >= 15):
                        high_risk_flags += 1
                    elif ("egfr" in scl and min(valid_vals) < 60) or ("sofa" in scl and max_v >= 2):
                        high_risk_flags += 1

            if metric_summary:
                findings.append(
                    DomainFinding(
                        finding_id="hc_finding_clinical_severity_and_utilization",
                        title="Clinical Risk Stratification (LACE / Charlson / SOFA / MME / eGFR) & Utilization Audit",
                        severity="warning" if high_risk_flags > 0 else "insight",
                        metric_name="clinical_acuity_and_duration_summary",
                        metric_value={
                            "evaluated_rows": len(rows),
                            "high_risk_threshold_breaches": high_risk_flags,
                            "clinical_metrics": metric_summary,
                        },
                        interpretation=(
                            f"Profiled clinical severity and utilization across {len(rows)} row(s): "
                            f"{metric_summary} (high-risk clinical threshold breaches={high_risk_flags})."
                        ),
                        recommended_action=(
                            "Stratify cohort calibration and clinical intervention thresholds across high-acuity subgroups."
                        ),
                        affected_columns=(score_cols + duration_cols)[:6],
                    )
                )

        # ------------------------------------------------------------------
        # 6. Rare Positive-Class Outcome Imbalance & PR-AUC Metric Mandate
        # ------------------------------------------------------------------
        imbalance_candidate_cols = find_cols(
            ("stroke", "serious_outcome", "claim_fraud", "esrd_outcome", "sepsis_label", "sepsislabel"),
            ("outcome", "label", "sepsis", "mortality", "death", "readmit", "fraud", "no_show", "critical", "stroke", "flag"),
        )
        imbalance_details: dict[str, dict[str, Any]] = {}
        if rows:
            for oc in imbalance_candidate_cols:
                parsed = [self._to_float(r.get(oc)) for r in rows]
                binary_vals = [v for v in parsed if v is not None and v in (0.0, 1.0)]
                if len(binary_vals) < 8 or len(binary_vals) != len(rows):
                    continue
                pos_rate = sum(binary_vals) / len(binary_vals)
                minority_rate = min(pos_rate, 1.0 - pos_rate)
                if 0.0 < minority_rate <= 0.10:
                    imbalance_details[oc] = {
                        "positive_rate_pct": round(pos_rate * 100.0, 2),
                        "minority_class_pct": round(minority_rate * 100.0, 2),
                        "n_positive": int(sum(binary_vals)),
                        "n_rows": len(binary_vals),
                    }
        if imbalance_details:
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_rare_outcome_class_imbalance",
                    title="Rare Positive-Class Outcome Imbalance: PR-AUC & Calibration Metric Mandate",
                    severity="warning",
                    metric_name="minority_class_share_pct",
                    metric_value={"imbalanced_outcome_columns": imbalance_details},
                    interpretation=(
                        f"Severe class imbalance detected in outcome column(s) {', '.join(imbalance_details)} "
                        "(minority positive share <= 10%): plain accuracy and ROC-AUC will be optimistically misleading "
                        "at real clinical prevalence."
                    ),
                    recommended_action=(
                        "Evaluate with PR-AUC / average precision and Brier-calibrated probabilities under "
                        "patient-grouped CV; use stratified or focal-loss sampling. Never report unbalanced accuracy "
                        "or ROC-AUC alone for this rare-event target."
                    ),
                    affected_columns=list(imbalance_details.keys()),
                )
            )

        # ------------------------------------------------------------------
        # 7. Lab Unit-of-Measure Mix (mg/dL vs mmol/L) & Missing Unit Metadata
        # ------------------------------------------------------------------
        lab_unit_mix_scales: dict[str, tuple[float, float]] = {
            "glucose": (30.0, 70.0),
            "creatinine": (3.0, 40.0),
            "hemoglobin": (3.0, 30.0),
            "cholesterol": (30.0, 60.0),
        }
        suspected_unit_pairs = {
            "glucose": "mg/dL vs mmol/L",
            "creatinine": "mg/dL vs umol/L",
            "hemoglobin": "g/dL vs g/L",
            "cholesterol": "mg/dL vs mmol/L",
        }
        unit_mix_cols = find_cols(
            (
                "glucose",
                "blood_glucose",
                "serum_glucose",
                "creatinine",
                "serum_creatinine",
                "hemoglobin",
                "hb",
                "cholesterol",
                "total_cholesterol",
            ),
            (),
        )
        unit_mix_flags: dict[str, dict[str, Any]] = {}
        if rows:
            for uc in unit_mix_cols:
                base = next((k for k in lab_unit_mix_scales if k in uc.lower()), None)
                if base is None:
                    continue
                lo_sep, hi_sep = lab_unit_mix_scales[base]
                vals = [self._to_float(r.get(uc)) for r in rows]
                valid = [v for v in vals if v is not None]
                if len(valid) >= 4 and min(valid) < lo_sep and max(valid) > hi_sep:
                    unit_mix_flags[uc] = {
                        "min_value": round(min(valid), 2),
                        "max_value": round(max(valid), 2),
                        "suspected_unit_mix": suspected_unit_pairs[base],
                    }
        if unit_mix_flags:
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_lab_unit_of_measure_mix",
                    title="Clinical Lab Unit-of-Measure Mix (mg/dL vs mmol/L) & Missing Unit Metadata Audit",
                    severity="warning",
                    metric_name="lab_unit_scale_dispersion",
                    metric_value={"unit_mix_suspected_columns": unit_mix_flags},
                    interpretation=(
                        f"Laboratory column(s) {', '.join(unit_mix_flags)} span BOTH conventional and SI unit scales "
                        "(e.g., mg/dL and mmol/L values in the same field with no unit metadata column): scale-blind "
                        "imputation, z-scoring, or model training will silently corrupt clinical thresholds."
                    ),
                    recommended_action=(
                        "Standardize each laboratory column to a single declared UCUM unit before imputation or "
                        "modeling; add explicit unit columns and validate against reference ranges per unit scale."
                    ),
                    affected_columns=list(unit_mix_flags.keys()),
                )
            )

        # ------------------------------------------------------------------
        # 8. Duplicate Entity Keys & Inconsistent Stay-Level Outcome Labels
        # ------------------------------------------------------------------
        event_key_cols = find_cols(
            ("claim_id", "encounter_id", "specimen_id", "safety_report_id", "case_id", "episode_id", "accession_id", "visit_id"),
            (),
        )
        stay_key_cols = find_cols(("icustay_id", "hadm_id", "admission_id", "patientunitstayid"), ())
        # Prefer the finest-grain stay key (ICU stay / unit stay) over the coarser
        # admission key so mixed-label attribution never over-aggregates across stays.
        stay_key_priority = ("icustay_id", "patientunitstayid", "admission_id", "hadm_id")
        if stay_key_cols:
            stay_key_cols = sorted(
                stay_key_cols,
                key=lambda c: stay_key_priority.index(c.lower()) if c.lower() in stay_key_priority else len(stay_key_priority),
            )
        stay_outcome_cols = find_cols(
            ("hospital_expire_flag", "expire_flag", "in_hospital_mortality", "esrd_outcome", "no_show_flag", "stroke"),
            ("mortality", "death", "readmission", "readmitted", "no_show", "serious_outcome", "claim_fraud"),
        )
        duplicate_key_values: list[str] = []
        mixed_label_violations: list[str] = []
        affected_dup_cols: list[str] = []
        if rows:
            if event_key_cols:
                ek = event_key_cols[0]
                seen_keys: dict[str, int] = {}
                for r in rows:
                    raw_k = r.get(ek)
                    if raw_k is None or str(raw_k).strip().lower() in _NULL_STRINGS:
                        continue
                    key = str(raw_k).strip()
                    seen_keys[key] = seen_keys.get(key, 0) + 1
                dupes = {k: c for k, c in seen_keys.items() if c > 1}
                if dupes:
                    affected_dup_cols.append(ek)
                    for k, c in sorted(dupes.items()):
                        duplicate_key_values.append(f"{ek}={k} x{c}")
            group_col = event_key_cols[0] if event_key_cols else (stay_key_cols[0] if stay_key_cols else None)
            if group_col:
                groups: dict[str, list[dict[str, Any]]] = {}
                for r in rows:
                    raw_k = r.get(group_col)
                    if raw_k is None or str(raw_k).strip().lower() in _NULL_STRINGS:
                        continue
                    groups.setdefault(str(raw_k).strip(), []).append(r)
                for oc in stay_outcome_cols:
                    if "sepsis" in oc.lower():
                        # SepsisLabel is a time-varying onset label: it legitimately varies within one ICU stay.
                        continue
                    for gk, grows in groups.items():
                        vals = {self._to_float(r.get(oc)) for r in grows}
                        vals.discard(None)
                        if len(vals) > 1:
                            if group_col not in affected_dup_cols:
                                affected_dup_cols.append(group_col)
                            if oc not in affected_dup_cols:
                                affected_dup_cols.append(oc)
                            mixed_label_violations.append(f"{group_col}={gk}: {oc}={sorted(vals)}")
        if duplicate_key_values or mixed_label_violations:
            details_bits: list[str] = []
            if duplicate_key_values:
                details_bits.append("duplicate entity key(s): " + "; ".join(duplicate_key_values[:5]))
            if mixed_label_violations:
                details_bits.append("mixed/inconsistent outcome label(s): " + "; ".join(mixed_label_violations[:5]))
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_duplicate_records_and_mixed_outcome_labels",
                    title="Duplicate Encounter/Claim Keys & Inconsistent Stay-Level Outcome Labels",
                    severity="warning",
                    metric_name="duplicate_key_and_label_consistency",
                    metric_value={
                        "duplicate_key_violations": duplicate_key_values[:10],
                        "mixed_label_violations": mixed_label_violations[:10],
                        "duplicate_key_count": len(duplicate_key_values),
                        "mixed_label_count": len(mixed_label_violations),
                    },
                    interpretation=(
                        f"Entity-key integrity audit: {'; '.join(details_bits)}. Duplicated claim/encounter keys indicate "
                        "double-billed or double-charted records, and conflicting stay-level outcome labels (e.g., two "
                        "mortality values for the same ICU stay) poison supervised training targets."
                    ),
                    recommended_action=(
                        "Deduplicate entity keys (claim_id/encounter_id) before cohorting; reconcile conflicting "
                        "stay-level labels against the source EHR and re-derive the target from one authoritative row."
                    ),
                    affected_columns=affected_dup_cols,
                )
            )

        # ------------------------------------------------------------------
        # 9. Right-Censoring of Ongoing Follow-Up (Survival Data Integrity)
        # Semantic detection (H2): explicit censor flags, (duration, event) pairs,
        # and ongoing-stay date logic - not just literal censor* column names.
        # ------------------------------------------------------------------
        censor_cols = find_cols(
            ("censored_flag", "censoring_flag", "censor_flag", "censoring_indicator"),
            ("censor",),
        )
        followup_cols = find_cols(
            ("survival_months", "survival_days", "survival_time", "followup_months", "followup_days", "time_to_event_days"),
            ("survival", "time_to_event", "followup"),
        )
        censor_sig = self._detect_censoring_signals(profile, rows)
        if censor_sig is not None:
            cc = censor_sig["censoring_column"]
            censored_n = censor_sig["censored_row_count"]
            evaluated = censor_sig["evaluated_rows"]
            censor_rate = round((censored_n / evaluated) * 100.0, 2) if evaluated else 0.0
            if censor_sig["detection_method"] == "event_time_pair":
                interp = (
                    f"{censor_rate:.1f}% of records are right-censored (event indicator `{cc}` = 0 while "
                    "follow-up time is observed): their future events are unobserved at the data cut, so "
                    "treating them as outcome-negative events critically biases binary classifiers."
                )
            elif censor_sig["detection_method"] == "ongoing_stay_date_logic":
                interp = (
                    f"{censored_n} admitted row(s) have no discharge date (ongoing stays open at the data-cut "
                    f"reference, {censor_rate:.1f}% of admitted records): their future outcomes are unobserved, "
                    "so treating them as outcome-negative events critically biases binary classifiers."
                )
            else:
                interp = (
                    f"{censor_rate:.1f}% of records are right-censored (ongoing or lost-to-follow-up stays whose "
                    "future events are unobserved at the data cut): treating them as outcome-negative events "
                    "critically biases binary classifiers."
                )
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_survival_censoring",
                    title="Right-Censoring of Ongoing Stays & Survival-Analysis Mandate",
                    severity="warning" if censored_n > 0 else "insight",
                    metric_name="right_censoring_rate_pct",
                    metric_value={
                        "censoring_column": cc,
                        "detection_method": censor_sig["detection_method"],
                        "censored_row_count": censored_n,
                        "evaluated_rows": evaluated,
                        "censored_rate_pct": censor_rate,
                        "followup_duration_columns": followup_cols[:3],
                    },
                    interpretation=interp,
                    recommended_action=(
                        "Analyze time-to-event with Kaplan-Meier / Cox proportional hazards (Fine-Gray competing "
                        "risks when post-discharge death competes); never label ongoing censored stays as "
                        "non-events in a binary classifier."
                    ),
                    affected_columns=list(
                        dict.fromkeys(censor_sig["indicator_columns"] + followup_cols[:2])
                    ),
                )
            )

        # ------------------------------------------------------------------
        # 10. Hospital Bed Capacity & Occupancy Overflow (>100%) Audit
        # ------------------------------------------------------------------
        occupied_cols = find_cols(("occupied_beds", "occupied_bed_count", "census_occupied"), ("occupied_beds", "occupancy"))
        capacity_cols = find_cols(("licensed_beds", "staffed_beds", "bed_capacity", "total_beds"), ())
        if rows and occupied_cols:
            occ_col = occupied_cols[0]
            cap_col = capacity_cols[0] if capacity_cols else None
            overflow_rows = 0
            rate_violations = 0
            max_rate = 0.0
            for r in rows:
                occ = self._to_float(r.get(occ_col))
                cap = self._to_float(r.get(cap_col)) if cap_col else None
                if occ is not None and cap is not None and cap > 0 and occ > cap:
                    overflow_rows += 1
                for rc in occupied_cols:
                    rv = self._to_float(r.get(rc))
                    if rv is not None:
                        if "occupancy" in rc.lower() or "rate" in rc.lower() or "pct" in rc.lower():
                            max_rate = max(max_rate, rv)
                            if rv > 100.0:
                                rate_violations += 1
            if overflow_rows > 0 or rate_violations > 0:
                findings.append(
                    DomainFinding(
                        finding_id="hc_finding_capacity_occupancy_overflow",
                        title="Hospital Bed Capacity Overflow (Occupancy > 100%) Audit",
                        severity="warning",
                        metric_name="capacity_overflow_violation_count",
                        metric_value={
                            "occupied_exceeds_licensed_rows": overflow_rows,
                            "occupancy_rate_over_100_rows": rate_violations,
                            "max_occupancy_rate_pct": round(max_rate, 2),
                        },
                        interpretation=(
                            f"Capacity audit on {occ_col}"
                            + (f" vs {cap_col}" if cap_col else "")
                            + f": {overflow_rows} row(s) exceed licensed bed capacity and {rate_violations} row(s) report "
                            "occupancy > 100%, which is physically impossible without double-counted boarders or a stale bed master."
                        ),
                        recommended_action=(
                            "Reconcile the census feed against the licensed/staffed bed master; deduplicate ED boarders "
                            "and correct occupancy denominators before utilization or surge-planning analytics."
                        ),
                        affected_columns=list(
                            dict.fromkeys(
                                [occ_col]
                                + ([cap_col] if cap_col else [])
                                + [c for c in occupied_cols if "occupancy" in c.lower()]
                            )
                        ),
                    )
                )

        # ------------------------------------------------------------------
        # 11. HIPAA Safe Harbor Age Aggregation Audit (ages >89 -> 90+) - 45 CFR
        # 164.514(b)(2)(i)(C). Round 5: the audit now sees string ages, bands
        # ('[90-100)') and '?'-contaminated cells, and reports a certification
        # failure when the age column cannot be parsed instead of staying silent.
        # ------------------------------------------------------------------
        age_cols = [c.name for c in profile.columns if is_age_column(c.name)]
        if age_cols and rows:
            ac = age_cols[0]
            scan = self._scan_safe_harbor_ages(rows, ac)
            numeric_over = scan["numeric_over_limit"]
            band_over = scan["band_over_limit"]
            unparseable = scan["unparseable"]
            if numeric_over or band_over or unparseable:
                interp_bits: list[str] = []
                if numeric_over:
                    interp_bits.append(
                        f"{len(numeric_over)} row(s) carry unaggregated age(s) above 89 (max="
                        f"{round(max(v for _, v in numeric_over), 1):g} in `{ac}`). 45 CFR 164.514(b)(2)(i)(C) "
                        "requires all ages over 89 and any date elements indicating such age (including year) "
                        "to be aggregated into a single '90 or older' category; keeping raw centenarian ages "
                        "makes patients re-identifiable in small cohorts."
                    )
                if band_over:
                    interp_bits.append(
                        f"{len(band_over)} row(s) carry banded ages whose top band contains >89 "
                        f"({', '.join(sorted({raw for _, _, _, raw in band_over})[:3])}). Safe Harbor applies to "
                        "banded ages too: banding evades a numeric screen while still encoding >89 information."
                    )
                if unparseable:
                    unparseable_examples = ", ".join(f"'{raw}'" for _, raw in unparseable[:3])
                    interp_bits.append(
                        f"{len(unparseable)} non-null age value(s) in `{ac}` could not be parsed "
                        f"(e.g. {unparseable_examples}) - age column "
                        "unparseable, cannot certify Safe Harbor age>89 aggregation; any unparseable age "
                        "could hide a >89 value."
                    )
                findings.append(
                    DomainFinding(
                        finding_id="hc_finding_safe_harbor_age_aggregation",
                        title="HIPAA Safe Harbor Age Aggregation Audit (Ages >89 Must Become 90+)",
                        severity="warning",
                        metric_name="unaggregated_age_over_89_rows",
                        metric_value={
                            "age_column": ac,
                            "age_column_format": scan["format"],
                            "rows_age_over_89": len(numeric_over),
                            "max_age": round(max(v for _, v in numeric_over), 2) if numeric_over else None,
                            "rows_age_band_over_89": len(band_over),
                            "bands_over_89": sorted({raw for _, _, _, raw in band_over}),
                            "rows_age_unparseable": len(unparseable),
                            "unparseable_age_examples": [f"row {i}: '{raw}'" for i, raw in unparseable[:5]],
                            "evaluated_rows": len(rows),
                            "example_rows": [f"row {i}: {ac}={v:g}" for i, v in numeric_over[:5]],
                        },
                        interpretation=" ".join(interp_bits),
                        recommended_action=(
                            "Aggregate all ages over 89 into a single 90+ category (and reduce dates to year) for "
                            "Safe Harbor compliance, or document an expert-determination (164.514(b)(1)) or a "
                            "Limited Data Set under a Data Use Agreement (164.514(e)) before analysis or sharing. "
                            "For banded ages, collapse every band containing ages over 89 into the single '90+' "
                            "band. For unparseable age values, clean or recover the source values first - the >89 "
                            "aggregation cannot be certified while any age cell is unreadable."
                        ),
                        affected_columns=[ac],
                    )
                )

        # ------------------------------------------------------------------
        # 12. Alert Burden & Net-Benefit Screening (H3) - fires when a risk-score
        # / probability column coexists with a binary outcome. Discrimination-only
        # evaluation misleads: the Epic Sepsis Model (AUROC 0.63) missed 67% of
        # sepsis while alerting on 18% of hospitalizations (Wong, JAMA IM 2021).
        # ------------------------------------------------------------------
        prob_cols = self._probability_columns(profile, rows)
        binary_cols = self._binary_outcome_columns(profile, rows, min_rows=8)
        if prob_cols and binary_cols and rows and len(rows) >= 8:
            pairable = [c for c, vals in binary_cols.items() if 3 <= sum(vals) <= len(vals) - 3]
            outcome_col = next(
                (
                    c
                    for c in pairable
                    if any(
                        h in c.lower()
                        for h in ("outcome", "label", "mortality", "readmit", "fraud", "sepsis", "stroke", "death", "expire", "censor", "flag", "critical", "no_show")
                    )
                ),
                pairable[0] if pairable else None,
            )
            if outcome_col is not None:
                y_vals = binary_cols[outcome_col]
                for pc in prob_cols:
                    p_vals = [self._to_float(r.get(pc)) for r in rows]
                    if any(v is None for v in p_vals):
                        continue
                    metrics = self._alert_burden_metrics([float(v) for v in p_vals], y_vals)
                    burden = metrics["alert_burden_pct_at_threshold_0_5"]
                    sens_k = metrics["sensitivity_at_top_10pct_alerts"]
                    # Warning when the model floods alerts (>30% burden) or when the
                    # top-K alert budget captures fewer positives than a random
                    # ordering would (no ranking signal at the alert budget).
                    random_capture = metrics["top_k_alert_budget"] / metrics["n_rows"]
                    is_alarm_heavy = burden > 30.0 or (sens_k is not None and sens_k < random_capture)
                    findings.append(
                        DomainFinding(
                            finding_id="hc_finding_alert_burden_and_net_benefit",
                            title="Clinical Alert Burden, Sensitivity at Top-K Alerts & Net-Benefit Screening",
                            severity="warning" if is_alarm_heavy else "insight",
                            metric_name="alert_burden_and_net_benefit",
                            metric_value={"probability_column": pc, "outcome_column": outcome_col, **metrics},
                            interpretation=(
                                f"Screening `{pc}` against `{outcome_col}`: alert burden at threshold 0.5 = "
                                f"{burden:.1f}% of records, sensitivity = {metrics['sensitivity_at_threshold_0_5']}, "
                                f"PPV = {metrics['ppv_at_threshold_0_5']}; within a top-"
                                f"{metrics['top_k_alert_budget']}-alert budget (10% of {metrics['n_rows']} rows) the "
                                f"model captures {sens_k} of true events; best net benefit "
                                f"{metrics['best_net_benefit']} at threshold {metrics['best_net_benefit_threshold']} "
                                f"(treat-all baseline at that threshold: {metrics['treat_all_net_benefit_at_best_threshold']}). "
                                "Discrimination metrics alone hide this operational cost - the Epic Sepsis Model "
                                "alerted on 18% of hospitalizations while missing 67% of sepsis."
                            ),
                            recommended_action=(
                                "Tune alert thresholds on the net-benefit curve (Vickers decision-curve analysis), "
                                "report sensitivity and PPV at the realistic alert budget, and monitor alarm-fatigue "
                                "burden before deployment; a model that alerts on most admissions is operationally "
                                "useless regardless of AUROC."
                            ),
                            affected_columns=[pc, outcome_col],
                        )
                    )

        # ------------------------------------------------------------------
        # 12b. Validation Sample-Size Audit: expected CI widths of the
        # calibration slope and c-statistic (Wave 2, R1 item 5 - the
        # pmsampsize-style validation-side slice). Runs whenever a validation
        # cohort is SCORED (a probability column meets a binary outcome):
        # "given YOUR n and event count, here is the CI width your slope /
        # c-statistic can support." Collins et al. (BMC Med Res Methodol 2016)
        # found ~30% of published external-validation c-statistics carried no
        # CI at all; Riley et al. (Stat Med 2021;40:4230-4251) worked example:
        # 9,835 participants / 177 events to hit the published precision
        # targets, driven by the calibration-slope criterion.
        # ------------------------------------------------------------------
        if prob_cols and binary_cols and rows and len(rows) >= 8:
            pairable = [c for c, vals in binary_cols.items() if 3 <= sum(vals) <= len(vals) - 3]
            outcome_col = next(
                (
                    c
                    for c in pairable
                    if any(
                        h in c.lower()
                        for h in ("outcome", "label", "mortality", "readmit", "fraud", "sepsis", "stroke", "death", "expire", "censor", "flag", "critical", "no_show")
                    )
                ),
                pairable[0] if pairable else None,
            )
            if outcome_col is not None:
                y_vals = binary_cols[outcome_col]
                for pc in prob_cols:
                    p_vals = [self._to_float(r.get(pc)) for r in rows]
                    if any(v is None for v in p_vals):
                        continue
                    precision = self._expected_validation_precision([float(v) for v in p_vals], y_vals)
                    if precision is None:
                        continue
                    unusable = [c for c in precision["criteria"] if not c["precision_usable"]]
                    criteria_txt = "; ".join(
                        f"{c['criterion']}: expected 95% CI width {c['expected_ci_width']} "
                        f"(target <= {c['target_max_ci_width']}) -> "
                        f"{'usable' if c['precision_usable'] else 'UNUSABLE'} precision"
                        for c in precision["criteria"]
                    )
                    findings.append(
                        DomainFinding(
                            finding_id="hc_finding_validation_sample_size_audit",
                            title="Validation Sample-Size Audit: Expected CI Widths of Calibration Slope & C-Statistic (pmsampsize-style)",
                            severity="warning" if unusable else "insight",
                            metric_name="expected_validation_precision",
                            metric_value={"probability_column": pc, "outcome_column": outcome_col, **precision},
                            interpretation=(
                                f"Scoring `{pc}` against `{outcome_col}` on {precision['n_rows']} rows with "
                                f"{precision['n_events']} events / {precision['n_non_events']} non-events "
                                f"(effective n = min(events, non-events) = {precision['effective_n']}): {criteria_txt}. "
                                "Riley et al. (Stat Med 2021) needed 9,835 participants / 177 events to hit both "
                                "targets in their worked example; Collins et al. (BMC Med Res Methodol 2016) "
                                "found ~30% of published external-validation c-statistics reported no CI at all."
                            ),
                            recommended_action=(
                                "Always report the 95% CI next to every point estimate (calibration slope, "
                                "c-statistic, O/E) - a bare point estimate is the exact failure Collins et al. "
                                "found in a third of external validations. "
                                + (
                                    "A criterion flagged unusable-precision means this cohort cannot support a "
                                    "defensible interval for that measure: enlarge the validation cohort or "
                                    "present the estimate as preliminary with its CI, never as evidence of "
                                    "adequate performance."
                                    if unusable
                                    else "Both headline measures carry defensible intervals at this cohort size."
                                )
                            ),
                            affected_columns=[pc, outcome_col],
                        )
                    )

        # ------------------------------------------------------------------
        # 13. (Round 5) '?' / 'NA' / 'None' Sentinel-Marker Missingness Scan
        # UCI/healthcare exports mark missing cells with '?' (diabetes-130
        # `weight` 96.9% '?', CKD `rbc` 38% '?') — invisible to the profiler's
        # null vocabulary, so sentinel-heavy panels silently report 0.0% missing.
        # ------------------------------------------------------------------
        if rows:
            sentinel_rates = self._sentinel_missing_rates(rows, [c.name for c in profile.columns])
            if sentinel_rates:
                worst_col = max(sentinel_rates, key=lambda c: sentinel_rates[c])
                worst_rate = sentinel_rates[worst_col]
                top_bits = ", ".join(f"{c}={v}%" for c, v in list(sentinel_rates.items())[:4])
                findings.append(
                    DomainFinding(
                        finding_id="hc_finding_sentinel_marker_missingness",
                        title="'?' / 'NA' / 'None' Sentinel-Marker Missingness Scan",
                        severity="warning" if worst_rate >= 5.0 else "insight",
                        metric_name="sentinel_marker_missing_pct",
                        metric_value={
                            "sentinel_marker_pct_by_column": sentinel_rates,
                            "markers_treated_as_missing": sorted(_EXPLICIT_SENTINEL_MARKERS),
                            "worst_column": worst_col,
                            "worst_column_pct": worst_rate,
                            "evaluated_rows": len(rows),
                        },
                        interpretation=(
                            f"Explicit sentinel markers ('?', 'NA', 'None') masquerade as real values in "
                            f"{len(sentinel_rates)} column(s) — worst: {worst_col} at {worst_rate}% (top: {top_bits}). "
                            "These markers are outside the profiler's null vocabulary, so the affected columns are "
                            "treated as fully observed; in CKD-style panels the same '?' contamination string-coerces "
                            "numeric columns and blinds downstream numeric screens."
                        ),
                        recommended_action=(
                            "Normalize '?', 'NA', 'None' (and case variants) to true nulls at ingestion; treat lab "
                            "sentinel gaps as informative missingness (MNAR) — build `<col>_is_measured` flags and "
                            "report per-column sentinel rates instead of dropping or mean-imputing the column."
                        ),
                        affected_columns=list(sentinel_rates.keys()),
                    )
                )

        # ------------------------------------------------------------------
        # 14. (Round 5) Multi-Class / String Outcome Target Detection
        # Diabetes-130 `readmitted` ('NO'/'>30'/'<30') previously fell outside
        # the binary 0/1 machinery: the imbalance screen emitted nonsense
        # (minority_share=0.0) and no 3-class guidance existed anywhere.
        # ------------------------------------------------------------------
        mc_targets = self._multiclass_target_columns(profile, rows)
        if mc_targets:
            interp_bits: list[str] = []
            for tname, tinfo in mc_targets.items():
                dist_txt = ", ".join(f"{k} {v}%" for k, v in tinfo["class_share_pct"].items())
                adverse_note = (
                    f"; clinically adverse class `{tinfo['adverse_class']}`"
                    if tinfo.get("adverse_class") != tinfo["minority_class"]
                    else ""
                )
                interp_bits.append(
                    f"`{tname}` is a {tinfo['n_classes']}-class string target ({dist_txt}; minority class "
                    f"`{tinfo['minority_class']}` at {tinfo['minority_class_pct']}%{adverse_note})"
                )
            any_3plus = any(t["n_classes"] >= 3 for t in mc_targets.values())
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_multiclass_outcome_target",
                    title="Multi-Class / String Outcome Target: Class Distribution & Metric Mandate",
                    severity="warning" if any_3plus else "insight",
                    metric_name="outcome_target_class_distribution",
                    metric_value={"targets": mc_targets},
                    interpretation=(
                        "; ".join(interp_bits)
                        + ". Binary 0/1 outcome machinery is silent on string targets (a binary-only imbalance "
                        "screen would report degenerate stats such as minority_share=0.0), so class-aware "
                        "evaluation is mandatory."
                    ),
                    recommended_action=(
                        "Report the full class distribution and evaluate with macro-F1, macro-averaged AUC-ovr "
                        "(one-vs-rest), per-class PR-AUC and a confusion matrix under patient-grouped CV — never "
                        "binary-only statistics (accuracy/ROC-AUC on a dichotomized collapse) on a 3-class target. "
                        "For readmission-style targets the early-readmission class (e.g. '<30') is the clinically "
                        "urgent minority; consider class weights or focal loss for it."
                    ),
                    affected_columns=list(mc_targets),
                )
            )

        # ------------------------------------------------------------------
        # 15. (Round 5) Protected-Attribute Fairness Machinery (race/ethnicity
        # joins sex/gender). Four-fifths (80%) disparate-impact guidance plus
        # subgroup calibration — the missing 'race' coverage for the diabetes-130
        # readmission-disparity use case.
        # ------------------------------------------------------------------
        protected_cols = self._protected_attribute_columns(profile)
        if protected_cols:
            binary_outcomes = self._binary_outcome_columns(profile, rows, min_rows=8)
            outcome_candidates: list[tuple[str, set[str]]] = []
            for oc in binary_outcomes:
                if any(h in oc.lower() for h in self._FAIRNESS_OUTCOME_HINTS):
                    outcome_candidates.append((oc, {"1"}))
            for oc, tinfo in mc_targets.items():
                outcome_candidates.append((oc, {tinfo.get("adverse_class") or tinfo["minority_class"]}))
            disparity_scans: list[dict[str, Any]] = []
            for pc in protected_cols:
                for oc, pos_vals in outcome_candidates:
                    if oc == pc:
                        continue
                    scan = self._four_fifths_disparity(rows, pc, oc, pos_vals)
                    if scan is not None:
                        disparity_scans.append({"protected_column": pc, **scan})
            breaches = [s for s in disparity_scans if s["four_fifths_breach"]]
            breach_bits: list[str] = []
            for b in breaches[:3]:
                rates = b["per_group_positive_rate_pct"]
                rates_txt = ", ".join(f"{g}={v}%" for g, v in rates.items())
                breach_bits.append(
                    f"{b['protected_column']} x {b['outcome_column']}: DIR="
                    f"{b['disparate_impact_ratio']} ({rates_txt})"
                )
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_protected_attribute_fairness",
                    title="Protected-Attribute Fairness Audit (race/ethnicity + sex/gender, Four-Fifths Guidance)",
                    severity="warning" if breaches else "insight",
                    metric_name="protected_attribute_disparity_scan",
                    metric_value={
                        "protected_columns": protected_cols,
                        "framework": "EEOC four-fifths (80%) disparate-impact screening + NIST/ONC subgroup calibration",
                        "disparity_scans": disparity_scans,
                        "four_fifths_breaches": len(breaches),
                    },
                    interpretation=(
                        f"Protected demographic attribute column(s) detected: {', '.join(protected_cols)}. "
                        "race/ethnicity now enters the fairness machinery alongside sex/gender: audit subgroup "
                        "performance and calibration across these cohorts before any clinical decision-support use. "
                        + (
                            "Four-fifths screening breach(s): " + "; ".join(breach_bits)
                            + " (DIR < 0.80 is a screening trigger — a rule of thumb, not proof; follow with "
                            "significance testing and clinical risk adjustment)."
                            if breaches
                            else "No four-fifths breach in the sampled rows; still report per-group rates and calibration."
                        )
                    ),
                    recommended_action=(
                        "Keep protected attributes OUT of the predictive feature matrix; retain them in an "
                        "off-model fairness audit frame. Compute per-group outcome rates and the four-fifths "
                        "(80%) disparate-impact ratio per protected x outcome pair, plus per-group calibration "
                        "(slope/ECE) and error-rate parity; document findings for readmission-disparity review."
                    ),
                    affected_columns=list(dict.fromkeys(protected_cols + [s["outcome_column"] for s in disparity_scans])),
                )
            )

        # ------------------------------------------------------------------
        # 16. (Round 7, P0.7) MIMIC/PhysioNet credentialed-schema DUA warning.
        # The PhysioNet DUA (v1.5.0; policy post 2023-04-18) explicitly
        # prohibits sharing credentialed data with third parties, including
        # routing rows through hosted-LLM APIs - even de-identified ones.
        # ------------------------------------------------------------------
        mimic_cols = self._mimic_credentialed_columns(profile)
        if len(set(mimic_cols)) >= _MIMIC_SCHEMA_MIN_COEXIST:
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_physionet_dua_credentialed_schema",
                    title="PhysioNet/MIMIC Credentialed-Schema DUA Warning (third-party LLM routing prohibited)",
                    severity="warning",
                    metric_name="credentialed_schema_columns",
                    metric_value={
                        "mimic_id_columns": mimic_cols,
                        "coexisting_id_column_count": len(set(mimic_cols)),
                        "dua_policy": "PhysioNet DUA v1.5.0 (responsible-use policy post, 2023-04-18)",
                    },
                    interpretation=(
                        f"MIMIC/eICU-like credentialed schema detected: {', '.join(mimic_cols)} coexist. "
                        "PhysioNet DUA: do not route credentialed rows to third-party LLM APIs - the DUA "
                        "explicitly prohibits sharing credentialed data with third parties, including sending "
                        "it through hosted-model APIs, and this applies even to de-identified row extracts. "
                        "An analysis agent that pastes these rows into a hosted LLM breaches the DUA."
                    ),
                    recommended_action=(
                        "Do not route credentialed rows (even de-identified extracts) to third-party LLM "
                        "APIs; process locally or use DUA-approved routes only (per the PhysioNet 2023-04-18 "
                        "policy post: e.g. Azure OpenAI, Amazon Bedrock, Vertex AI, or Anthropic with "
                        "no-training / no-routine-human-review terms), and state the chosen route in the "
                        "analysis report."
                    ),
                    affected_columns=mimic_cols,
                )
            )

        # ------------------------------------------------------------------
        # 17. (Round 7, P0.7) Safe Harbor 5-digit ZIP warning: the 20,000-
        # population ZIP-3 rule is unimplemented (no census table), so
        # neither a 5-digit ZIP nor a 3-digit truncation can be certified.
        # ------------------------------------------------------------------
        zip_hits = self._five_digit_zip_columns(profile, rows)
        if zip_hits:
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_safe_harbor_zip_population_rule",
                    title="Safe Harbor 5-Digit ZIP Warning (20,000-Population ZIP-3 Rule Unimplemented)",
                    severity="warning",
                    metric_name="five_digit_zip_columns",
                    metric_value={"zip_columns": zip_hits},
                    interpretation=(
                        f"5-digit ZIP (or ZIP+4) values detected in column(s) {', '.join(zip_hits)}: full "
                        "ZIP is a Safe Harbor geographic subdivision smaller than a state, and the harness's "
                        "20,000-population ZIP-3 rule is unimplemented (no census population table), so "
                        "neither a 5-digit ZIP nor an unverified 3-digit truncation can be certified here."
                    ),
                    recommended_action=(
                        "Use 3-digit ZIP only after applying the >20,000-population rule against census data "
                        "(unimplemented in this harness - verify manually) or suppress geography smaller "
                        "than state entirely before claiming Safe Harbor compliance."
                    ),
                    affected_columns=list(zip_hits),
                )
            )

        # ------------------------------------------------------------------
        # 18. (Round 7, P1.6) Safe-Harbor year-only dates: temporal validity
        # is impossible - an explicit LABEL finding, never a pass.
        # ------------------------------------------------------------------
        temporal_scan = self._temporal_column_scan(profile, rows)
        if temporal_scan["year_only"]:
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_no_temporal_validity_evidence",
                    title="No Temporal Validity Evidence (Safe-Harbor Year-Only Dates)",
                    severity="warning",
                    metric_name="temporal_validity_evidence",
                    metric_value={
                        "year_only_columns": temporal_scan["year_only"],
                        "distinct_year_values_by_column": temporal_scan["distinct_values_by_column"],
                        "full_timestamp_columns": temporal_scan["full"],
                    },
                    interpretation=(
                        f"Year-only date column(s) {', '.join(temporal_scan['year_only'])} (Safe-Harbor-"
                        "stripped to year granularity): no temporal validity evidence - chronological "
                        "(time-ordered) splits and calibration-over-time cannot be produced from year-only "
                        "dates, so any performance estimate on this extract carries no temporal validity "
                        "evidence. This is a limitation label, not a pass: Nestor et al. (MLHC 2019) showed "
                        "EHR models decay on future data (strongest around the 2008 CareVue-to-MetaVision "
                        "change) - exactly the risk that year-only data cannot reveal."
                    ),
                    recommended_action=(
                        "Label results as carrying no temporal validity evidence; obtain dates under a "
                        "Limited Data Set / DUA (as Nestor 2019 did for MIMIC years) or collect prospective "
                        "time slices before making temporal-stability claims; never claim temporal robustness "
                        "from year-only data."
                    ),
                    affected_columns=list(temporal_scan["year_only"]),
                )
            )

        # ------------------------------------------------------------------
        # 19. (Round 7, P1.6) EHR system-change break: a level shift in
        # column missingness/rate across the time median (Nestor et al.,
        # MLHC 2019: all tested models decayed across the 2008
        # CareVue -> MetaVision migration; concept-level features cut the loss).
        # ------------------------------------------------------------------
        ehr_break = self._ehr_system_change_scan(profile, rows, temporal_scan["full"])
        if ehr_break is not None:
            shifted = [s["column"] for s in ehr_break["level_shift_columns"]]
            shift_bits = ", ".join(
                f"{s['column']} {s['missing_rate_before_median_pct']}%->{s['missing_rate_after_median_pct']}%"
                for s in ehr_break["level_shift_columns"][:4]
            )
            findings.append(
                DomainFinding(
                    finding_id="hc_finding_ehr_system_change_break",
                    title="EHR System-Change Break: Level Shift in Column Missingness Across the Time Median",
                    severity="warning",
                    metric_name="ehr_system_change_level_shift",
                    metric_value=ehr_break,
                    interpretation=(
                        f"Level shift in column missingness across the time median of `{ehr_break['time_column']}` "
                        f"(median {ehr_break['median_timestamp']}; {shift_bits}): the signature of an EHR "
                        "system change, under which feature definitions shift and random splits overstate "
                        "performance - Nestor et al. (MLHC 2019) found all tested MIMIC models decayed on "
                        "future data, strongest around the 2008 CareVue-to-MetaVision migration."
                    ),
                    recommended_action=(
                        "Treat the two eras as different data-generating regimes: validate leave-site-out / "
                        "leave-era-out, and aggregate raw features into concept-level clinical features "
                        "(Nestor 2019: concept-level features cut mortality AUROC loss to 0.06 and LOS loss "
                        "to 0.03); never pool eras under a random split."
                    ),
                    affected_columns=shifted,
                )
            )

        return findings

    def _build_agent_checklist(
        self,
        quality_gates: list[QualityGate],
        gate_results: list[GateCheckResult],
        real_data_findings: list[DomainFinding],
        workflow: list[str],
    ) -> list[AgentChecklistItem]:
        """Extend the base checklist with the Round 7 warning-severity mandates.

        The base builder auto-wires failed gates and CRITICAL findings. The
        PhysioNet DUA warning (P0.7) is a WARNING finding - exactly the kind
        the base machinery skips - yet it must reach any agent that is about
        to call an LLM, so it is wired here explicitly (id-stable with the
        base naming convention ``chk_finding_<finding_id>``).
        """
        items = super()._build_agent_checklist(quality_gates, gate_results, real_data_findings, workflow)
        existing_ids = {item.item_id for item in items}
        for finding in real_data_findings:
            if finding.finding_id != "hc_finding_physionet_dua_credentialed_schema":
                continue
            item_id = f"chk_finding_{finding.finding_id}"
            if item_id in existing_ids:
                continue
            items.append(
                AgentChecklistItem(
                    item_id=item_id,
                    directive=(
                        "Before any model/LLM call: PhysioNet DUA — do not route credentialed rows to "
                        "third-party LLM APIs (MIMIC/eICU credentialed schema detected). Process locally "
                        "or use DUA-approved routes and state the route in the report. "
                        f"Source finding: {finding.recommended_action}"
                    ),
                    satisfied=False,
                    severity="warning",
                    gate_id=None,
                    evidence={
                        "metric_name": finding.metric_name,
                        "metric_value": finding.metric_value,
                        "affected_columns": list(finding.affected_columns),
                    },
                )
            )
            existing_ids.add(item_id)
        return items

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return winning healthcare competition and clinical benchmark techniques."""
        return [
            CompetitionInsight(
                source_competition_or_benchmark="PhysioNet / Computing in Cardiology Sepsis Prediction Challenge (1st Place Playbooks)",
                winning_technique=(
                    "Engineer hemodynamic Shock Index (HR / SBP), Pulse Pressure (SBP - DBP), rolling 6h SOFA deltas, "
                    "and clinician-suspicion proxies: cumulative count of lactate/WBC/ABG orders in the past 6h and "
                    "`hours_since_last_measurement` before causal forward-filling."
                ),
                when_to_apply=(
                    "When modeling hourly or sub-hourly ICU bedside telemetry and irregular laboratory time-series for sepsis or crash prediction."
                ),
                anti_pattern_to_avoid=(
                    "Imputing missing lactate or troponin values with global population means or using future readings via linear interpolation."
                ),
            ),
            CompetitionInsight(
                source_competition_or_benchmark="MIMIC-III / MIMIC-IV 30-Day Readmission & In-Hospital Mortality Benchmarks",
                winning_technique=(
                    "Combine LACE Index components with Charlson/Elixhauser comorbidity weights and prior utilization velocity "
                    "(`days_since_last_discharge`, `prior_ed_visits_6m`), validated strictly with `GroupKFold(groups=patient_id)`."
                ),
                when_to_apply=(
                    "When predicting 30-day unplanned readmission, ICU bounce-back, or post-discharge mortality on longitudinal EHR datasets."
                ),
                anti_pattern_to_avoid=(
                    "Including `discharge_disposition` ('Expired', 'Hospice') or `dod` as an input feature or splitting encounters randomly across patients."
                ),
            ),
            CompetitionInsight(
                source_competition_or_benchmark="CMS Medicare Provider Fraud & Upcoding Detection Benchmarks",
                winning_technique=(
                    "Compute specialty-normalized provider peer-group Z-scores on top-tier E&M CPT codes (99215/99205/99291), "
                    "MS-DRG major complication (MCC) ratios, daily timed-procedure capacity (>24h/day), and beneficiary-provider graph cliques."
                ),
                when_to_apply=(
                    "During medical claims fraud detection, Special Investigations Unit (SIU) audits, and payment integrity screening."
                ),
                anti_pattern_to_avoid=(
                    "Comparing raw billed amounts across providers without normalizing for medical specialty, patient case-mix index (CMI), and geographic locality."
                ),
            ),
            CompetitionInsight(
                source_competition_or_benchmark="Fine-Gray Competing Risks & Clinical Survival Calibration Benchmarks",
                winning_technique=(
                    "Model time-to-readmission using Fine-Gray competing-risks regression (treating post-discharge death as a competing event) "
                    "and calibrate risk probabilities via isotonic/Platt scaling checked by Brier Score and reliability diagrams."
                ),
                when_to_apply=(
                    "Whenever clinical follow-up includes right-censoring or competing mortality outcomes."
                ),
                anti_pattern_to_avoid=(
                    "Labeling patients who die within 30 days of discharge as 'successful non-readmissions' in a binary classifier."
                ),
            ),
        ]

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return ordered step-by-step workflow for the specific healthcare sub-domain."""
        playbook = get_sub_domain_playbook(sub_domain)
        return list(playbook.get("workflow_steps", []))

    @staticmethod
    def _to_float(val: Any) -> float | None:
        """Safely parse numeric values including dirty currency/percentage strings."""
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            fval = float(val)
            return None if (math.isnan(fval) or math.isinf(fval)) else fval
        if isinstance(val, str):
            raw = val.strip()
            if raw.lower() in _NULL_STRINGS:
                return None
            is_neg_paren = raw.startswith("(") and raw.endswith(")")
            if is_neg_paren:
                raw = raw[1:-1].strip()
            cleaned = raw.replace(",", "").replace("$", "").replace("%", "").strip()
            if not cleaned:
                return None
            try:
                fval = float(cleaned)
                if math.isnan(fval) or math.isinf(fval):
                    return None
                return -fval if is_neg_paren else fval
            except ValueError:
                return None
        return None
