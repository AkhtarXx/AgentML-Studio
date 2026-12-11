"""Accounting, Forensic Audit & Corporate Finance Industry Data Analysis Harness implementation."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta
import math
import re
from typing import Any

from libs.harness_core.base_harness import BaseIndustryHarness
from libs.harness_core.models import (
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
from services.accounting_harness.playbooks import (
    BENFORD_FIRST_DIGIT_PROBS,
    BENFORD_FIRST_TWO_DIGIT_PROBS,
    get_sub_domain_playbook,
)

_NULL_STRINGS: frozenset[str] = frozenset({"", "n/a", "na", "null", "none", "nan", "-", "--", "nil"})
_DEBIT_INDICATORS: frozenset[str] = frozenset({"s", "d", "dr", "debit", "soll", "+"})
_CREDIT_INDICATORS: frozenset[str] = frozenset({"h", "c", "cr", "credit", "haben", "-"})

# ---------------------------------------------------------------------------
# Round 7 (P1.8, L08 F1-F4) — Benford population-size floors and bases.
# Sources disagree, and we report the disagreement instead of hiding it:
#   * ISACA Journal advises 1,000+ records for digit analysis;
#   * the ISACA simulation's MAD critical values (including the 0.0022
#     first-two-digit value) first held the 5% false-positive rate at n=1,700;
#   * Nigrini (Journal of Accountancy, Sep 2022) advises NOT using the
#     first-two-digit test below ~5,000 records (false-positive spikes).
# We apply the stricter floor per test: the first-digit MAD trigger requires
# n >= 1,700 (ISACA simulation basis), the first-two-digit MAD trigger
# requires n >= 5,000 (Nigrini JoA 2022). Below its floor a test is REPORT-ONLY
# with an explicit floor message.
_BENFORD_FIRST_DIGIT_MIN_N = 1_700
_BENFORD_FIRST_TWO_DIGIT_MIN_N = 5_000
_BENFORD_FIRST_DIGIT_MIN_N_BASIS = (
    "ISACA Journal simulation basis: the MAD critical values first held <5% "
    "false-positive at n=1,700 (ISACA advises 1,000+; sources disagree up to 5,000)"
)
_BENFORD_FIRST_TWO_MIN_N_BASIS = (
    "Nigrini, Journal of Accountancy (Sep 2022): do not use the first-two-digit "
    "test on fewer than ~5,000 records"
)
_BENFORD_MAD_CRITICAL_VALUE_BASIS = (
    "the 0.0022 first-two-digit critical value is an ISACA Journal simulation "
    "value (first held <5% false-positive at n=1,700), not a Nigrini band; "
    "fixed MAD bands are n-insensitive conventions (Cerqueti & Lupi critique)"
)


class AccountingHarness(BaseIndustryHarness):
    """Domain harness for General Ledger audit, AR/AP reconciliation, and Corporate Finance."""

    industry: IndustryType = IndustryType.ACCOUNTING

    # High-signal accounting, SAP/Oracle ERP, and corporate finance semantic terms with weights
    ACCOUNTING_KEYWORDS: dict[str, float] = {
        "debit": 0.24,
        "credit": 0.24,
        "journal": 0.22,
        "gl_account": 0.26,
        "ledger": 0.22,
        "account_code": 0.24,
        "invoice": 0.22,
        "vendor": 0.18,
        "receivable": 0.22,
        "payable": 0.22,
        "trial_balance": 0.28,
        "fiscal_period": 0.22,
        "posting_date": 0.24,
        "cost_center": 0.20,
        "coa": 0.22,
        "reconciliation": 0.22,
        "ebitda": 0.24,
        "accrual": 0.24,
        "voucher": 0.24,
        "je_id": 0.26,
        "journal_entry": 0.26,
        "effective_date": 0.15,
        "document_date": 0.16,
        "approved_by": 0.16,
        "created_by": 0.14,
        "retained_earnings": 0.24,
        "cogs": 0.20,
        "gross_margin": 0.18,
        "working_capital": 0.22,
        "dso": 0.20,
        "dpo": 0.20,
        "po_number": 0.18,
        "goods_receipt": 0.20,
        # SAP FI (BKPF / BSEG), Oracle EBS, NetSuite, QuickBooks, Beneish & ASC 606 canonical codes
        "bukrs": 0.24,
        "belnr": 0.28,
        "hkont": 0.28,
        "saknr": 0.26,
        "dmbtr": 0.28,
        "wrbtr": 0.26,
        "shkzg": 0.30,
        "bldat": 0.22,
        "budat": 0.26,
        "usnam": 0.20,
        "kostl": 0.22,
        "lifnr": 0.22,
        "kunnr": 0.22,
        "gjahr": 0.22,
        "monat": 0.20,
        "waers": 0.20,
        "kursf": 0.20,
        "xblnr": 0.22,
        "je_header_id": 0.28,
        "je_line_num": 0.24,
        "code_combination_id": 0.26,
        "entered_dr": 0.28,
        "entered_cr": 0.28,
        "tranid": 0.24,
        "postingperiod": 0.24,
        "subsidiary": 0.20,
        "txnid": 0.22,
        "accountref": 0.26,
        "debitamt": 0.28,
        "creditamt": 0.28,
        "runningbalance": 0.20,
        "open_ar_balance": 0.26,
        "bad_debt_reserve": 0.26,
        "aging_0_30": 0.24,
        "aging_31_60": 0.24,
        "aging_61_90": 0.24,
        "aging_90_plus": 0.26,
        "expense_report_id": 0.24,
        "debit_expense_amt": 0.26,
        "approval_threshold": 0.22,
        "coa_category": 0.26,
        "intercompany_flag": 0.24,
        "bank_stmt_amount": 0.26,
        "gl_book_amount": 0.28,
        "deposit_in_transit": 0.26,
        "outstanding_check": 0.26,
        "reconciling_variance": 0.26,
        "historical_cost_debit": 0.26,
        "accumulated_depreciation_credit": 0.28,
        "net_book_value": 0.26,
        "beneish_m_score": 0.32,
        "dsri": 0.24,
        "tata": 0.24,
        "deferred_revenue": 0.28,
        "recognized_revenue": 0.26,
        "contract_asset_dr": 0.28,
        "ssp_allocation": 0.24,
        "payroll_voucher_id": 0.28,
        "gross_pay_debit": 0.26,
        "net_pay_credit": 0.26,
        "ic_voucher_id": 0.28,
        "pcard_voucher_id": 0.28,
        # Corporate T&E expense audit schemas (duplicate claim & threshold-split forensics)
        "expense_category": 0.22,
        "expense_date": 0.20,
        # SAB 99 / SAB 104 materiality & approval-threshold workpaper columns
        "materiality_threshold": 0.22,
        # SOX 404 / ICFR control testing workpapers (GRC access-control extracts)
        "sox": 0.30,
        "icfr": 0.28,
        "control_id": 0.24,
        "control_result": 0.24,
        "control_owner": 0.20,
        "control_testing": 0.24,
        "compensating_control": 0.24,
        "remediation": 0.20,
        "exceptions_count": 0.22,
        # Monetary Unit Sampling (MUS) / audit sampling workpapers (AICPA audit sampling)
        "sample_item_id": 0.22,
        "sampling_interval": 0.24,
        "recorded_book_value": 0.24,
        "projected_misstatement": 0.26,
        "taint_percent": 0.22,
        "high_value_item": 0.22,
        "misstatement": 0.22,
        # Month-end financial close checklist schemas
        "month_end_close": 0.26,
        "close_checklist": 0.24,
    }

    SUB_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
        "general_ledger_and_journal_audit": (
            "debit",
            "credit",
            "journal",
            "je_id",
            "journal_entry",
            "voucher",
            "gl_account",
            "ledger",
            "account_code",
            "coa",
            "posting_date",
            "effective_date",
            "cost_center",
            "approved_by",
            "created_by",
            "prepared_by",
            "bukrs",
            "belnr",
            "hkont",
            "saknr",
            "dmbtr",
            "wrbtr",
            "shkzg",
            "bldat",
            "budat",
            "usnam",
            "kostl",
            "gjahr",
            "monat",
            # T&E expense-report forensics, payroll clearing audits, MUS audit sampling,
            # and SOX 404 / ICFR control-testing workpapers all roll up into the
            # General Ledger & Journal Entry audit sub-domain.
            "expense_report",
            "payroll_voucher",
            "sample_item",
            "sampling_interval",
            "control_id",
            "control_result",
            "control_owner",
            "remediation",
            "sox",
            "icfr",
            "compensating_control",
            "exceptions_count",
        ),
        "accounts_receivable_payable_and_reconciliation": (
            "invoice",
            "vendor",
            "supplier",
            "receivable",
            "payable",
            "ar_",
            "ap_",
            "aging",
            "due_date",
            "dso",
            "dpo",
            "po_number",
            "purchase_order",
            "goods_receipt",
            "reconciliation",
            "bank_statement",
            "payment_terms",
            "clearing",
            "lifnr",
            "kunnr",
            "xblnr",
        ),
        "financial_statements_and_working_capital": (
            "trial_balance",
            "ebitda",
            "ebit",
            "accrual",
            "working_capital",
            "retained_earnings",
            "total_assets",
            "total_liabilities",
            "equity",
            "cogs",
            "gross_profit",
            "gross_margin",
            "operating_cash_flow",
            "net_income",
            "balance_sheet",
            "income_statement",
            # SAB 99 materiality planning & close workpaper columns
            "materiality_threshold",
            "approval_threshold",
        ),
    }

    def detect_affinity(self, profile: DatasetProfile) -> float:
        """Score dataset affinity to Accounting, Audit & Corporate Finance in [0.0, 1.0]."""
        col_names_lower = [c.name.lower() for c in profile.columns]
        joined_cols = " ".join(col_names_lower)
        dataset_name_lower = (profile.dataset_name or "").lower()
        search_corpus = f"{dataset_name_lower} {joined_cols}"

        score = 0.0
        matched_keywords: set[str] = set()

        banking_credit_prefixes = (
            "credit_score",
            "credit_limit",
            "credit_utilization",
            "credit_card",
            "credit_bureau",
            "credit_history",
            "credit_rating",
            "credit_risk",
            "amt_credit",
        )

        for kw, weight in self.ACCOUNTING_KEYWORDS.items():
            for col in col_names_lower:
                if kw == "credit" and any(bp in col for bp in banking_credit_prefixes):
                    continue
                if kw == col or kw in col:
                    score += weight
                    matched_keywords.add(kw)
                    break
            else:
                if kw == "credit" and any(bp in dataset_name_lower for bp in banking_credit_prefixes):
                    continue
                if kw in dataset_name_lower:
                    score += weight * 0.65
                    matched_keywords.add(kw)

        # Structural accounting pair bonuses (standard Debit/Credit or SAP SHKZG + DMBTR/WRBTR)
        has_debit = any(
            "debit" in c or c in ("dr", "dr_amount", "dr_amt", "entered_dr") or c.endswith("_dr")
            for c in col_names_lower
        )
        has_credit = any(
            ("credit" in c and not any(bp in c for bp in banking_credit_prefixes))
            or c in ("cr", "cr_amount", "cr_amt", "entered_cr")
            or c.endswith("_cr")
            for c in col_names_lower
        )
        has_sap_dc = any("shkzg" in c or "dc_ind" in c for c in col_names_lower) and any(
            any(k in c for k in ("dmbtr", "wrbtr", "amount", "amt")) for c in col_names_lower
        )
        if (has_debit and has_credit) or has_sap_dc:
            score += 0.35

        has_gl = any(
            any(
                k in c
                for k in (
                    "gl_account",
                    "gl_",
                    "account_code",
                    "coa",
                    "ledger",
                    "account_no",
                    "hkont",
                    "saknr",
                    "code_combination_id",
                    "accountref",
                )
            )
            for c in col_names_lower
        )
        has_voucher = any(
            any(
                k in c
                for k in (
                    "voucher",
                    "je_id",
                    "je_header",
                    "journal",
                    "doc_id",
                    "entry_id",
                    "belnr",
                    "tranid",
                    "txnid",
                    "expense_report_id",
                    "recon_line_id",
                )
            )
            for c in col_names_lower
        )
        if has_gl and has_voucher:
            score += 0.25

        has_invoice = any(any(k in c for k in ("invoice", "xblnr")) for c in col_names_lower)
        has_vendor_or_ar_ap = any(
            any(k in c for k in ("vendor", "supplier", "payable", "receivable", "po_number", "lifnr", "kunnr"))
            for c in col_names_lower
        )
        if has_invoice and has_vendor_or_ar_ap:
            score += 0.30

        # Check sample values for GL account formatting or voucher prefixes (e.g., JE-1001, INV-2026, BELNR)
        for col in profile.columns:
            for val in col.sample_values[:5]:
                if isinstance(val, str) and re.match(r"^(JE|VCH|INV|GL|TB|AP|AR|DOC)[-_]\d+", val, re.IGNORECASE):
                    score += 0.12
                    break

        # Dampen if strong banking credit-risk, supply chain PO/GRN, or pure IoT time-series terms dominate
        banking_only_terms = (
            "fico",
            "dpd",
            "days_past_due",
            "lgd",
            "ead",
            "bureau",
            "chargeback",
            "credit_score",
            "credit_limit",
            "loan_id",
            "is_default",
            "is_fraud",
            "installment",
            "amt_credit",
            "sk_id_curr",
        )
        if any(b in search_corpus for b in banking_only_terms) and not (
            (has_debit and has_credit) or has_sap_dc or has_gl or has_invoice
        ):
            score *= 0.25

        supply_chain_only_terms = ("soh", "on_hand_inventory", "safety_stock", "lead_time", "scrap_qty", "rul")
        if any(sc in search_corpus for sc in supply_chain_only_terms) and not (
            (has_debit and has_credit) or has_sap_dc or has_gl
        ):
            score *= 0.25

        return round(max(0.0, min(1.0, score)), 4)

    def detect_sub_domain(self, profile: DatasetProfile) -> str:
        """Classify the dataset into one of the three core accounting sub-domains."""
        col_names_lower = [c.name.lower() for c in profile.columns]
        dataset_name_lower = (profile.dataset_name or "").lower()

        scores: dict[str, float] = {
            "general_ledger_and_journal_audit": 0.0,
            "accounts_receivable_payable_and_reconciliation": 0.0,
            "financial_statements_and_working_capital": 0.0,
        }

        for sub_domain, keywords in self.SUB_DOMAIN_KEYWORDS.items():
            for kw in keywords:
                for col in col_names_lower:
                    if kw == col or kw in col:
                        scores[sub_domain] += 1.5
                if kw in dataset_name_lower:
                    scores[sub_domain] += 1.0

        # Boost GL audit when both debit and credit (or SAP SHKZG+DMBTR) + voucher/gl_account exist
        has_debit_credit = (
            any("debit" in c for c in col_names_lower) and any("credit" in c for c in col_names_lower)
        ) or (
            any("shkzg" in c for c in col_names_lower)
            and any(any(k in c for k in ("dmbtr", "wrbtr", "amount")) for c in col_names_lower)
        )
        has_je = any(
            any(k in c for k in ("je_id", "journal", "voucher", "posting_date", "belnr", "budat", "hkont"))
            for c in col_names_lower
        )
        if has_debit_credit and has_je:
            scores["general_ledger_and_journal_audit"] += 3.0

        # Boost AR/AP when invoice + vendor/due_date exist
        if any(any(k in c for k in ("invoice", "xblnr")) for c in col_names_lower) and any(
            any(k in c for k in ("vendor", "due_date", "payable", "receivable", "aging", "po_", "lifnr", "kunnr"))
            for c in col_names_lower
        ):
            scores["accounts_receivable_payable_and_reconciliation"] += 3.5

        # Boost Financial Statements when trial_balance / ebitda / assets / liabilities exist
        if any(
            any(k in c for k in ("trial_balance", "ebitda", "total_assets", "retained_earnings", "working_capital"))
            for c in col_names_lower
        ):
            scores["financial_statements_and_working_capital"] += 3.5

        best_sub_domain = max(scores, key=lambda k: scores[k])
        if scores[best_sub_domain] <= 0.0:
            return "general_ledger_and_journal_audit"
        return best_sub_domain

    def get_field_guidance(
        self, profile: DatasetProfile
    ) -> tuple[list[FieldGuidance], list[FieldGuidance]]:
        """Dynamically match dataset columns and return (what_is_critical, what_to_ignore)."""
        critical_specs: list[dict[str, Any]] = [
            {
                "field_pattern": r"(debit|credit|dr_amount|cr_amount|dmbtr|wrbtr|shkzg|amount|net_amount|invoice_amount|balance|book_value|sampling_interval|projected_misstatement|revenue|cogs|ebitda|assets|liabilities|equity)",
                "keywords": (
                    "debit",
                    "credit",
                    "dr_amount",
                    "cr_amount",
                    "dmbtr",
                    "wrbtr",
                    "shkzg",
                    "amount",
                    "invoice_amount",
                    "balance",
                    "book_value",
                    "sampling_interval",
                    "projected_misstatement",
                    "revenue",
                    "cogs",
                    "ebitda",
                    "assets",
                    "liabilities",
                    "equity",
                ),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Core monetary ledger flows and balances governing the Double-Entry Bookkeeping Invariant "
                    "(Sum(Debits) == Sum(Credits)), SAP SHKZG/DMBTR parity, Trial Balance tie-outs, and Benford's Law digital analysis."
                ),
                "handling_instruction": (
                    "Use exact decimal arithmetic (avoid float32 loss); parse accounting parentheses '(500.00)' as -500.00; "
                    "verify global and per-voucher Debit == Credit parity first; isolate round-dollar (mod 100/1000) postings."
                ),
                "pitfalls": [
                    "Summing debit and credit columns across multi-currency rows without FX rate conversion",
                    "Ignoring SAP SHKZG Debit ('S'/'D') vs Credit ('H'/'C') direction indicators on unsigned DMBTR amounts",
                ],
            },
            {
                "field_pattern": r"(gl_account|account_code|account_id|account_no|coa|hkont|saknr|kostl|bukrs|ledger_account|cost_center|account_type)",
                "keywords": (
                    "gl_account",
                    "account_code",
                    "account_id",
                    "account_no",
                    "coa",
                    "hkont",
                    "saknr",
                    "kostl",
                    "bukrs",
                    "ledger",
                    "cost_center",
                    "account_type",
                ),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Chart of Accounts (CoA) key defining financial statement mapping (Asset, Liability, Equity, "
                    "Revenue, Expense), normal balance side, and departmental cost center roll-up."
                ),
                "handling_instruction": (
                    "Treat as a hierarchical categorical code (e.g. 1xxx Assets, 2xxx Liabilities, 4xxx Revenue); "
                    "audit suspense/clearing accounts and cross-check sub-ledger control account totals."
                ),
                "pitfalls": [
                    "Encoding numeric GL account codes (e.g. 1010, 5020, HKONT) as continuous linear regression variables",
                    "Overlooking manual postings directly into automated sub-ledger control accounts (AR/AP/Cash)",
                ],
            },
            {
                "field_pattern": r"(posting_date|effective_date|document_date|budat|bldat|gjahr|monat|invoice_date|due_date|entry_date|fiscal_period|period)",
                "keywords": (
                    "posting_date",
                    "effective_date",
                    "document_date",
                    "budat",
                    "bldat",
                    "gjahr",
                    "monat",
                    "invoice_date",
                    "due_date",
                    "entry_date",
                    "fiscal_period",
                    "period",
                ),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Dual accounting timestamps determine fiscal period cut-off integrity, backdated/post-close "
                    "adjustments (posting_date/BUDAT vs effective_date/BLDAT lag), weekend manual entries, and AR/AP aging."
                ),
                "handling_instruction": (
                    "Compute lag_days = (posting_date - effective_date).days; flag cross-period backdating, "
                    "weekend postings, and stratify AR/AP aging buckets (0-30, 31-60, 61-90, 90+ days) by due_date."
                ),
                "pitfalls": [
                    "Confusing posting_date (BUDAT: when entered in ERP) with effective_date/document_date (BLDAT: economic event)",
                    "Computing AR/AP aging from posting_date instead of invoice_date or due_date",
                ],
            },
            {
                "field_pattern": r"(je_id|journal_id|voucher_id|voucher_no|belnr|xblnr|doc_id|document_no|invoice_id|invoice_no|invoice_number|po_number)",
                "keywords": (
                    "je_id",
                    "journal_id",
                    "voucher",
                    "belnr",
                    "xblnr",
                    "doc_id",
                    "document_no",
                    "invoice_id",
                    "invoice_no",
                    "invoice_number",
                    "po_number",
                ),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Atomic accounting transaction key grouping multi-line journal splits into balanced vouchers "
                    "and enabling duplicate invoice and three-way match (PO vs GR vs Invoice) verification."
                ),
                "handling_instruction": (
                    "Group by je_id/voucher_id/BELNR to assert Sum(Debit - Credit) == 0 per voucher; check sequential "
                    "document numbering gaps and fuzzy duplicate invoice numbers (e.g. INV-100 vs INV-100A, 0/O swaps)."
                ),
                "pitfalls": [
                    "Dropping je_id, BELNR, or invoice_number as 'high-cardinality IDs' before checking voucher balance or duplicate billing",
                ],
            },
            {
                "field_pattern": r"(created_by|prepared_by|posted_by|usnam|user_id|entered_by|approved_by|approver_id|reviewer_id|is_manual|source)",
                "keywords": (
                    "created_by",
                    "prepared_by",
                    "posted_by",
                    "usnam",
                    "user_id",
                    "entered_by",
                    "approved_by",
                    "approver",
                    "reviewer",
                    "is_manual",
                    "entry_type",
                ),
                "criticality": CriticalityLevel.MANDATORY,
                "reason": (
                    "Crucial for SOX 404 Segregation of Duties (SoD) enforcement (created_by != approved_by), "
                    "management override auditing, and separating high-risk manual entries from automated system feeds."
                ),
                "handling_instruction": (
                    "Flag every record where created_by == approved_by or approver_id is null on manual entries; "
                    "profile user-level posting concentration on weekends and near approval dollar limits."
                ),
                "pitfalls": [
                    "Failing to audit preparer vs approver identity on manual period-end adjusting journal entries",
                ],
            },
            {
                "field_pattern": r"(currency|curr|currency_code|waers|fx_rate|kursf|exchange_rate|functional_amount|reporting_amount)",
                "keywords": (
                    "currency",
                    "curr",
                    "currency_code",
                    "waers",
                    "fx_rate",
                    "kursf",
                    "exchange_rate",
                    "functional_amount",
                    "reporting_amount",
                ),
                "criticality": CriticalityLevel.RECOMMENDED,
                "reason": (
                    "Multi-currency transactions must be normalized to functional/reporting currency prior to "
                    "aggregating balances, computing financial ratios, or checking trial balance tie-outs."
                ),
                "handling_instruction": (
                    "Multiply local amounts by validated fx_rate or partition analysis strictly by currency_code; "
                    "audit fx_rate outliers against period-end spot and average benchmark rates."
                ),
                "pitfalls": [
                    "Aggregating mixed USD, EUR, GBP, or JPY lines without FX translation",
                ],
            },
            {
                "field_pattern": r"(vendor_id|vendor_name|supplier_id|lifnr|kunnr|customer_id|customer_name|counterparty|entity_id)",
                "keywords": (
                    "vendor_id",
                    "vendor",
                    "supplier",
                    "lifnr",
                    "kunnr",
                    "customer_id",
                    "customer",
                    "counterparty",
                    "entity_id",
                ),
                "criticality": CriticalityLevel.RECOMMENDED,
                "reason": (
                    "Counterparty identifier required for duplicate disbursement detection (same vendor + amount + close date), "
                    "split-purchase threshold dodging, and AR/AP aging concentration analysis."
                ),
                "handling_instruction": (
                    "Group invoices by (vendor_id, abs(amount)) within a 7-day rolling window to catch duplicate payments; "
                    "distinguish legitimate credit-memo reversals (amount == -original_amount) from duplicate payouts."
                ),
                "pitfalls": [
                    "Missing duplicate payments submitted under slightly altered vendor master clones",
                ],
            },
        ]

        ignore_specs: list[dict[str, Any]] = [
            {
                "field_pattern": r"(ui_layout|display_color|row_style|grid_pos|screen_id|form_version|icon_code|theme|css_class)",
                "keywords": (
                    "ui_layout",
                    "display_color",
                    "row_style",
                    "grid_pos",
                    "screen_id",
                    "form_version",
                    "icon_code",
                    "theme",
                    "css_class",
                ),
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": (
                    "Internal ERP UI presentation metadata has zero bearing on accounting balances or audit controls."
                ),
                "handling_instruction": "Drop unconditionally during data ingestion.",
                "pitfalls": ["Retaining UI layout columns that add noise to unsupervised anomaly detectors"],
            },
            {
                "field_pattern": r"(print_date|printed_at|print_timestamp|export_ts|etl_batch_id|report_run_date|last_viewed_at)",
                "keywords": (
                    "print_date",
                    "printed_at",
                    "print_timestamp",
                    "export_ts",
                    "etl_batch",
                    "report_run_date",
                    "last_viewed",
                ),
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": (
                    "Redundant print/export timestamps record when the file was extracted, not when the accounting "
                    "entry was posted or became effective."
                ),
                "handling_instruction": (
                    "Drop or exclude from all temporal analyses; never substitute for posting_date or effective_date."
                ),
                "pitfalls": [
                    "Misinterpreting report print_timestamp as transaction posting_date and hallucinating period cut-off errors"
                ],
            },
            {
                "field_pattern": r"(row_num|row_id|surrogate_id|auto_inc_id|tmp_row_idx|record_uuid|export_seq)",
                "keywords": (
                    "row_num",
                    "row_id",
                    "surrogate_id",
                    "auto_inc",
                    "tmp_row",
                    "record_uuid",
                    "export_seq",
                ),
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": (
                    "Auto-generated row surrogates obscure multi-line journal voucher grouping (je_id/voucher_id/BELNR) "
                    "and distort duplicate line detection."
                ),
                "handling_instruction": (
                    "Drop row surrogate keys; always group and deduplicate on business document identifiers (je_id, BELNR, invoice_no)."
                ),
                "pitfalls": [
                    "Including auto-increment row_id in deduplication checks, causing exact duplicate invoices to appear distinct"
                ],
            },
            {
                "field_pattern": r"(formatting_whitespace|raw_html_memo|memo_padding|legacy_filler|blank_spacer)",
                "keywords": (
                    "formatting_whitespace",
                    "raw_html",
                    "memo_padding",
                    "legacy_filler",
                    "blank_spacer",
                ),
                "criticality": CriticalityLevel.IGNORE_OR_DROP,
                "reason": "Unstandardized free-text formatting whitespace and ERP fixed-width filler padding.",
                "handling_instruction": (
                    "Strip whitespace padding and HTML tags; if description/memo text exists, extract only targeted "
                    "forensic keywords ('plug', 'override', 'reclass', 'adjustment', 'correction')."
                ),
                "pitfalls": ["Grouping on unstandardized whitespace-padded strings"],
            },
        ]

        what_is_critical: list[FieldGuidance] = []
        for spec in critical_specs:
            matched = [
                col.name
                for col in profile.columns
                if any(kw in col.name.lower() for kw in spec["keywords"])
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

        what_to_ignore: list[FieldGuidance] = []
        for spec in ignore_specs:
            matched = [
                col.name
                for col in profile.columns
                if any(kw in col.name.lower() for kw in spec["keywords"])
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
        """Return 6+ prioritized high-impact accounting, forensic audit, and corporate finance angles."""
        angles: list[AnalysisAngle] = [
            AnalysisAngle(
                angle_id="double_entry_and_trial_balance_tie_out",
                title="Double-Entry & Trial Balance Completeness Tie-Out",
                business_question=(
                    "Do total Debits equal total Credits globally and across every individual Journal Entry / Voucher ID, "
                    "and does the Trial Balance tie out to the fundamental accounting equation (Assets = Liabilities + Equity)?"
                ),
                methodology=(
                    "Aggregate functional-currency Debit and Credit columns (or SAP SHKZG 'S'/'H' indicator with DMBTR/WRBTR) "
                    "across the entire ledger and grouped by (je_id, voucher_id, BELNR, fiscal_period). Identify unbalanced vouchers "
                    "where abs(Sum(Debit) - Sum(Credit)) > 0.01, verify sub-ledger control account reconciliation, and check sequence gaps."
                ),
                statistical_or_domain_checks=[
                    "Global Parity Check: abs(Sum(Debit) - Sum(Credit)) <= 0.01",
                    "Voucher-Level Zero-Net Check: group by je_id/voucher_id/BELNR and assert net balance == 0.0",
                    "Accounting Equation Tie-Out: Total Assets - (Total Liabilities + Total Equity) == 0.0",
                    "Sequential Voucher Gap Test: detect missing or deleted document numbers in sequence",
                ],
                key_metrics=[
                    "Net Debit-Credit Imbalance ($)",
                    "Unbalanced Voucher Count & %",
                    "Suspense / Clearing Account Unresolved Balance ($)",
                    "Sequential Document Gap Count",
                ],
                priority=1 if sub_domain in ("general_ledger_and_journal_audit", "financial_statements_and_working_capital") else 2,
            ),
            AnalysisAngle(
                angle_id="forensic_journal_entry_testing",
                title="Forensic Journal Entry Testing (Benford's Law, Round Numbers, Threshold Splitting)",
                business_question=(
                    "Are there anomalous manual journal postings exhibiting non-conformity with Benford's Law, "
                    "round-dollar plug amounts, or structured split transactions clustered just below approval thresholds?"
                ),
                methodology=(
                    "Extract leading non-zero digits (1..9) of transaction magnitudes and compare against Benford's Law "
                    "P(d) = log10(1 + 1/d) using Nigrini's Mean Absolute Deviation (MAD) and Chi-Square goodness-of-fit. "
                    "Screen for round-number entries (amount % 100 == 0) and transactions in [0.90 * limit, 0.999 * limit] "
                    "submitted by the same preparer within 48 hours."
                ),
                statistical_or_domain_checks=[
                    "Benford First-Digit MAD Test (MAD > 0.015 indicates non-conformity / artificial numbers)",
                    "Benford Chi-Square Test (8 degrees of freedom, critical value 15.51 at alpha=0.05)",
                    "Modulo-1000 / Modulo-100 Round-Number Plug Concentration Test",
                    "Below-Approval-Threshold Clustering Test (e.g. $4,500-$4,999 under $5,000 limit or $9,500-$9,999 under $10,000 limit)",
                ],
                key_metrics=[
                    "Benford First-Digit MAD Score",
                    "Benford Chi-Square Statistic & p-value",
                    "Round-Dollar Posting Share (% count and % dollar volume)",
                    "Suspected Split-Threshold Transaction Clusters",
                ],
                priority=1 if sub_domain == "general_ledger_and_journal_audit" else 3,
            ),
            AnalysisAngle(
                angle_id="sod_and_off_hours_backdated_audit",
                title="Segregation of Duties (SoD) & Off-Hours / Backdated Posting Audit",
                business_question=(
                    "Have internal controls (SOX 404) been bypassed through self-approved journal entries "
                    "(created_by == approved_by), weekend/holiday off-hours postings, or backdated period-end adjustments?"
                ),
                methodology=(
                    "Cross-tabulate preparer (created_by/USNAM) and approver (approved_by) identities on all manual entries. "
                    "Analyze posting_date/BUDAT timestamps for Saturday/Sunday or late-night activity, and compute "
                    "backdating lag (posting_date - effective_date) to expose entries pushed retroactively into closed periods."
                ),
                statistical_or_domain_checks=[
                    "Segregation of Duties (SoD) Invariant: created_by != approved_by and approved_by is not null",
                    "Posting-to-Effective Date Lag Distribution: flag lags > 15 days or cross-fiscal-period postings",
                    "Weekend & Holiday Manual Posting Concentration by User and GL Account",
                    "Management Override Check: non-accounting executives or IT admins posting directly to Revenue/Reserve GLs",
                ],
                key_metrics=[
                    "SoD Violation Count & Dollar Exposure ($)",
                    "Backdated Cross-Period Entry Count & Mean Lag (Days)",
                    "Weekend / Off-Hours Manual Posting Volume ($)",
                    "Unapproved Manual Entry Rate (%)",
                ],
                priority=2 if sub_domain == "general_ledger_and_journal_audit" else 3,
            ),
            AnalysisAngle(
                angle_id="duplicate_invoice_and_vendor_anomaly",
                title="Duplicate Invoice & Vendor Master Anomaly Detection",
                business_question=(
                    "Are there duplicate vendor disbursements, OCR-manipulated invoice numbers, or Three-Way Match "
                    "(PO vs Goods Receipt vs Invoice) variances leaking working capital?"
                ),
                methodology=(
                    "Group AP/AR invoices by exact and fuzzy subsets of (vendor_id/LIFNR, abs(amount), invoice_date within 7 days, "
                    "normalized invoice_number/XBLNR with Levenshtein distance <= 1), while separating legitimate credit-memo reversals "
                    "(amount == -original_amount). Reconcile invoice billed quantities and unit prices against PO and Goods Receipts."
                ),
                statistical_or_domain_checks=[
                    "Exact & Fuzzy Duplicate Invoice Match on (vendor_id, abs(amount), 7-day window)",
                    "Credit-Memo Reversal Separation Check (amount == -original_amount excluded from duplicate fraud count)",
                    "Homoglyph / Suffix Invoice Number Check (e.g., INV-2040 vs INV-2040A, O vs 0, I vs 1)",
                    "Three-Way Match Price/Quantity Variance Check: invoice_amount <= po_amount and billed_qty <= received_qty",
                ],
                key_metrics=[
                    "Suspected Duplicate Invoice Exposure ($ and Pair Count)",
                    "Identified Credit-Memo Reversal Pairs",
                    "Three-Way Match Exception Rate (%)",
                    "Unreconciled Bank-to-Book Variance ($)",
                ],
                priority=1 if sub_domain == "accounts_receivable_payable_and_reconciliation" else 3,
            ),
            AnalysisAngle(
                angle_id="ar_ap_aging_and_working_capital_bridge",
                title="AR/AP Aging & Working Capital Liquidity Bridge",
                business_question=(
                    "How is cash conversion velocity evolving across AR/AP aging buckets (0-30, 31-60, 61-90, 90+ days), "
                    "and is the allowance for doubtful accounts (CECL) adequate for aged receivables?"
                ),
                methodology=(
                    "Stratify open receivables and payables into aging buckets (Current, 1-30, 31-60, 61-90, 90+ days past due). "
                    "Calculate Days Sales Outstanding (DSO), Days Payable Outstanding (DPO), Days Inventory Outstanding (DIO), "
                    "and Cash Conversion Cycle (CCC = DSO + DIO - DPO), and apply an IFRS 9 / ASC 326 CECL roll-rate matrix."
                ),
                statistical_or_domain_checks=[
                    "AR/AP Aging Stratification: [Current, 0-30, 31-60, 61-90, 90+ days]",
                    "Working Capital Velocity Check: CCC = DSO + DIO - DPO trend across periods",
                    "CECL Bad-Debt Coverage Check: Allowance_for_Doubtful_Accounts / (AR_61_90 + AR_90_Plus)",
                    "Customer Credit Limit Breach & Past-Due Roll-Rate Migration Matrix",
                ],
                key_metrics=[
                    "AR 90+ Days Past Due (% of Total AR and $)",
                    "Days Sales Outstanding (DSO) & Collection Effectiveness Index (CEI)",
                    "Days Payable Outstanding (DPO)",
                    "Cash Conversion Cycle (CCC in Days) & Net Working Capital (% of Revenue)",
                ],
                priority=1 if sub_domain == "accounts_receivable_payable_and_reconciliation" else 2,
            ),
            AnalysisAngle(
                angle_id="accrual_to_cash_quality_and_cutoff",
                title="Accrual-to-Cash Quality & Period-End Cut-Off Analysis",
                business_question=(
                    "Does reported Net Income convert cleanly into Operating Cash Flow, or do Beneish M-Score accrual ratios "
                    "and period-end revenue spikes indicate aggressive earnings management?"
                ),
                methodology=(
                    "Compare GAAP Net Income against Operating Cash Flow (CFO) via Total Accruals to Total Assets "
                    "TATA = (Net_Income - CFO) / Total_Assets and Beneish M-Score indices (DSRI, GMI, AQI, SGI, TATA). "
                    "Examine daily revenue and expense posting distributions in the final 3 days of the fiscal period vs first 3 days of the next period."
                ),
                statistical_or_domain_checks=[
                    "Total Accruals to Total Assets (TATA) Check: flag TATA > 0.05 or CFO / Net Income < 0.70",
                    "Beneish M-Score Composite Threshold Check (M > -1.78 signals potential earnings manipulation)",
                    "Period-End Cut-Off Spike Test: Last-3-Days Revenue Share vs Period Daily Mean + 2*SD",
                    "Subsequent Period Credit Memo / Reversal Surge Check (channel stuffing indicator)",
                ],
                key_metrics=[
                    "Total Accruals to Total Assets (TATA)",
                    "Operating Cash Flow to Net Income Realization Ratio",
                    "Beneish M-Score & Days Sales in Receivables Index (DSRI)",
                    "Last-3-Days Period-End Revenue Concentration (%)",
                ],
                priority=1 if sub_domain == "financial_statements_and_working_capital" else 3,
            ),
        ]
        return sorted(angles, key=lambda a: a.priority)

    def get_quality_gates(self, sub_domain: str) -> list[QualityGate]:
        """Return mandatory accounting, forensic audit, and data integrity quality gates."""
        return [
            QualityGate(
                gate_id="unbalanced_debits_credits",
                name="Double-Entry Debit vs Credit Balance Gate",
                severity="blocker",
                check_description=(
                    "Verifies that total Debits equal total Credits across the dataset and per Journal Entry / Voucher ID "
                    "(or SAP BELNR with SHKZG/DMBTR) within rounding tolerance (abs(sum(debit) - sum(credit)) <= 0.01)."
                ),
                validation_logic="abs(sum(debit) - sum(credit)) <= 0.01 globally and per voucher_id/je_id/BELNR",
                remediation=(
                    "Isolate unbalanced vouchers by grouping on je_id/voucher_id/BELNR, inspect missing split lines or "
                    "truncated ingestion batches, and halt financial reporting until debits and credits tie out."
                ),
            ),
            QualityGate(
                gate_id="segregation_of_duties_violation",
                name="Segregation of Duties (SoD) Control Gate",
                severity="blocker",
                check_description=(
                    "Detects SOX 404 internal control violations where the same user both created/prepared and approved "
                    "a journal entry or invoice (created_by == approved_by)."
                ),
                validation_logic="All rows satisfy created_by != approved_by and approved_by is not empty for posted entries",
                remediation=(
                    "Flag all self-approved vouchers for immediate substantive audit testing, revoke conflicting "
                    "ERP role permissions, and require independent controller sign-off."
                ),
            ),
            QualityGate(
                gate_id="missing_gl_or_voucher_id",
                name="Mandatory GL Account & Voucher Identifier Completeness Gate",
                severity="blocker",
                check_description=(
                    "Ensures every accounting line carries a non-null General Ledger Account code (or HKONT) "
                    "or Voucher/Document identifier (je_id, BELNR, invoice_id)."
                ),
                validation_logic="null_ratio == 0.0 on matched GL Account, Voucher/JE ID, and Invoice ID columns",
                remediation=(
                    "Quarantine unmapped ledger lines into a suspense audit table and trace back to source ERP sub-ledger headers."
                ),
            ),
            QualityGate(
                gate_id="multi_currency_unnormalized",
                name="Multi-Currency Aggregation Without FX Normalization Gate",
                severity="warning",
                check_description=(
                    "Warns when multiple distinct currency codes (currency/WAERS) exist in the dataset without a corresponding "
                    "FX rate (fx_rate/KURSF) or functional currency amount column, or when FX rates are missing."
                ),
                validation_logic="If count(distinct currency) > 1, a valid fx_rate or functional_amount column must exist with no nulls",
                remediation=(
                    "Join transaction-date spot FX rates (or period-end closing rates for Balance Sheet accounts) "
                    "and convert all monetary columns to functional currency before summing."
                ),
            ),
            QualityGate(
                gate_id="backdated_or_future_posting_anomaly",
                name="Backdated, Cut-Off Lag & Future-Dated Posting Gate",
                severity="warning",
                check_description=(
                    "Flags transactions where posting_date (BUDAT) lags effective/document date (BLDAT) by > 15 days "
                    "(cross-period backdating), posting_date precedes effective_date, or manual postings occur on weekends."
                ),
                validation_logic="0 <= (posting_date - effective_date).days <= 15 and no unauthorized cross-period backdating",
                remediation=(
                    "Audit period-end cut-off controls, verify supporting documentation for backdated accruals, "
                    "and confirm entries are recorded in the proper fiscal period."
                ),
            ),
            QualityGate(
                gate_id="sign_convention_inconsistency",
                name="Debit/Credit Sign Convention Consistency Gate",
                severity="warning",
                check_description=(
                    "Checks that explicit Debit and Credit columns contain non-negative magnitudes (>= 0) rather than "
                    "mixed negative numbers that corrupt sum(debit) - sum(credit) tie-outs."
                ),
                validation_logic="min(debit) >= 0 and min(credit) >= 0 (unless explicitly tagged as signed net balance)",
                remediation=(
                    "Standardize negative debit/credit values by normalizing reversals or shifting negative amounts "
                    "to the opposite ledger side according to ERP posting rules."
                ),
            ),
            QualityGate(
                gate_id="duplicate_invoice_or_payment",
                name="Duplicate Invoice & Double-Payment Control Gate",
                severity="warning",
                check_description=(
                    "Screens counterparty disbursements for unreversed duplicate payments: exact duplicates on "
                    "(vendor, abs(amount)) and fuzzy duplicates on normalized invoice numbers (Levenshtein <= 1) "
                    "with +/-3% amount tolerance inside a 30-day invoice-date window. Legitimate credit-memo "
                    "reversal pairs (+X vs -X) are excluded first."
                ),
                validation_logic=(
                    "duplicate_cluster_count == 0 across the exact and fuzzy layers (credit memos paired first); "
                    "not applicable when no counterparty + invoice-amount dimension exists"
                ),
                remediation=(
                    "Hold payment on flagged duplicate pairs, recover double disbursements, and require "
                    "three-way match verification plus vendor invoice-number uniqueness controls in the AP workflow."
                ),
            ),
            QualityGate(
                gate_id="three_way_match_bypass",
                name="Procure-to-Pay Three-Way Match (PO vs GRN vs Invoice) Gate",
                severity="warning",
                check_description=(
                    "Re-performs the three-way match on every PO-backed invoice line: the invoiced amount must not "
                    "exceed the purchase order by more than 10% and every PO-backed invoice must carry a non-null, "
                    "positive goods-receipt amount."
                ),
                validation_logic=(
                    "invoice_amount <= po_amount x 1.10 and goods_receipt_amount > 0 for every PO-backed line; "
                    "not applicable when no po_amount + invoice-amount columns coexist"
                ),
                remediation=(
                    "Block payment on price-variant invoices pending an approved PO change order and investigate "
                    "missing goods receipts for phantom-goods billing or bypassed receiving controls."
                ),
            ),
            QualityGate(
                gate_id="voucher_sequence_gap",
                name="Sequential Voucher Number Completeness Gate",
                severity="warning",
                check_description=(
                    "Verifies journal-entry / voucher document numbering is contiguous within every (entity, fiscal "
                    "period) group holding at least 5 numbered vouchers -- the CAQ JET 'gaps in JE number sequence' "
                    "query and a PCAOB Audit Focus population-completeness concern. Sample-like extracts "
                    "(missing-number ratio > 30% of the observed range) are excluded rather than flagged."
                ),
                validation_logic=(
                    "no missing document numbers in any (entity, period) group with >= 5 numbered vouchers and a "
                    "missing-number ratio <= 30%; not applicable when no voucher/document identifier column exists"
                ),
                remediation=(
                    "Trace missing voucher numbers to ERP deletion logs and archive tables: gaps may indicate "
                    "suppressed or deleted entries that break JE population completeness."
                ),
            ),
        ]

    def _extract_double_entry_totals(
        self,
        profile: DatasetProfile,
        rows: list[dict[str, Any]],
        debit_cols: list[str],
        credit_cols: list[str],
        shkzg_cols: list[str],
        sap_amt_cols: list[str],
        voucher_cols: list[str],
    ) -> tuple[bool, float, float, dict[str, float], list[str]]:
        """Extract (parsed_any, total_debit, total_credit, voucher_balances, affected_cols) for standard or SAP schemas."""
        total_debit = 0.0
        total_credit = 0.0
        voucher_balances: dict[str, float] = {}
        parsed_any = False
        affected_cols: list[str] = []

        if debit_cols and credit_cols:
            affected_cols = list(dict.fromkeys(debit_cols + credit_cols))
            if rows:
                for row in rows:
                    d_vals = [self._to_float(row.get(dc)) for dc in debit_cols]
                    c_vals = [self._to_float(row.get(cc)) for cc in credit_cols]
                    if any(v is not None for v in d_vals) or any(v is not None for v in c_vals):
                        parsed_any = True
                        dv = sum(v or 0.0 for v in d_vals)
                        cv = sum(v or 0.0 for v in c_vals)
                        total_debit += dv
                        total_credit += cv
                        if voucher_cols:
                            v_key = str(row.get(voucher_cols[0]) or "").strip()
                            if v_key and v_key.lower() not in _NULL_STRINGS:
                                voucher_balances[v_key] = voucher_balances.get(v_key, 0.0) + (dv - cv)
            else:
                d_col = debit_cols[0]
                c_col = credit_cols[0]
                d_schema = profile.get_column(d_col)
                c_schema = profile.get_column(c_col)
                if d_schema and c_schema and d_schema.sample_values and c_schema.sample_values:
                    d_vals = [self._to_float(v) for v in d_schema.sample_values]
                    c_vals = [self._to_float(v) for v in c_schema.sample_values]
                    if any(v is not None for v in d_vals) and any(v is not None for v in c_vals):
                        parsed_any = True
                        total_debit = sum(v or 0.0 for v in d_vals)
                        total_credit = sum(v or 0.0 for v in c_vals)

        elif shkzg_cols and sap_amt_cols and rows:
            ind_col = shkzg_cols[0]
            amt_col = sap_amt_cols[0]
            affected_cols = [ind_col, amt_col]
            for row in rows:
                ind_raw = str(row.get(ind_col) or "").strip().lower()
                amt_val = self._to_float(row.get(amt_col))
                if amt_val is not None and ind_raw:
                    parsed_any = True
                    mag = abs(amt_val)
                    dv = mag if ind_raw in _DEBIT_INDICATORS else 0.0
                    cv = mag if ind_raw in _CREDIT_INDICATORS else 0.0
                    total_debit += dv
                    total_credit += cv
                    if voucher_cols:
                        v_key = str(row.get(voucher_cols[0]) or "").strip()
                        if v_key and v_key.lower() not in _NULL_STRINGS:
                            voucher_balances[v_key] = voucher_balances.get(v_key, 0.0) + (dv - cv)

        return parsed_any, total_debit, total_credit, voucher_balances, affected_cols

    # ------------------------------------------------------------------
    # Shared forensic engines (consumed by BOTH evaluate_quality_gates and
    # compute_real_data_findings so promoted gates and findings never drift).
    # ------------------------------------------------------------------
    def _layered_duplicate_scan(
        self,
        rows: list[dict[str, Any]],
        v_col: str,
        a_col: str,
        inv_col: str | None,
        inv_date_col: str | None,
    ) -> dict[str, Any]:
        """Layered duplicate-payment scan.

        Layer 0 pairs credit-memo reversals (+X vs -X) first so they never
        count as duplicate payments. Layer 1 groups on exact
        (vendor, abs(amount)). Layer 2 adds fuzzy OCR-variant matching:
        Levenshtein <= 1 on the normalized invoice number, +/-3% amount
        tolerance, and a 30-day invoice-date window. Union-find merges the
        layers so exposure is never double-counted.
        """
        records: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            v_id = self._clean_str(r.get(v_col))
            amt = self._to_float(r.get(a_col))
            if v_id and amt is not None and abs(amt) > 0.0:
                inv_no = self._clean_str(r.get(inv_col)) if inv_col else ""
                records.append(
                    {
                        "pos": len(records),
                        "idx": idx,
                        "vendor": v_id.upper(),
                        "amount": amt,
                        "inv_no": inv_no or f"row_{idx}",
                        "norm": self._normalize_invoice_no(inv_no),
                        "date": self._parse_date(r.get(inv_date_col)) if inv_date_col else None,
                    }
                )

        grouped_by_vendor_mag: dict[tuple[str, float], list[dict[str, Any]]] = {}
        for rec in records:
            key = (rec["vendor"], round(abs(rec["amount"]), 2))
            grouped_by_vendor_mag.setdefault(key, []).append(rec)

        reversal_pairs: list[str] = []
        for (v_id, mag), recs in grouped_by_vendor_mag.items():
            pos_items = [rec for rec in recs if rec["amount"] > 0]
            neg_items = [rec for rec in recs if rec["amount"] < 0]
            if pos_items and neg_items:
                reversal_pairs.append(
                    f"{v_id}:${mag:,.2f} ({pos_items[0]['inv_no']} vs {neg_items[0]['inv_no']})"
                )

        parent = list(range(len(records)))

        def _uf_find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def _uf_union(i: int, j: int) -> bool:
            ri, rj = _uf_find(i), _uf_find(j)
            if ri == rj:
                return False
            parent[ri] = rj
            return True

        for recs in grouped_by_vendor_mag.values():
            pos_items = [rec for rec in recs if rec["amount"] > 0]
            for k in range(1, len(pos_items)):
                _uf_union(pos_items[0]["pos"], pos_items[k]["pos"])

        FUZZY_AMOUNT_TOLERANCE = 0.03
        FUZZY_DATE_WINDOW_DAYS = 30
        by_vendor: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            if rec["amount"] > 0:
                by_vendor.setdefault(rec["vendor"], []).append(rec)

        fuzzy_pair_count = 0
        for v_id, v_recs in by_vendor.items():
            if len(v_recs) < 2:
                continue
            for i in range(len(v_recs)):
                for j in range(i + 1, len(v_recs)):
                    ra, rb = v_recs[i], v_recs[j]
                    if not ra["norm"] or not rb["norm"]:
                        continue
                    if round(abs(ra["amount"]), 2) == round(abs(rb["amount"]), 2):
                        continue
                    if not self._levenshtein_le_one(ra["norm"], rb["norm"]):
                        continue
                    max_amt = max(abs(ra["amount"]), abs(rb["amount"]))
                    if abs(ra["amount"] - rb["amount"]) > FUZZY_AMOUNT_TOLERANCE * max_amt:
                        continue
                    if (
                        ra["date"]
                        and rb["date"]
                        and abs((ra["date"] - rb["date"]).days) > FUZZY_DATE_WINDOW_DAYS
                    ):
                        continue
                    if _uf_union(ra["pos"], rb["pos"]):
                        fuzzy_pair_count += 1

        comp_members: dict[int, list[dict[str, Any]]] = {}
        for rec in records:
            if rec["amount"] > 0:
                comp_members.setdefault(_uf_find(rec["pos"]), []).append(rec)

        clusters: list[dict[str, Any]] = []
        pair_evidence: list[dict[str, Any]] = []
        for members in comp_members.values():
            if len(members) < 2:
                continue
            members.sort(key=lambda rec: rec["pos"])
            exposure = sum(rec["amount"] for rec in members[1:])
            invs = [rec["inv_no"] for rec in members]
            v_id = members[0]["vendor"]
            mags_equal = len({round(abs(rec["amount"]), 2) for rec in members}) == 1
            if mags_equal:
                label = f"{v_id}:${abs(members[0]['amount']):,.2f} ({', '.join(invs[:3])})"
            else:
                label = (
                    f"{v_id}:${abs(members[0]['amount']):,.2f} "
                    f"({invs[0]} vs {invs[1]}) [fuzzy:ocr-variant]"
                )
            clusters.append(
                {
                    "vendor": v_id,
                    "label": label,
                    "exposure": exposure,
                    "invoices": invs,
                    "members": members,
                }
            )
            for other in members[1:]:
                first = members[0]
                if first["inv_no"] == other["inv_no"]:
                    pattern = "exact"
                elif first["norm"] == other["norm"]:
                    pattern = "normalized-equal"
                elif self._levenshtein_le_one(first["norm"], other["norm"]):
                    pattern = "ocr-variant"
                else:
                    pattern = "amount-only"
                pair_evidence.append(
                    {
                        "vendor": v_id,
                        "invoice_a": first["inv_no"],
                        "invoice_b": other["inv_no"],
                        "amount_a": round(abs(first["amount"]), 2),
                        "amount_b": round(abs(other["amount"]), 2),
                        "amount_delta_pct": round(
                            abs(first["amount"] - other["amount"])
                            / max(abs(first["amount"]), abs(other["amount"]))
                            * 100.0,
                            2,
                        ),
                        "date_gap_days": (
                            abs((first["date"] - other["date"]).days)
                            if first["date"] and other["date"]
                            else None
                        ),
                        "match_pattern": pattern,
                    }
                )

        clusters.sort(key=lambda c: (-c["exposure"], c["label"]))
        return {
            "reversal_pairs": reversal_pairs,
            "clusters": clusters,
            "fuzzy_pair_count": fuzzy_pair_count,
            "pair_evidence": pair_evidence,
        }

    def _three_way_match_exceptions(
        self,
        rows: list[dict[str, Any]],
        po_col: str,
        inv_col: str,
        grn_col: str | None,
        tolerance: float = 0.10,
    ) -> tuple[list[str], list[str], float]:
        """Re-perform the three-way match: returns (price_variance_rows,
        missing_gr_rows, overbilling_dollars)."""
        price_variance_rows: list[str] = []
        missing_gr_rows: list[str] = []
        variance_dollars = 0.0
        for idx, r in enumerate(rows):
            po = self._to_float(r.get(po_col))
            inv = self._to_float(r.get(inv_col))
            if po is not None and inv is not None and po > 0.0 and inv > 0.0:
                if inv > po * (1.0 + tolerance):
                    over_pct = (inv / po - 1.0) * 100.0
                    variance_dollars += inv - po
                    price_variance_rows.append(
                        f"row {idx}: {inv_col}={inv:,.2f} > {po_col}={po:,.2f} x 1.10 "
                        f"(+{over_pct:.1f}% over PO)"
                    )
            if po is not None and po > 0.0 and grn_col:
                grn = self._to_float(r.get(grn_col))
                if grn is None or grn <= 0.0:
                    missing_gr_rows.append(
                        f"row {idx}: PO-backed invoice with missing/zero {grn_col} (goods receipt bypass)"
                    )
        return price_variance_rows, missing_gr_rows, variance_dollars

    def _voucher_sequence_gap_groups(
        self,
        rows: list[dict[str, Any]],
        voucher_col: str,
        entity_col: str | None,
        period_col: str | None,
    ) -> tuple[list[dict[str, Any]], int, int, int]:
        """Extract trailing voucher numbers per (entity, fiscal period) and
        detect missing document numbers. Returns (gap_groups, evaluated_groups,
        sample_like_groups, total_gap_count). Groups with fewer than 5 numbered
        vouchers are not evaluated; groups whose missing-number ratio exceeds
        30% of the observed range are sample-like and suppressed."""
        seq_groups: dict[tuple[str, str], set[int]] = {}
        for r in rows:
            v_key = self._clean_str(r.get(voucher_col))
            if not v_key:
                continue
            num = self._trailing_number(v_key)
            if num is None:
                continue
            ent = self._clean_str(r.get(entity_col)) if entity_col else ""
            per = self._clean_str(r.get(period_col)) if period_col else ""
            seq_groups.setdefault((ent or "ALL", per or "ALL"), set()).add(num)

        gap_groups: list[dict[str, Any]] = []
        evaluated_groups = 0
        sample_like_groups = 0
        total_gap_count = 0
        for (ent, per), nums in seq_groups.items():
            if len(nums) < 5:
                continue
            evaluated_groups += 1
            lo, hi = min(nums), max(nums)
            # P0 fix (real-data validation, Chicago payments OOM): compute the
            # missing count ARITHMETICALLY. Materializing set(range(lo+1, hi))
            # over real voucher keys (trillion-scale trailing numbers) caused a
            # MemoryError at every input size. All nums are distinct within
            # [lo, hi], so missing = span+1 - present.
            missing_count = (hi - lo + 1) - len(nums)
            if missing_count <= 0:
                continue
            span = hi - lo
            missing_ratio = missing_count / span if span else 0.0
            # Sample missing ids without materializing the range: take at most
            # 3 ids from the start of each consecutive-number gap, max 10 total.
            sample_missing: list[int] = []
            prev = lo
            for n in sorted(nums):
                if n - prev > 1 and len(sample_missing) < 10:
                    sample_missing.extend(range(prev + 1, min(prev + 4, n)))
                prev = n
            missing = sample_missing[:10] or [lo + 1]
            if missing_ratio <= 0.30:
                gap_groups.append(
                    {
                        "entity": ent,
                        "period": per,
                        "voucher_count": len(nums),
                        "sequence_range": [lo, hi],
                        "missing_count": missing_count,
                        "missing_numbers": missing,
                    }
                )
                total_gap_count += missing_count
            else:
                sample_like_groups += 1
        return gap_groups, evaluated_groups, sample_like_groups, total_gap_count

    def evaluate_quality_gates(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[GateCheckResult]:
        """Evaluate all 6 accounting quality gates against DatasetProfile and sample_rows."""
        rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
        results: list[GateCheckResult] = []

        def find_cols(exact_names: tuple[str, ...], substrings: tuple[str, ...] = ()) -> list[str]:
            matched: list[str] = []
            for col in profile.columns:
                cl = col.name.lower()
                if cl in exact_names or any(s in cl for s in substrings):
                    matched.append(col.name)
            return matched

        debit_cols = find_cols(
            ("debit", "dr", "debit_amount", "debit_amt", "dr_amount", "entered_dr", "debitamt", "contract_asset_dr"),
            ("debit", "entered_dr", "_dr"),
        )
        credit_cols = find_cols(
            (
                "credit",
                "cr",
                "credit_amount",
                "credit_amt",
                "cr_amount",
                "entered_cr",
                "creditamt",
                "billed_deferred_revenue_cr",
                "recognized_revenue_cr",
            ),
            ("credit", "entered_cr", "_cr"),
        )
        shkzg_cols = find_cols(("shkzg", "dc_indicator", "dr_cr", "d_c"), ("shkzg", "dc_ind"))
        sap_amt_cols = find_cols(("dmbtr", "wrbtr", "amount", "line_amount"), ("dmbtr", "wrbtr"))
        voucher_cols = find_cols(
            (
                "je_id",
                "je_header_id",
                "journal_id",
                "journal_entry_id",
                "voucher_id",
                "voucher_no",
                "belnr",
                "tranid",
                "txnid",
                "expense_report_id",
                "recon_line_id",
                "asset_id",
                "contract_id",
                "payroll_voucher_id",
                "ic_voucher_id",
                "pcard_voucher_id",
                "doc_id",
                "entry_id",
            ),
            ("je_id", "je_header", "voucher", "journal_id", "belnr", "tranid", "txnid", "expense_report_id", "recon_line_id", "asset_id", "contract_id"),
        )
        invoice_cols = find_cols(
            ("invoice_id", "invoice_no", "invoice_number", "xblnr"),
            ("invoice_id", "invoice_no", "xblnr", "invoice"),
        )
        gl_cols = find_cols(
            (
                "gl_account",
                "gl_account_no",
                "account_code",
                "account_id",
                "account_no",
                "coa",
                "hkont",
                "saknr",
                "code_combination_id",
                "accountref",
                "gl_cash_account",
                "gl_asset_account",
                "gl_revenue_account",
                "gl_payroll_account",
                "gl_ic_account",
                "gl_cost_center",
            ),
            ("gl_account", "gl_", "account_code", "coa", "hkont", "saknr", "code_combination_id", "accountref"),
        )

        # ------------------------------------------------------------------
        # Gate 1: Unbalanced Debits vs Credits (Standard or SAP SHKZG+DMBTR)
        # ------------------------------------------------------------------
        parsed_any, total_debit, total_credit, voucher_balances, dc_cols = self._extract_double_entry_totals(
            profile, rows, debit_cols, credit_cols, shkzg_cols, sap_amt_cols, voucher_cols
        )
        if dc_cols:
            imbalance = abs(total_debit - total_credit)
            unbalanced_vouchers = [vk for vk, bal in voucher_balances.items() if abs(bal) > 0.01]

            if parsed_any and (imbalance > 0.01 or unbalanced_vouchers):
                detail_parts = [
                    f"Double-entry balance failure: Sum(Debits)={total_debit:,.2f} vs Sum(Credits)={total_credit:,.2f} "
                    f"(imbalance={imbalance:,.2f} > 0.01 tolerance)."
                ]
                if unbalanced_vouchers:
                    detail_parts.append(
                        f"Unbalanced vouchers ({len(unbalanced_vouchers)}): {', '.join(unbalanced_vouchers[:5])}."
                    )
                results.append(
                    GateCheckResult(
                        gate_id="unbalanced_debits_credits",
                        passed=False,
                        severity="blocker",
                        details=" ".join(detail_parts),
                        affected_columns=dc_cols + (voucher_cols[:1] if unbalanced_vouchers else []),
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="unbalanced_debits_credits",
                        passed=True,
                        severity="blocker",
                        details=(
                            f"Double-entry balance verified across {', '.join(dc_cols)}: "
                            f"Sum(Debits)={total_debit:,.2f} == Sum(Credits)={total_credit:,.2f} (imbalance={imbalance:,.4f})."
                        ),
                        affected_columns=dc_cols,
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="unbalanced_debits_credits",
                    passed=True,
                    severity="info",
                    details="No paired explicit debit/credit or SAP SHKZG/DMBTR columns present; double-entry tie-out deferred to control account reconciliation.",
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 2: Segregation of Duties (SoD) Violation (created_by == approved_by)
        # ------------------------------------------------------------------
        creator_cols = find_cols(
            ("created_by", "prepared_by", "entered_by", "posted_by", "usnam", "user_id", "preparer_id"),
            ("created_by", "prepared_by", "entered_by", "posted_by", "usnam"),
        )
        approver_cols = find_cols(
            ("approved_by", "approver_id", "reviewed_by", "reviewer_id", "authorized_by"),
            ("approved_by", "approver", "reviewed_by"),
        )
        if creator_cols and approver_cols:
            cr_col = creator_cols[0]
            ap_col = approver_cols[0]
            violating_users: list[str] = []
            missing_approvers = 0
            for row in rows:
                c_user = self._clean_str(row.get(cr_col))
                a_user = self._clean_str(row.get(ap_col))
                if c_user and not a_user:
                    missing_approvers += 1
                elif c_user and a_user and c_user.lower() == a_user.lower():
                    violating_users.append(c_user)

            if violating_users or missing_approvers > 0:
                msg_parts: list[str] = []
                if violating_users:
                    unique_violators = sorted(set(violating_users))
                    msg_parts.append(
                        f"SOX 404 Segregation of Duties (SoD) violation in {len(violating_users)} row(s): "
                        f"{cr_col} == {ap_col} for user(s) {', '.join(unique_violators)}."
                    )
                if missing_approvers > 0:
                    msg_parts.append(f"{missing_approvers} row(s) have missing/unapproved {ap_col}.")
                results.append(
                    GateCheckResult(
                        gate_id="segregation_of_duties_violation",
                        passed=False,
                        severity="blocker",
                        details=" ".join(msg_parts),
                        affected_columns=[cr_col, ap_col],
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="segregation_of_duties_violation",
                        passed=True,
                        severity="blocker",
                        details=f"Segregation of Duties verified: {cr_col} != {ap_col} across all inspected rows.",
                        affected_columns=[cr_col, ap_col],
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="segregation_of_duties_violation",
                    passed=True,
                    severity="info",
                    details="No paired creator/approver columns present in schema to evaluate Segregation of Duties.",
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 3: Missing GL Account or Voucher / Document Identifiers
        # ------------------------------------------------------------------
        id_cols = list(dict.fromkeys(gl_cols + voucher_cols + invoice_cols))
        if not id_cols:
            fin_cols = find_cols(
                ("trial_balance", "ebitda", "revenue", "total_assets", "account_name", "line_item"),
                ("account", "ebitda", "revenue", "assets", "liabilities"),
            )
            if not fin_cols:
                results.append(
                    GateCheckResult(
                        gate_id="missing_gl_or_voucher_id",
                        passed=False,
                        severity="blocker",
                        details="Dataset lacks any recognizable GL Account code, Voucher/JE ID (BELNR), or Invoice identifier column.",
                        affected_columns=[],
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="missing_gl_or_voucher_id",
                        passed=True,
                        severity="blocker",
                        details=f"Financial statement line identifiers present ({', '.join(fin_cols[:3])}).",
                        affected_columns=fin_cols[:3],
                    )
                )
        else:
            null_id_cols: list[str] = []
            for col_name in id_cols:
                col_schema = profile.get_column(col_name)
                if col_schema and col_schema.null_ratio > 0.0:
                    null_id_cols.append(f"{col_name} (null_ratio={col_schema.null_ratio:.1%})")
                elif rows:
                    null_cnt = sum(1 for r in rows if not self._clean_str(r.get(col_name)))
                    if null_cnt > 0:
                        null_id_cols.append(f"{col_name} ({null_cnt} null/blank rows)")

            if null_id_cols:
                results.append(
                    GateCheckResult(
                        gate_id="missing_gl_or_voucher_id",
                        passed=False,
                        severity="blocker",
                        details=f"Missing/null accounting identifiers detected in: {', '.join(null_id_cols)}.",
                        affected_columns=[c.split(" ")[0] for c in null_id_cols],
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="missing_gl_or_voucher_id",
                        passed=True,
                        severity="blocker",
                        details=f"All accounting identifier columns ({', '.join(id_cols)}) are 100% populated.",
                        affected_columns=id_cols,
                    )
                )

        # ------------------------------------------------------------------
        # Gate 4: Multi-Currency Aggregation Without FX Normalization
        # ------------------------------------------------------------------
        curr_cols = find_cols(("currency", "curr", "currency_code", "txn_currency", "waers"), ("currency", "waers"))
        fx_cols = find_cols(
            ("fx_rate", "exchange_rate", "kursf", "functional_amount", "reporting_amount", "usd_amount", "dmbtr"),
            ("fx_rate", "exchange_rate", "kursf", "functional_amount"),
        )
        # Note: if both DMBTR (local currency) and WRBTR (doc currency) exist, DMBTR is the FX-normalized amount
        if "dmbtr" in [c.lower() for c in fx_cols] and not any(c.name.lower() == "wrbtr" for c in profile.columns):
            fx_cols = [c for c in fx_cols if c.lower() != "dmbtr"]

        if curr_cols:
            c_name = curr_cols[0]
            c_schema = profile.get_column(c_name)
            distinct_currs: set[str] = set()
            for r in rows:
                val = self._clean_str(r.get(c_name))
                if val:
                    distinct_currs.add(val.upper())
            if c_schema:
                for val in c_schema.sample_values:
                    cleaned = self._clean_str(val)
                    if cleaned:
                        distinct_currs.add(cleaned.upper())

            multi_curr = len(distinct_currs) > 1 or (c_schema is not None and c_schema.unique_count > 1)
            missing_fx = not fx_cols
            if fx_cols and rows:
                fx_c = fx_cols[0]
                if any(self._to_float(r.get(fx_c)) in (None, 0.0) for r in rows):
                    missing_fx = True

            if multi_curr and missing_fx:
                results.append(
                    GateCheckResult(
                        gate_id="multi_currency_unnormalized",
                        passed=False,
                        severity="warning",
                        details=(
                            f"Multi-currency dataset detected ({', '.join(sorted(distinct_currs)) or 'multiple currencies'}) "
                            f"in `{c_name}` without a complete FX rate or functional currency column."
                        ),
                        affected_columns=[c_name] + fx_cols,
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="multi_currency_unnormalized",
                        passed=True,
                        severity="warning",
                        details=(
                            f"Currency check passed on `{c_name}` "
                            f"({'single currency' if not multi_curr else 'FX normalization column present'})."
                        ),
                        affected_columns=[c_name] + fx_cols,
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="multi_currency_unnormalized",
                    passed=True,
                    severity="info",
                    details="Single functional currency assumed (no multi-currency column present).",
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 5: Backdated / Future-Dated / Cut-Off Posting Anomalies
        # ------------------------------------------------------------------
        post_cols = find_cols(
            ("posting_date", "post_date", "posted_at", "entry_date", "budat"),
            ("posting_date", "post_date", "budat"),
        )
        eff_cols = find_cols(
            ("effective_date", "document_date", "doc_date", "invoice_date", "transaction_date", "bldat"),
            ("effective_date", "document_date", "invoice_date", "bldat"),
        )
        if post_cols and rows:
            p_col = post_cols[0]
            e_col = eff_cols[0] if eff_cols else None
            anomalies: list[str] = []
            for idx, r in enumerate(rows):
                p_dt = self._parse_date(r.get(p_col))
                e_dt = self._parse_date(r.get(e_col)) if e_col else None
                if p_dt and e_dt:
                    lag = (p_dt - e_dt).days
                    if lag > 15:
                        anomalies.append(f"row {idx}: backdated lag={lag}d ({p_col}={p_dt} vs {e_col}={e_dt})")
                    elif lag < 0:
                        anomalies.append(f"row {idx}: pre-dated posting ({p_col}={p_dt} < {e_col}={e_dt})")
                if p_dt and p_dt.year >= 2099:
                    anomalies.append(f"row {idx}: invalid far-future posting_date={p_dt}")

            if anomalies:
                results.append(
                    GateCheckResult(
                        gate_id="backdated_or_future_posting_anomaly",
                        passed=False,
                        severity="warning",
                        details=f"Detected {len(anomalies)} posting date cut-off anomaly(ies): {'; '.join(anomalies[:3])}.",
                        affected_columns=[p_col] + ([e_col] if e_col else []),
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="backdated_or_future_posting_anomaly",
                        passed=True,
                        severity="warning",
                        details="All inspected posting and effective dates fall within normal period cut-off windows.",
                        affected_columns=[p_col] + ([e_col] if e_col else []),
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="backdated_or_future_posting_anomaly",
                    passed=True,
                    severity="info",
                    details="No paired posting_date/effective_date sample rows to evaluate backdating lag.",
                    affected_columns=post_cols + eff_cols,
                )
            )

        # ------------------------------------------------------------------
        # Gate 6: Sign Convention Inconsistency
        # ------------------------------------------------------------------
        neg_cols: list[str] = []
        for col_name in debit_cols + credit_cols:
            has_neg = False
            for r in rows:
                val = self._to_float(r.get(col_name))
                if val is not None and val < 0.0:
                    has_neg = True
                    break
            col_schema = profile.get_column(col_name)
            if not has_neg and col_schema:
                for sv in col_schema.sample_values:
                    val = self._to_float(sv)
                    if val is not None and val < 0.0:
                        has_neg = True
                        break
            if has_neg:
                neg_cols.append(col_name)

        if neg_cols:
            results.append(
                GateCheckResult(
                    gate_id="sign_convention_inconsistency",
                    passed=False,
                    severity="warning",
                    details=(
                        f"Negative values found in explicit Debit/Credit columns ({', '.join(neg_cols)}). "
                        "Explicit Debit and Credit columns should contain non-negative magnitudes (>= 0)."
                    ),
                    affected_columns=neg_cols,
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate_id="sign_convention_inconsistency",
                    passed=True,
                    severity="warning",
                    details="Debit/Credit sign conventions are consistent (non-negative magnitudes).",
                    affected_columns=debit_cols + credit_cols,
                )
            )

        # ------------------------------------------------------------------
        # Gate 7: Duplicate Invoice / Double-Payment (layered exact + fuzzy)
        # ------------------------------------------------------------------
        dup_vendor_cols = find_cols(
            ("vendor_id", "vendor", "supplier_id", "lifnr", "customer_id", "kunnr"),
            ("vendor", "supplier", "lifnr", "kunnr"),
        )
        if not dup_vendor_cols:
            dup_vendor_cols = find_cols(("employee_id", "employee_no"), ("employee_id", "employee_no"))
        dup_amt_cols = find_cols(
            ("invoice_amount", "amount", "dmbtr", "wrbtr", "payable_balance", "debit", "credit"),
            ("invoice_amount", "amount", "dmbtr", "wrbtr", "payable"),
        )
        dup_disb_cols = [
            c for c in dup_amt_cols if not c.lower().startswith(("po_", "grn_", "goods_receipt"))
        ] or dup_amt_cols
        if dup_vendor_cols and dup_disb_cols and rows:
            dv_col = dup_vendor_cols[0]
            da_col = dup_disb_cols[0]
            d_inv_col = invoice_cols[0] if invoice_cols else (voucher_cols[0] if voucher_cols else None)
            d_inv_date_col = next(
                (
                    c
                    for c in (
                        find_cols(("invoice_date",), ("invoice_date",))
                        + find_cols(("document_date",), ("document_date",))
                        + find_cols(("expense_date",), ("expense_date",))
                        + find_cols(("posting_date", "budat"), ("posting_date", "budat"))
                    )
                    if c
                ),
                None,
            )
            scan = self._layered_duplicate_scan(rows, dv_col, da_col, d_inv_col, d_inv_date_col)
            clusters = scan["clusters"]
            if clusters:
                dup_exposure = sum(c["exposure"] for c in clusters)
                results.append(
                    GateCheckResult(
                        gate_id="duplicate_invoice_or_payment",
                        passed=False,
                        severity="warning",
                        details=(
                            f"Detected {len(clusters)} suspected duplicate payment cluster(s) across the layered "
                            f"exact + fuzzy scan ({dv_col}, {da_col}): exposure=${dup_exposure:,.2f}. "
                            f"Clusters: {'; '.join(c['label'] for c in clusters[:3])}. "
                            f"{len(scan['reversal_pairs'])} legitimate credit-memo reversal pair(s) excluded."
                        ),
                        affected_columns=[dv_col, da_col] + ([d_inv_col] if d_inv_col else []),
                        evidence={
                            "duplicate_cluster_count": len(clusters),
                            "duplicate_exposure_amount": round(dup_exposure, 2),
                            "fuzzy_duplicate_pair_count": scan["fuzzy_pair_count"],
                            "credit_memo_reversal_count": len(scan["reversal_pairs"]),
                        },
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="duplicate_invoice_or_payment",
                        passed=True,
                        severity="warning",
                        details=(
                            f"No unreversed duplicate counterparty disbursements detected across the layered "
                            f"exact + fuzzy scan ({dv_col}, {da_col}); "
                            f"{len(scan['reversal_pairs'])} credit-memo reversal pair(s) correctly separated."
                        ),
                        affected_columns=[dv_col, da_col] + ([d_inv_col] if d_inv_col else []),
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="duplicate_invoice_or_payment",
                    passed=True,
                    severity="info",
                    details="No counterparty + invoice-amount dimension present; duplicate payment screen not applicable.",
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 8: Three-Way Match (PO vs Goods Receipt vs Invoice)
        # ------------------------------------------------------------------
        po_amt_cols = find_cols(("po_amount",), ("po_amount",))
        grn_amt_cols = find_cols(
            ("grn_amount", "goods_receipt_amount", "grn_value"),
            ("grn_amount", "goods_receipt_amount"),
        )
        if po_amt_cols and dup_disb_cols and rows:
            g_po_col = po_amt_cols[0]
            g_inv_col = dup_disb_cols[0]
            g_grn_col = grn_amt_cols[0] if grn_amt_cols else None
            g_price_rows, g_missing_gr_rows, g_variance = self._three_way_match_exceptions(
                rows, g_po_col, g_inv_col, g_grn_col, 0.10
            )
            if g_price_rows or g_missing_gr_rows:
                results.append(
                    GateCheckResult(
                        gate_id="three_way_match_bypass",
                        passed=False,
                        severity="warning",
                        details=(
                            f"Three-way match bypass on {len(g_price_rows) + len(g_missing_gr_rows)} PO-backed "
                            f"invoice line(s): {len(g_price_rows)} price variance(s) beyond 10% of PO "
                            f"(overbilling=${g_variance:,.2f}) and {len(g_missing_gr_rows)} missing/zero goods "
                            f"receipt(s). First exceptions: {'; '.join((g_price_rows + g_missing_gr_rows)[:2])}."
                        ),
                        affected_columns=[g_po_col, g_inv_col] + ([g_grn_col] if g_grn_col else []),
                        evidence={
                            "price_variance_count": len(g_price_rows),
                            "missing_gr_count": len(g_missing_gr_rows),
                            "overbilling_exposure": round(g_variance, 2),
                        },
                    )
                )
            else:
                results.append(
                    GateCheckResult(
                        gate_id="three_way_match_bypass",
                        passed=True,
                        severity="warning",
                        details=(
                            f"Three-way match verified on {len(rows)} PO-backed invoice line(s): no invoice "
                            f"exceeds {g_po_col} by more than 10%"
                            + (" and all goods receipts are present." if g_grn_col else ".")
                        ),
                        affected_columns=[g_po_col, g_inv_col] + ([g_grn_col] if g_grn_col else []),
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="three_way_match_bypass",
                    passed=True,
                    severity="info",
                    details="No PO + invoice-amount column pair present; three-way match not applicable.",
                    affected_columns=[],
                )
            )

        # ------------------------------------------------------------------
        # Gate 9: Sequential Voucher / Document Number Completeness
        # ------------------------------------------------------------------
        if voucher_cols and rows:
            g_entity_cols = find_cols(
                ("entity_id", "entity_code", "bukrs", "company_code", "subsidiary"),
                ("entity_id", "entity_code", "bukrs", "company_code", "subsidiary"),
            )
            g_period_cols = find_cols(
                ("fiscal_period", "gjahr", "monat", "postingperiod"),
                ("fiscal_period", "gjahr", "postingperiod"),
            )
            g_gap_groups, g_evaluated, g_sample_like, g_total_missing = self._voucher_sequence_gap_groups(
                rows,
                voucher_cols[0],
                g_entity_cols[0] if g_entity_cols else None,
                g_period_cols[0] if g_period_cols else None,
            )
            if g_gap_groups:
                group_desc = "; ".join(
                    f"{g['entity']}/{g['period']}: missing {g['missing_numbers']}" for g in g_gap_groups[:3]
                )
                results.append(
                    GateCheckResult(
                        gate_id="voucher_sequence_gap",
                        passed=False,
                        severity="warning",
                        details=(
                            f"Missing document numbers in {len(g_gap_groups)} (entity, period) sequence group(s) "
                            f"of `{voucher_cols[0]}`: {g_total_missing} voucher number(s) absent. {group_desc}."
                        ),
                        affected_columns=list(voucher_cols[:1])
                        + (g_entity_cols[:1] if g_entity_cols else [])
                        + (g_period_cols[:1] if g_period_cols else []),
                        evidence={
                            "gap_group_count": len(g_gap_groups),
                            "total_gap_count": g_total_missing,
                            "sequence_gap_groups": g_gap_groups[:10],
                        },
                    )
                )
            else:
                extra = (
                    f" {g_sample_like} sample-like group(s) with > 30% missing ratio excluded."
                    if g_sample_like
                    else ""
                )
                results.append(
                    GateCheckResult(
                        gate_id="voucher_sequence_gap",
                        passed=True,
                        severity="warning",
                        details=(
                            f"Voucher numbering is contiguous within all {g_evaluated} evaluated "
                            f"(entity, period) group(s) of `{voucher_cols[0]}`.{extra}"
                        ),
                        affected_columns=list(voucher_cols[:1])
                        + (g_entity_cols[:1] if g_entity_cols else [])
                        + (g_period_cols[:1] if g_period_cols else []),
                    )
                )
        else:
            results.append(
                GateCheckResult(
                    gate_id="voucher_sequence_gap",
                    passed=True,
                    severity="info",
                    details="No voucher/document identifier column present; sequence completeness not applicable.",
                    affected_columns=[],
                )
            )

        return results

    def compute_real_data_findings(
        self,
        profile: DatasetProfile,
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> list[DomainFinding]:
        """Execute quantitative forensic accounting, Benford's Law, duplicate invoice, and SoD audits on sample_rows."""
        rows = [r for r in (sample_rows or []) if isinstance(r, dict) and r]
        findings: list[DomainFinding] = []

        def find_cols(exact_names: tuple[str, ...], substrings: tuple[str, ...] = ()) -> list[str]:
            matched: list[str] = []
            for col in profile.columns:
                cl = col.name.lower()
                if cl in exact_names or any(s in cl for s in substrings):
                    matched.append(col.name)
            return matched

        debit_cols = find_cols(
            ("debit", "dr", "debit_amount", "debit_amt", "dr_amount", "entered_dr", "debitamt", "contract_asset_dr"),
            ("debit", "entered_dr", "_dr"),
        )
        credit_cols = find_cols(
            (
                "credit",
                "cr",
                "credit_amount",
                "credit_amt",
                "cr_amount",
                "entered_cr",
                "creditamt",
                "billed_deferred_revenue_cr",
                "recognized_revenue_cr",
            ),
            ("credit", "entered_cr", "_cr"),
        )
        shkzg_cols = find_cols(("shkzg", "dc_indicator", "dr_cr", "d_c"), ("shkzg", "dc_ind"))
        sap_amt_cols = find_cols(("dmbtr", "wrbtr", "amount", "line_amount"), ("dmbtr", "wrbtr"))
        voucher_cols = find_cols(
            (
                "je_id",
                "je_header_id",
                "journal_id",
                "journal_entry_id",
                "voucher_id",
                "voucher_no",
                "belnr",
                "tranid",
                "txnid",
                "expense_report_id",
                "recon_line_id",
                "asset_id",
                "contract_id",
                "payroll_voucher_id",
                "ic_voucher_id",
                "pcard_voucher_id",
                "doc_id",
                "entry_id",
            ),
            ("je_id", "je_header", "voucher", "journal_id", "belnr", "tranid", "txnid", "expense_report_id", "recon_line_id", "asset_id", "contract_id"),
        )
        invoice_cols = find_cols(
            ("invoice_id", "invoice_no", "invoice_number", "xblnr"),
            ("invoice_id", "invoice_no", "xblnr", "invoice"),
        )
        gl_cols = find_cols(
            (
                "gl_account",
                "gl_account_no",
                "account_code",
                "account_id",
                "account_no",
                "coa",
                "hkont",
                "saknr",
                "code_combination_id",
                "accountref",
                "gl_cash_account",
                "gl_asset_account",
                "gl_revenue_account",
                "gl_payroll_account",
                "gl_ic_account",
                "gl_cost_center",
                "trial_balance_account",
            ),
            ("gl_account", "gl_", "account_code", "coa", "hkont", "saknr", "code_combination_id", "accountref"),
        )
        monetary_cols = find_cols(
            (
                "debit",
                "credit",
                "entered_dr",
                "entered_cr",
                "debitamt",
                "creditamt",
                "dmbtr",
                "wrbtr",
                "amount",
                "invoice_amount",
                "po_amount",
                "grn_amount",
                "open_ar_balance",
                "bad_debt_reserve",
                "bank_stmt_amount",
                "gl_book_amount",
                "historical_cost_debit",
                "net_book_value",
                "net_income",
                "operating_cash_flow",
                "payable_balance",
                "receivable_balance",
                "revenue",
                "cogs",
                "ebitda",
                "total_assets",
            ),
            (
                "debit",
                "credit",
                "_dr",
                "_cr",
                "dmbtr",
                "wrbtr",
                "amount",
                "balance",
                "revenue",
                "ebitda",
                "assets",
                "net_income",
                "cash_flow",
                "book_value",
            ),
        )

        # ------------------------------------------------------------------
        # 1. Global & Voucher-Level Double-Entry Tie-Out
        # ------------------------------------------------------------------
        parsed_any, total_debit, total_credit, voucher_balances, dc_cols = self._extract_double_entry_totals(
            profile, rows, debit_cols, credit_cols, shkzg_cols, sap_amt_cols, voucher_cols
        )
        if parsed_any and dc_cols:
            imbalance = round(abs(total_debit - total_credit), 2)
            unbalanced_vouchers = sorted(
                vk for vk, bal in voucher_balances.items() if abs(bal) > 0.01
            )
            is_unbalanced = imbalance > 0.01 or len(unbalanced_vouchers) > 0
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_double_entry_tie_out",
                    title="Global & Voucher-Level Double-Entry Tie-Out",
                    severity="critical" if is_unbalanced else "insight",
                    metric_name="net_debit_credit_imbalance",
                    metric_value={
                        "total_debit": round(total_debit, 2),
                        "total_credit": round(total_credit, 2),
                        "net_imbalance": imbalance,
                        "voucher_count": len(voucher_balances),
                        "unbalanced_voucher_count": len(unbalanced_vouchers),
                        "unbalanced_vouchers": unbalanced_vouchers[:10],
                    },
                    interpretation=(
                        f"Ledger tie-out across {', '.join(dc_cols)}: Sum(Debits)={total_debit:,.2f}, "
                        f"Sum(Credits)={total_credit:,.2f}, Net Imbalance={imbalance:,.2f}. "
                        + (
                            f"Found {len(unbalanced_vouchers)} unbalanced voucher(s): {', '.join(unbalanced_vouchers[:5])}."
                            if unbalanced_vouchers
                            else "All inspected vouchers balance to zero."
                        )
                    ),
                    recommended_action=(
                        "Quarantine unbalanced voucher IDs and reconcile truncated split lines before trial balance roll-up."
                        if is_unbalanced
                        else "Proceed with account-class Trial Balance reconciliation and Benford forensic screening."
                    ),
                    affected_columns=dc_cols + (voucher_cols[:1] if voucher_cols else []),
                )
            )

        # ------------------------------------------------------------------
        # 1b. Extract-Provenance Block (Round 7, P1.5 — L08 F9/F10)
        #     Row count + control totals + per-period counts + extraction
        #     date/parameters + the nine recurring auditor IPE questions.
        # ------------------------------------------------------------------
        meta = dict(profile.metadata or {})
        ledger_axis_cols = list(
            dict.fromkeys(voucher_cols + gl_cols + debit_cols + credit_cols + shkzg_cols + sap_amt_cols)
        )
        if rows and (monetary_cols or ledger_axis_cols):
            period_prov_cols = find_cols(
                ("fiscal_period", "period", "gjahr", "monat", "posting_period", "fiscal_year"),
                ("fiscal_period", "posting_period"),
            )
            per_period_counts: dict[str, int] = {}
            if period_prov_cols:
                pp_col = period_prov_cols[0]
                for r in rows:
                    pv = self._clean_str(r.get(pp_col))
                    if pv:
                        per_period_counts[pv] = per_period_counts.get(pv, 0) + 1
            else:
                pp_date_cols = find_cols(("posting_date", "budat", "post_date"), ("posting_date", "budat"))
                if pp_date_cols:
                    pp_col = pp_date_cols[0]
                    for r in rows:
                        p_dt = self._parse_date(r.get(pp_col))
                        if p_dt:
                            pv = f"{p_dt.year:04d}-{p_dt.month:02d}"
                            per_period_counts[pv] = per_period_counts.get(pv, 0) + 1
            control_totals: dict[str, dict[str, Any]] = {}
            for mc in monetary_cols[:3]:
                col_sum = 0.0
                col_count = 0
                for r in rows:
                    v = self._to_float(r.get(mc))
                    if v is not None:
                        col_sum += v
                        col_count += 1
                if col_count:
                    control_totals[mc] = {"sum": round(col_sum, 2), "non_null_count": col_count}
            provenance_keys = (
                "extraction_date", "extract_parameters", "source_system", "data_source",
                "control_totals", "generation_mode", "completeness_proof", "accuracy_proof",
                "manipulation_protection", "closer_source", "report_logic", "scope", "system_controls",
            )
            provenance_present = any(
                k in meta and meta.get(k) not in (None, "", [], {}) for k in provenance_keys
            )
            ipe_checklist = self._ipe_checklist(meta)
            ipe_unanswered = sum(1 for q in ipe_checklist if not q["answered"])
            period_counts_capped = dict(sorted(per_period_counts.items())[:12])
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_extract_provenance",
                    title="Extract Provenance & IPE Checklist (row counts, control totals, extraction date & parameters)",
                    severity="info" if provenance_present else "warning",
                    metric_name="extract_provenance",
                    metric_value={
                        "row_count": len(rows),
                        "control_totals": control_totals,
                        "per_period_row_counts": period_counts_capped,
                        "per_period_counts_truncated": len(per_period_counts) > 12,
                        "extraction_date": meta.get("extraction_date"),
                        "extract_parameters": meta.get("extract_parameters"),
                        "provenance_metadata_keys_present": sorted(
                            k for k in provenance_keys if k in meta and meta.get(k) not in (None, "", [], {})
                        ),
                        "provenance_metadata_present": provenance_present,
                        "ipe_checklist": ipe_checklist,
                        "ipe_questions_unanswered": ipe_unanswered,
                    },
                    interpretation=(
                        f"Extract carries {len(rows)} row(s)"
                        + (
                            f", per-period row counts {period_counts_capped}"
                            if period_counts_capped
                            else ""
                        )
                        + (
                            f", control totals {control_totals}. "
                            "Provenance metadata was supplied (extraction date/parameters/source system): "
                            "these are now STATED completeness & accuracy claims — corroborate them against the "
                            "source system before relying on the population (AS 1105: information produced by "
                            "the entity must be tested)."
                            if provenance_present
                            else (
                                f", control totals {control_totals or 'not computable (no amount column)'}. "
                                "UNPROVEN EXTRACT: no provenance metadata (extraction date, report parameters, source "
                                "system) was supplied with this dataset. About 17% of PCAOB-inspected audits (2021 and "
                                "2022 cycles) had data-and-reports (IPC) deficiencies where accuracy/completeness of "
                                "company-produced information was not sufficiently tested — an extract used as audit "
                                "evidence without a completeness/accuracy proof fails AS 1105."
                            )
                        )
                        + f" Nine IPE questions answered: {9 - ipe_unanswered}/9."
                    ),
                    recommended_action=(
                        "Supply extract provenance as request metadata (extraction_date, extract_parameters, "
                        "source_system, control_totals, ...) and reconcile the computed row counts/control totals "
                        "against the source-system report; answer the nine IPE questions in the workpapers."
                    ),
                    affected_columns=list(control_totals)[:3] or ledger_axis_cols[:2],
                )
            )

        # ------------------------------------------------------------------
        # 1c. Trial-Balance / Control-Total Reconciliation (Round 7, P1.5 —
        #     L08 F7/F9/F12): optional second input via request metadata key
        #     `trial_balance` = [{account, period, balance}]. Sum of lines per
        #     account-period must equal the TB movement for the period.
        # ------------------------------------------------------------------
        tb_input = meta.get("trial_balance")
        tb_entries: list[dict[str, Any]] = []
        if isinstance(tb_input, list):
            for entry in tb_input:
                if not isinstance(entry, dict):
                    continue
                tb_acct = self._clean_str(
                    entry.get("account") or entry.get("account_code") or entry.get("gl_account") or entry.get("hkont")
                )
                tb_bal = next(
                    (
                        self._to_float(entry.get(k))
                        for k in ("balance", "tb_balance", "movement", "amount")
                        if entry.get(k) is not None
                    ),
                    None,
                )
                tb_per = self._clean_str(
                    entry.get("period") or entry.get("fiscal_period") or entry.get("gjahr") or entry.get("fiscal_year")
                )
                if tb_acct and tb_bal is not None:
                    tb_entries.append({"account": tb_acct, "period": tb_per, "balance": tb_bal})

        has_line_data = bool(rows and (gl_cols or debit_cols or credit_cols or shkzg_cols or sap_amt_cols))
        if tb_entries or has_line_data:
            gl_col = gl_cols[0] if gl_cols else None
            period_tb_cols = find_cols(
                ("fiscal_period", "period", "gjahr", "monat", "posting_period", "fiscal_year"),
                ("fiscal_period", "posting_period"),
            )
            per_col = period_tb_cols[0] if period_tb_cols else None
            period_derived = False
            if not per_col:
                pd_tb_cols = find_cols(("posting_date", "budat", "post_date"), ("posting_date", "budat"))
                if pd_tb_cols:
                    per_col = pd_tb_cols[0]
                    period_derived = True
            line_sums: dict[tuple[str, str], float] = {}
            if gl_col:
                for r in rows:
                    acct = self._clean_str(r.get(gl_col))
                    if not acct:
                        continue
                    if per_col:
                        if period_derived:
                            p_dt = self._parse_date(r.get(per_col))
                            per = f"{p_dt.year:04d}-{p_dt.month:02d}" if p_dt else ""
                        else:
                            per = self._clean_str(r.get(per_col))
                    else:
                        per = ""
                    if debit_cols and credit_cols:
                        dv = sum(self._to_float(r.get(dc)) or 0.0 for dc in debit_cols)
                        cv = sum(self._to_float(r.get(cc)) or 0.0 for cc in credit_cols)
                        contrib = cv - dv
                    elif shkzg_cols and sap_amt_cols:
                        amt = self._to_float(r.get(sap_amt_cols[0]))
                        ind = self._clean_str(r.get(shkzg_cols[0])).lower()
                        if amt is None:
                            continue
                        if ind in _DEBIT_INDICATORS:
                            contrib = -abs(amt)
                        elif ind in _CREDIT_INDICATORS:
                            contrib = abs(amt)
                        else:
                            contrib = amt
                    elif sap_amt_cols:
                        amt = self._to_float(r.get(sap_amt_cols[0]))
                        if amt is None:
                            continue
                        contrib = amt
                    else:
                        continue
                    key = (acct.upper(), (per or "").upper())
                    line_sums[key] = line_sums.get(key, 0.0) + contrib

            tb_map: dict[tuple[str, str], float] = {}
            for e in tb_entries:
                key = (e["account"].upper(), (e["period"] or "").upper())
                tb_map[key] = tb_map.get(key, 0.0) + e["balance"]
            if not per_col:
                # No period dimension on the lines: compare at account level.
                tb_map_account: dict[tuple[str, str], float] = {}
                for e in tb_entries:
                    k = (e["account"].upper(), "")
                    tb_map_account[k] = tb_map_account.get(k, 0.0) + e["balance"]
                tb_map = tb_map_account

            if not tb_entries:
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_tb_reconciliation",
                        title="Trial-Balance / Control-Total Reconciliation (population completeness)",
                        severity="info",
                        metric_name="tb_reconciliation",
                        metric_value={
                            "tb_supplied": False,
                            "completeness_status": "unproven",
                            "message": (
                                "completeness unproven — PCAOB's #1 JE-testing deficiency is untested "
                                "population completeness (PCAOB Audit Focus 2025)"
                            ),
                        },
                        interpretation=(
                            "No trial balance / control-total input was supplied (request metadata key `trial_balance`, "
                            "a list of {account, period, balance}). Debits equaling credits is a necessary but "
                            "insufficient completeness check: completeness unproven — PCAOB's #1 JE-testing deficiency "
                            "is untested population completeness (PCAOB Audit Focus 2025)."
                        ),
                        recommended_action=(
                            "Supply the trial balance as request metadata `trial_balance=[{account, period, balance}]` "
                            "so line-item sums per account-period can be reconciled against TB movement before any "
                            "journal-entry testing is reported."
                        ),
                        affected_columns=gl_cols[:1],
                    )
                )
            elif not gl_col:
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_tb_reconciliation",
                        title="Trial-Balance / Control-Total Reconciliation (population completeness)",
                        severity="warning",
                        metric_name="tb_reconciliation",
                        metric_value={
                            "tb_supplied": True,
                            "tb_entry_count": len(tb_entries),
                            "completeness_status": "not_reconcilable",
                            "message": "trial balance supplied but the line data has no GL account column",
                        },
                        interpretation=(
                            f"A trial balance with {len(tb_entries)} entries was supplied, but the line data has no "
                            "GL account column, so lines cannot be summed per account to reconcile against the TB."
                        ),
                        recommended_action=(
                            "Add an account column (gl_account/account_code/HKONT) to the line extract, or reconcile "
                            "manually; do not claim population completeness from this extract alone."
                        ),
                        affected_columns=[],
                    )
                )
            else:
                mismatches: list[dict[str, Any]] = []
                compared = 0
                convention_votes: Counter = Counter()
                for key in sorted(set(tb_map) | set(line_sums)):
                    tb_bal = tb_map.get(key)
                    movement = line_sums.get(key, 0.0)
                    if tb_bal is None:
                        mismatches.append(
                            {
                                "account": key[0],
                                "period": key[1],
                                "tb_balance": None,
                                "lines_movement": round(movement, 2),
                                "difference": None,
                                "kind": "lines_without_tb",
                            }
                        )
                        continue
                    compared += 1
                    tol = max(0.01, abs(tb_bal) * 1e-9)
                    if abs(tb_bal - movement) <= tol:
                        convention_votes["movement_direct"] += 1
                    elif abs(tb_bal + movement) <= tol:
                        convention_votes["debit_positive_tb"] += 1
                    else:
                        mismatches.append(
                            {
                                "account": key[0],
                                "period": key[1],
                                "tb_balance": round(tb_bal, 2),
                                "lines_movement": round(movement, 2),
                                "difference": round(tb_bal - movement, 2),
                                "kind": "balance_mismatch",
                            }
                        )
                sign_convention = convention_votes.most_common(1)[0][0] if convention_votes else None
                reconciled = not mismatches
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_tb_reconciliation",
                        title="Trial-Balance / Control-Total Reconciliation (population completeness)",
                        severity="info" if reconciled else "warning",
                        metric_name="tb_reconciliation",
                        metric_value={
                            "tb_supplied": True,
                            "tb_entry_count": len(tb_entries),
                            "accounts_compared": compared,
                            "mismatch_count": len(mismatches),
                            "mismatches": mismatches[:10],
                            "sign_convention": sign_convention,
                            "tolerance": 0.01,
                            "reconciled": reconciled,
                            "completeness_status": "reconciled" if reconciled else "mismatch",
                            "reconciliation_basis": (
                                "sum of lines per (account, period) vs trial-balance movement — SAP guidance: "
                                "line items summed by account should equal the TB movement for the period (L08 F12)"
                            ),
                        },
                        interpretation=(
                            (
                                f"Population reconciles to the trial balance: {compared} account-period(s) tie out "
                                f"(sign convention: {sign_convention}). Completeness evidence is present — the JE "
                                "population sums per account-period equal the TB movement."
                            )
                            if reconciled
                            else (
                                f"TB reconciliation mismatch: {len(mismatches)} of {compared + len(mismatches)} "
                                "account-period(s) do not tie out. Per-account diffs: "
                                + "; ".join(
                                    f"{m['account']}/{m['period'] or 'ALL'}: TB "
                                    f"{m['tb_balance'] if m['tb_balance'] is not None else 'absent'} vs lines "
                                    f"{m['lines_movement']}, difference {m['difference'] if m['difference'] is not None else 'n/a'}"
                                    for m in mismatches[:3]
                                )
                                + ". Either entries are missing/extra in this extract or the TB does not describe this population."
                            )
                        ),
                        recommended_action=(
                            "Reconciled: retain this evidence with the JE testing output."
                            if reconciled
                            else "Investigate each mismatched account-period (missing lines, wrong period mapping, or an incomplete extract); do not report JE-testing results over an unreconciled population."
                        ),
                        affected_columns=gl_cols[:1],
                    )
                )

        # ------------------------------------------------------------------
        # 1d. ERP Sign-Convention Detector (Round 7, P1.5 — L08 F11)
        #     Unsigned amount column + D/C-indicator (SHKZG-like) column.
        #     Name-pattern based; documented SAP-sig conventions: DMBTR/WRBTR
        #     are unsigned, SHKZG carries the side (S=debit, H=credit).
        # ------------------------------------------------------------------
        if sap_amt_cols and shkzg_cols and not (debit_cols and credit_cols):
            erp_amt_col = sap_amt_cols[0]
            erp_flag_col = shkzg_cols[0]
            erp_vals = [v for v in (self._to_float(r.get(erp_amt_col)) for r in rows) if v is not None]
            erp_flags = sorted(
                {
                    self._clean_str(r.get(erp_flag_col)).upper()
                    for r in rows
                    if self._clean_str(r.get(erp_flag_col))
                }
            )
            erp_unsigned = bool(erp_vals) and all(v >= 0.0 for v in erp_vals) and any(v > 0.0 for v in erp_vals)
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_erp_sign_convention",
                    title="ERP Sign-Convention Detector (unsigned amounts + debit/credit indicator)",
                    severity="warning" if erp_unsigned else "insight",
                    metric_name="erp_sign_convention",
                    metric_value={
                        "amount_column": erp_amt_col,
                        "dc_indicator_column": erp_flag_col,
                        "distinct_dc_indicators": erp_flags,
                        "parsed_amount_count": len(erp_vals),
                        "negative_amount_count": sum(1 for v in erp_vals if v < 0.0),
                        "unsigned_amounts_detected": erp_unsigned,
                        "sap_signature": "DMBTR/WRBTR (unsigned) + SHKZG (S=debit, H=credit)",
                    },
                    interpretation=(
                        "unsigned amounts + debit/credit flag — sum without sign = turnover, not balance "
                        "(SAP DMBTR/WRBTR pattern): every parsed "
                        f"`{erp_amt_col}` value is >= 0 while `{erp_flag_col}` carries the debit/credit side. "
                        "Summing the raw amount column produces gross turnover; any balance check over the raw "
                        "column passes or fails for the wrong reason."
                        if erp_unsigned
                        else f"`{erp_amt_col}` carries both signs alongside `{erp_flag_col}` — the sign convention is unambiguous."
                    ),
                    recommended_action=(
                        "Sign the amounts by the indicator before any aggregation (SHKZG: S=debit, H=credit — "
                        "apply the sign, or split into separate debit/credit buckets). The built-in double-entry "
                        "engine signs via the indicator, but downstream sums of the raw column must not be "
                        "reported as balances."
                        if erp_unsigned
                        else "Sign convention is unambiguous; standard tie-outs may proceed."
                    ),
                    affected_columns=[erp_amt_col, erp_flag_col],
                )
            )

        # ------------------------------------------------------------------
        # 1e. Multi-Ledger Duplicate Check (Round 7, P1.5 — L08 F11)
        #     RLDNR/ledger column present -> duplicate (company, year, doc,
        #     line) keys across parallel ledgers double-count every amount.
        #     SAP-sig: ACDOCA without an RLDNR filter double counts.
        # ------------------------------------------------------------------
        ledger_cols = find_cols(("rldnr", "ledger_code", "ledger", "ledger_id"), ("rldnr",))
        if ledger_cols and rows:
            led_col = ledger_cols[0]
            ml_company_cols = find_cols(
                ("bukrs", "company_code", "company", "entity_id", "entity_code", "subsidiary"),
                ("bukrs", "company_code"),
            )
            ml_year_cols = find_cols(("gjahr", "fiscal_year"), ("gjahr", "fiscal_year"))
            ml_doc_cols = find_cols(
                ("belnr", "doc_id", "doc_no", "document_number"), ("belnr", "document_number")
            ) or voucher_cols[:1]
            ml_line_cols = find_cols(
                ("buzei", "docln", "line_no", "line_number", "line_item", "item_no", "line_id"),
                ("buzei", "docln", "line_no", "line_number", "item_no"),
            )
            ml_missing = [
                part
                for part, cols in (
                    ("company", ml_company_cols),
                    ("fiscal_year", ml_year_cols),
                    ("document", ml_doc_cols),
                    ("line", ml_line_cols),
                )
                if not cols
            ]
            ledger_values = sorted(
                {self._clean_str(r.get(led_col)) for r in rows if self._clean_str(r.get(led_col))}
            )
            cross_dup_count = 0
            cross_dup_examples: list[str] = []
            if not ml_missing and len(ledger_values) > 1:
                key_ledgers: dict[tuple[str, str, str, str], set[str]] = {}
                for r in rows:
                    led = self._clean_str(r.get(led_col))
                    if not led:
                        continue
                    key = (
                        self._clean_str(r.get(ml_company_cols[0])),
                        self._clean_str(r.get(ml_year_cols[0])),
                        self._clean_str(r.get(ml_doc_cols[0])),
                        self._clean_str(r.get(ml_line_cols[0])),
                    )
                    key_ledgers.setdefault(key, set()).add(led)
                dups = {k: v for k, v in key_ledgers.items() if len(v) > 1}
                cross_dup_count = len(dups)
                cross_dup_examples = [
                    f"{' | '.join(k)} -> ledgers {sorted(v)}" for k, v in list(dups.items())[:5]
                ]
            ml_severity = "warning" if cross_dup_count > 0 else "info"
            ml_detail = (
                f"parallel-ledger double counting — filter RLDNR: {cross_dup_count} (company, fiscal_year, "
                f"document, line) key(s) appear under more than one ledger {ledger_values}. "
                + "; ".join(cross_dup_examples)
                if cross_dup_count
                else (
                    f"ledger column `{led_col}` present with value(s) {ledger_values or 'empty'}; "
                    + (
                        f"the (company, fiscal_year, document, line) key is incomplete (missing: {', '.join(ml_missing)}) "
                        "— cross-ledger uniqueness cannot be verified; filter RLDNR before aggregating."
                        if ml_missing
                        else "no (company, fiscal_year, document, line) key repeats across ledgers in this extract."
                        if len(ledger_values) > 1
                        else "single ledger value — no parallel-ledger risk in this extract."
                    )
                )
            )
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_multi_ledger_duplicates",
                    title="Multi-Ledger (RLDNR) Duplicate Check — parallel-ledger double counting",
                    severity=ml_severity,
                    metric_name="multi_ledger_duplicate_keys",
                    metric_value={
                        "ledger_column": led_col,
                        "ledger_values": ledger_values,
                        "key_columns": {
                            "company": ml_company_cols[0] if ml_company_cols else None,
                            "fiscal_year": ml_year_cols[0] if ml_year_cols else None,
                            "document": ml_doc_cols[0] if ml_doc_cols else None,
                            "line": ml_line_cols[0] if ml_line_cols else None,
                        },
                        "missing_key_parts": ml_missing,
                        "cross_ledger_duplicate_key_count": cross_dup_count,
                        "cross_ledger_duplicate_examples": cross_dup_examples,
                    },
                    interpretation=ml_detail,
                    recommended_action=(
                        "Filter to one ledger (e.g. RLDNR='0L' leading ledger) or aggregate per ledger; "
                        "unfiltered parallel ledgers double count every amount in ACDOCA-style extracts."
                        if cross_dup_count
                        else "Keep the RLDNR filter explicit in any extract parameters or aggregation code."
                    ),
                    affected_columns=[led_col] + [c for c in (ml_doc_cols[:1] + ml_line_cols[:1]) if c],
                )
            )

        # ------------------------------------------------------------------
        # 1f. Header / Line Reconciliation (Round 7, P1.5 — L08 F11)
        #     BELNR-like header ids: row-count-per-document sanity + 2-field
        #     join fan-out signature (company+document repeats across fiscal
        #     years). SAP-sig: BELNR is only unique within BUKRS+GJAHR.
        # ------------------------------------------------------------------
        hl_doc_cols = find_cols(
            ("belnr", "doc_id", "doc_no", "document_number"), ("belnr", "document_number")
        ) or voucher_cols[:1]
        if hl_doc_cols and rows:
            hl_doc_col = hl_doc_cols[0]
            hl_company_col = (find_cols(
                ("bukrs", "company_code", "company", "entity_id", "entity_code", "subsidiary"),
                ("bukrs", "company_code"),
            ) or [None])[0]
            hl_year_col = (find_cols(("gjahr", "fiscal_year"), ("gjahr", "fiscal_year")) or [None])[0]
            hl_line_col = (find_cols(
                ("buzei", "docln", "line_no", "line_number", "line_item", "item_no", "line_id"),
                ("buzei", "docln", "line_no", "line_number", "item_no"),
            ) or [None])[0]
            doc_line_counts: dict[str, int] = {}
            doc_line_key_counts: dict[tuple[str, str, str, str], int] = {}
            doc_years_map: dict[tuple[str, str], set[str]] = {}
            for r in rows:
                doc = self._clean_str(r.get(hl_doc_col))
                if not doc:
                    continue
                doc_line_counts[doc] = doc_line_counts.get(doc, 0) + 1
                if hl_line_col:
                    key = (
                        self._clean_str(r.get(hl_company_col)) if hl_company_col else "",
                        self._clean_str(r.get(hl_year_col)) if hl_year_col else "",
                        doc,
                        self._clean_str(r.get(hl_line_col)),
                    )
                    doc_line_key_counts[key] = doc_line_key_counts.get(key, 0) + 1
                if hl_company_col and hl_year_col:
                    cy_key = (self._clean_str(r.get(hl_company_col)), doc)
                    yr = self._clean_str(r.get(hl_year_col))
                    if yr:
                        doc_years_map.setdefault(cy_key, set()).add(yr)
            dup_line_keys = {k: c for k, c in doc_line_key_counts.items() if c > 1}
            fan_out = {k: sorted(v) for k, v in doc_years_map.items() if len(v) > 1}
            lines_per_doc = sorted(doc_line_counts.values())
            largest_docs = [
                {"document": d, "line_count": c}
                for d, c in sorted(doc_line_counts.items(), key=lambda kv: -kv[1])[:3]
            ]
            hl_severity = (
                "warning" if (dup_line_keys or fan_out) else "insight"
            )
            hl_parts: list[str] = []
            if dup_line_keys:
                hl_parts.append(
                    f"repeating (document, line) keys: {len(dup_line_keys)} key(s) with >1 row "
                    "(header/line join is multiplying rows) — examples: "
                    + "; ".join(f"{' | '.join(k)} (x{c})" for k, c in list(dup_line_keys.items())[:3])
                )
            if fan_out:
                hl_parts.append(
                    f"2-field join fan-out signature: {len(fan_out)} (company, document) pair(s) repeat across "
                    "different fiscal years — examples: "
                    + "; ".join(f"{' | '.join(k)} -> years {v}" for k, v in list(fan_out.items())[:3])
                )
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_header_line_reconciliation",
                    title="Header / Line Reconciliation (row-count-per-document sanity + 2-field join fan-out)",
                    severity=hl_severity,
                    metric_name="header_line_reconciliation",
                    metric_value={
                        "document_column": hl_doc_col,
                        "document_count": len(doc_line_counts),
                        "lines_per_document": {
                            "min": lines_per_doc[0] if lines_per_doc else 0,
                            "median": lines_per_doc[len(lines_per_doc) // 2] if lines_per_doc else 0,
                            "max": lines_per_doc[-1] if lines_per_doc else 0,
                        },
                        "largest_documents": largest_docs,
                        "duplicate_doc_line_key_count": len(dup_line_keys),
                        "two_field_join_signature_count": len(fan_out),
                        "key_columns": {
                            "company": hl_company_col,
                            "fiscal_year": hl_year_col,
                            "line": hl_line_col,
                        },
                    },
                    interpretation=(
                        (
                            "Header/line reconciliation risk: " + "; ".join(hl_parts)
                            + ". SAP convention: BELNR is only unique within company (BUKRS) + fiscal year "
                            "(GJAHR); a 2-field join on the document number silently multiplies rows "
                            "(BKPF/BSEG fan-out, L08 F11)."
                        )
                        if hl_parts
                        else (
                            f"{len(doc_line_counts)} document(s) carry {len(rows)} line rows "
                            f"(max {lines_per_doc[-1] if lines_per_doc else 0} lines per document); "
                            "no repeating (document, line) keys and no cross-year document-number reuse detected."
                        )
                    ),
                    recommended_action=(
                        "Join headers to lines on the full key (company + fiscal year + document + line) and "
                        "assert row-count before/after every join; filter RLDNR if parallel ledgers exist."
                        if hl_parts
                        else "Row-count-per-document is consistent; keep asserting join cardinality in any merge."
                    ),
                    affected_columns=[hl_doc_col] + [c for c in (hl_line_col, hl_company_col, hl_year_col) if c],
                )
            )

        # ------------------------------------------------------------------
        # 2. Nigrini's Benford's Law Digit Tests (Round 7, P1.8 hardening —
        #    L08 F1-F6): first-digit AND first-two-digit ALWAYS both computed;
        #    applicability guard (ID / account-number / date / FX-rate /
        #    policy-threshold columns refused with a reason); n floors —
        #    1,700 for the first-digit trigger (ISACA simulation basis) and
        #    5,000 for the first-two-digit trigger (Nigrini, JoA Sep 2022),
        #    with explicit floor messages below each floor; ranked spike table
        #    with the exact repeated amounts behind each spike; threshold-
        #    cluster pre-note ("$X,999 near approval limit = policy artefact");
        #    MAD with n-dependent critical context; chi-square p reported-only
        #    at ALL n (excess power at large n); indicator wording only —
        #    never a verdict, and never rerun after removing spikes.
        # ------------------------------------------------------------------
        # SAB 99 materiality / approval threshold column (consumed by the
        # severity ladders in findings 3, 4b, 9, 10 and 11).
        mat_cols = find_cols(
            ("materiality_threshold", "approval_threshold", "tolerable_misstatement"),
            ("materiality_threshold", "tolerable_misstatement"),
        )
        mat_thr: float | None = None
        mat_col_name: str | None = None
        if mat_cols and rows:
            _thr_vals = sorted(
                v
                for v in (self._to_float(r.get(mat_cols[0])) for r in rows)
                if v is not None and v > 0.0
            )
            if _thr_vals:
                mat_thr = _thr_vals[len(_thr_vals) // 2]
                mat_col_name = mat_cols[0]

        # P1.8 applicability guard: ID/account-number/date/rate/policy-threshold
        # columns carry assigned or constrained values and are refused (L08 F2/F3).
        benford_eligible_cols: list[str] = []
        benford_refused: dict[str, str] = {}
        for mc in monetary_cols:
            benford_class, benford_reason = self._benford_column_class(mc)
            if benford_class == "eligible":
                benford_eligible_cols.append(mc)
            else:
                benford_refused[mc] = f"{benford_class}: {benford_reason}"

        magnitudes: list[float] = []
        for r in rows:
            for mc in benford_eligible_cols:
                val = self._to_float(r.get(mc))
                if val is not None and abs(val) > 0.0:
                    magnitudes.append(abs(val))
        if not magnitudes:
            for mc in benford_eligible_cols:
                c_schema = profile.get_column(mc)
                if c_schema:
                    for sv in c_schema.sample_values:
                        val = self._to_float(sv)
                        if val is not None and abs(val) > 0.0:
                            magnitudes.append(abs(val))
        if not magnitudes and not benford_eligible_cols:
            # No monetary amount column matched: widen the net to any
            # numeric-parseable column and apply the same applicability
            # classification so an ID/date/rate-only schema is refused loudly.
            for col in profile.columns:
                if col.name in benford_refused:
                    continue
                parsed = 0
                checked = 0
                for v in (r.get(col.name) for r in rows[:40]):
                    if v is None or (isinstance(v, str) and not v.strip()):
                        continue
                    checked += 1
                    if self._to_float(v) is not None:
                        parsed += 1
                if checked >= 3 and parsed >= max(3, checked // 2):
                    benford_class, benford_reason = self._benford_column_class(col.name)
                    benford_refused[col.name] = f"{benford_class}: {benford_reason}"

        if not magnitudes and benford_refused:
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_benford_and_thresholds",
                    title="Benford's Law Digit Tests — Applicability Refusal (no conforming-candidate column)",
                    severity="info",
                    metric_name="benford_applicability",
                    metric_value={
                        "applicability": "refused",
                        "columns_refused": benford_refused,
                        "refusal_reason": (
                            "no monetary amount column qualifies for digit analysis: ID / account-number / "
                            "date / FX-rate / policy-threshold columns carry assigned or constrained values "
                            "and do not follow Benford's Law (L08 F2/F3)"
                        ),
                    },
                    interpretation=(
                        "Benford digit tests REFUSED for this dataset: the only numeric candidate columns are "
                        + "; ".join(f"`{c}` ({r})" for c, r in sorted(benford_refused.items()))
                        + ". Assigned numbers (document/invoice IDs, account numbers), dates, FX rates and "
                        "approval limits legitimately fail Benford; digit-testing them produces only false alarms."
                    ),
                    recommended_action=(
                        "Digit-test a monetary amount column from the transactional population instead; if the "
                        "extract has none, claim no Benford evidence either way."
                    ),
                    affected_columns=list(benford_refused)[:4],
                )
            )
        elif magnitudes:
            digit_counts: dict[int, int] = {d: 0 for d in range(1, 10)}
            first_two_counts: dict[int, int] = {d: 0 for d in range(10, 100)}
            round_count = 0
            sub_threshold_count = 0
            sub_threshold_source = (
                "default approval windows ($4.5k-$5k / $9k-$10k / $24k-$25k / $48k-$50k)"
            )
            approval_thr_cols = find_cols(("approval_threshold",), ("approval_threshold",))
            for mag in magnitudes:
                lead_d = self._leading_digit(mag)
                if lead_d in digit_counts:
                    digit_counts[lead_d] += 1
                lead_d2 = self._leading_two_digits(mag)
                if lead_d2 is not None:
                    first_two_counts[lead_d2] += 1
                if mag >= 100.0 and abs(mag % 100.0) < 1e-6:
                    round_count += 1
                if not approval_thr_cols and (
                    4500.0 <= mag < 5000.0
                    or 9000.0 <= mag < 10000.0
                    or 24000.0 <= mag < 25000.0
                    or 48000.0 <= mag < 50000.0
                ):
                    sub_threshold_count += 1
            # When an explicit approval_threshold column exists, consume it per
            # row instead of the hardcoded windows (cluster in [0.9*thr, thr)).
            if approval_thr_cols and rows:
                thr_col = approval_thr_cols[0]
                sub_threshold_source = f"approval_threshold column `{thr_col}` ([90%, 100%) of the per-row limit)"
                for r in rows:
                    thr = self._to_float(r.get(thr_col))
                    if thr is None or thr <= 0.0:
                        continue
                    for mc in monetary_cols:
                        val = self._to_float(r.get(mc))
                        if val is None or abs(val) <= 0.0:
                            continue
                        if 0.9 * thr <= abs(val) < thr:
                            sub_threshold_count += 1

            total_n = sum(digit_counts.values())
            if total_n > 0:
                actual_probs = {d: round(digit_counts[d] / total_n, 4) for d in range(1, 10)}
                mad = round(
                    sum(abs((digit_counts[d] / total_n) - BENFORD_FIRST_DIGIT_PROBS[d]) for d in range(1, 10)) / 9.0,
                    6,
                )
                chi_sq = round(
                    sum(
                        total_n
                        * (((digit_counts[d] / total_n) - BENFORD_FIRST_DIGIT_PROBS[d]) ** 2)
                        / BENFORD_FIRST_DIGIT_PROBS[d]
                        for d in range(1, 10)
                    ),
                    4,
                )
                f2d_n = sum(first_two_counts.values())
                f2d_mad: float | None = None
                f2d_spikes: list[dict[str, Any]] = []
                exact_amount_counter: Counter = Counter(round(m, 2) for m in magnitudes)
                if f2d_n > 0:
                    f2d_mad = round(
                        sum(
                            abs((first_two_counts[d] / f2d_n) - BENFORD_FIRST_TWO_DIGIT_PROBS[d])
                            for d in range(10, 100)
                        )
                        / 90.0,
                        6,
                    )
                    # P1.8 ranked spike table: top deviation bins, each carrying
                    # the exact repeated amounts behind the spike (L08 F1).
                    ranked_bins = sorted(
                        range(10, 100),
                        key=lambda d: -abs((first_two_counts[d] / f2d_n) - BENFORD_FIRST_TWO_DIGIT_PROBS[d]),
                    )[:8]
                    for d in ranked_bins:
                        bin_amounts = [
                            {"amount": a, "count": c}
                            for a, c in exact_amount_counter.most_common()
                            if self._leading_two_digits(a) == d
                        ][:3]
                        f2d_spikes.append(
                            {
                                "first_two_digits": d,
                                "actual_share": round(first_two_counts[d] / f2d_n, 4),
                                "benford_share": BENFORD_FIRST_TWO_DIGIT_PROBS[d],
                                "deviation": round(
                                    (first_two_counts[d] / f2d_n) - BENFORD_FIRST_TWO_DIGIT_PROBS[d], 4
                                ),
                                "count": first_two_counts[d],
                                "exact_amounts": bin_amounts,
                            }
                        )
                round_pct = round((round_count / len(magnitudes)) * 100.0, 2)
                # P1.8 population-size floors: a digit test may only TRIGGER
                # above its floor; below it, the MAD is report-only with an
                # explicit floor message (never a silent pass/fail).
                first_digit_eligible = total_n >= _BENFORD_FIRST_DIGIT_MIN_N
                f2d_eligible = f2d_n >= _BENFORD_FIRST_TWO_DIGIT_MIN_N
                digit_tests_reliable = first_digit_eligible
                suspicion_triggers: list[str] = []
                digit_floor_messages: list[str] = []
                if mad > 0.015:
                    if first_digit_eligible:
                        suspicion_triggers.append("first_digit_mad>0.015")
                    else:
                        digit_floor_messages.append(
                            f"first-digit MAD {mad:.4f} > 0.015 suppressed: n={total_n} < "
                            f"{_BENFORD_FIRST_DIGIT_MIN_N:,} ({_BENFORD_FIRST_DIGIT_MIN_N_BASIS}) — report-only"
                        )
                if f2d_mad is not None and f2d_mad > 0.0022:
                    if f2d_eligible:
                        suspicion_triggers.append("first_two_digit_mad>0.0022")
                    else:
                        digit_floor_messages.append(
                            f"first-two-digit MAD {round(f2d_mad, 4)} > 0.0022 suppressed: n={f2d_n} < "
                            f"{_BENFORD_FIRST_TWO_DIGIT_MIN_N:,} ({_BENFORD_FIRST_TWO_MIN_N_BASIS}) — report-only"
                        )
                if round_pct >= 50.0:
                    suspicion_triggers.append("round_number_concentration>=50pct")
                if sub_threshold_count > 0:
                    suspicion_triggers.append("sub_threshold_split")
                is_suspicious = bool(suspicion_triggers)
                # First-digit and first-two-digit are ALWAYS both computed;
                # surface any disagreement between them (L08 F5).
                fd_conforms = mad <= 0.015
                f2d_conforms = f2d_mad is None or f2d_mad <= 0.0022
                digit_tests_agree = fd_conforms == f2d_conforms
                digit_test_disagreement: str | None = None
                if not digit_tests_agree:
                    digit_test_disagreement = (
                        "first-digit MAD conforms (<=0.015) while first-two-digit MAD does not (>0.0022) — "
                        "the first-digit test alone would give false comfort (L08 F5)"
                        if fd_conforms
                        else "first-two-digit MAD conforms (<=0.0022) while first-digit MAD does not (>0.015)"
                    )
                # Exact repeated amounts + recurring/system-generated population
                # pre-check (L08 F2): stratify manual vs system before reading
                # conformity; system-generated/recurring entries legitimately
                # fail Benford.
                repeated_amounts = [
                    {"amount": a, "count": c, "share": round(c / total_n, 4)}
                    for a, c in exact_amount_counter.most_common(5)
                    if c >= 2
                ]
                top10_share = sum(c for _, c in exact_amount_counter.most_common(10)) / total_n
                recurring_population_flag = top10_share >= 0.10
                strat_cols = find_cols(
                    ("entry_source", "je_source", "entry_type", "posting_type", "recurring_flag",
                     "manual_flag", "system_generated"),
                    ("entry_source", "je_source", "manual_flag", "system_generated", "recurring"),
                )
                stratification_hint: str | None = None
                if strat_cols:
                    stratification_hint = (
                        f"column `{strat_cols[0]}` present — run the digit tests per source stratum "
                        "(manual vs system-generated); system-generated/recurring entries legitimately "
                        "fail Benford, so stratify manual vs system before reading conformity"
                    )
                elif recurring_population_flag:
                    stratification_hint = (
                        f"top-10 exact repeated amounts carry {round(top10_share * 100, 1)}% of the population — "
                        "recurring/system-generated amounts dominate; stratify manual vs system entries "
                        "before reading conformity"
                    )
                # Threshold-cluster pre-note (L08 F3): a cluster at $X,999 just
                # below an approval limit is a known policy artefact.
                threshold_cluster_note: str | None = None
                near_limit_examples: list[dict[str, Any]] = []
                if sub_threshold_count > 0:
                    threshold_cluster_note = (
                        f"{sub_threshold_count} amount(s) cluster just under a round approval limit "
                        f"({sub_threshold_source}) — a $X,999-style cluster just below the limit is a known "
                        "policy artefact of the second-signature / delegation-of-authority rule, not an "
                        "anomaly; verify the applicable approval limit before investigating"
                    )
                    if not approval_thr_cols:
                        near_limit_examples = [
                            {"amount": a, "count": c}
                            for a, c in exact_amount_counter.most_common()
                            if (
                                4500.0 <= a < 5000.0
                                or 9000.0 <= a < 10000.0
                                or 24000.0 <= a < 25000.0
                                or 48000.0 <= a < 50000.0
                            )
                        ][:3]
                chi_sq_p = round(self._chi2_sf(chi_sq, 8), 6)
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_benford_and_thresholds",
                        title="Benford's Law First-Digit & First-Two-Digit MAD, Round-Number & Threshold-Splitting Audit",
                        severity="warning" if is_suspicious else "insight",
                        metric_name="benford_first_digit_mad",
                        metric_value={
                            "applicability": "tested",
                            "columns_tested": benford_eligible_cols,
                            "columns_refused": benford_refused,
                            "sample_size": total_n,
                            "benford_mad": mad,
                            "benford_chi_square": chi_sq,
                            "benford_chi_square_p": chi_sq_p,
                            "chi_square_role": "reported_only_never_trigger",
                            "chi_square_note": (
                                "chi-square has excess power at large n (29/29 real JE populations rejected, "
                                "L08 F6) — MAD is the primary conformity statistic"
                            ),
                            "first_digit_min_n": _BENFORD_FIRST_DIGIT_MIN_N,
                            "first_digit_min_n_basis": _BENFORD_FIRST_DIGIT_MIN_N_BASIS,
                            "first_digit_trigger_eligible": first_digit_eligible,
                            "first_two_digit_mad": f2d_mad,
                            "first_two_digit_sample_size": f2d_n,
                            "first_two_digit_min_n": _BENFORD_FIRST_TWO_DIGIT_MIN_N,
                            "first_two_digit_min_n_basis": _BENFORD_FIRST_TWO_MIN_N_BASIS,
                            "first_two_digit_trigger_eligible": f2d_eligible,
                            "first_two_digit_nonconformity_threshold": 0.0022,
                            "mad_critical_value_basis": _BENFORD_MAD_CRITICAL_VALUE_BASIS,
                            "first_two_digit_top_spikes": f2d_spikes,
                            "repeated_amounts": repeated_amounts,
                            "top10_repeated_amount_share": round(top10_share, 4),
                            "recurring_population_flag": recurring_population_flag,
                            "stratification_hint": stratification_hint,
                            "digit_tests_reliable": digit_tests_reliable,
                            "digit_tests_agree": digit_tests_agree,
                            "digit_test_disagreement": digit_test_disagreement,
                            "digit_floor_messages": digit_floor_messages,
                            "suspicion_triggers": suspicion_triggers,
                            "round_number_pct": round_pct,
                            "sub_threshold_split_count": sub_threshold_count,
                            "sub_threshold_source": sub_threshold_source,
                            "threshold_cluster_note": threshold_cluster_note,
                            "near_limit_examples": near_limit_examples,
                            "leading_digit_distribution": actual_probs,
                        },
                        interpretation=(
                            f"Digit-screening INDICATOR (not a verdict) over {total_n} non-zero monetary "
                            f"entrie(s) from {', '.join(benford_eligible_cols) or 'amount columns'}: "
                            f"First-Digit MAD={mad:.4f} (Nigrini nonconformity > 0.015; trigger floor "
                            f"n>={_BENFORD_FIRST_DIGIT_MIN_N:,}, ISACA simulation basis), First-Two-Digit MAD="
                            f"{f2d_mad if f2d_mad is None else round(f2d_mad, 4)} (critical value 0.0022 — an "
                            f"ISACA simulation value, not a Nigrini band; trigger floor n>={_BENFORD_FIRST_TWO_DIGIT_MIN_N:,} "
                            f"per Nigrini JoA 2022, n={f2d_n}), Chi-Square={chi_sq:.2f} (p={chi_sq_p:.4g}, "
                            "reported-only — never a trigger; excess power at large n), "
                            f"Round-Number Share={round_pct:.1f}%, Sub-Threshold Cluster Count={sub_threshold_count} "
                            f"(source: {sub_threshold_source})."
                            + (
                                f" Top spike bin {f2d_spikes[0]['first_two_digits']} at share "
                                f"{f2d_spikes[0]['actual_share']} vs Benford "
                                f"{f2d_spikes[0]['benford_share']}, exact repeated amounts "
                                + ", ".join(
                                    f"{a['amount']:,.2f} x{a['count']}" for a in f2d_spikes[0]["exact_amounts"]
                                )
                                + "."
                                if f2d_spikes
                                else ""
                            )
                            + (
                                f" {digit_test_disagreement}."
                                if digit_test_disagreement
                                else " First-digit and first-two-digit tests agree on conformity."
                            )
                            + (
                                f" {threshold_cluster_note}."
                                if threshold_cluster_note
                                else ""
                            )
                            + (
                                f" {stratification_hint}."
                                if stratification_hint
                                else ""
                            )
                            + (
                                " " + " ".join(digit_floor_messages) + "."
                                if digit_floor_messages
                                else ""
                            )
                            + " Do not rerun the digit tests after removing spike transactions."
                        ),
                        recommended_action=(
                            "Spikes are screening indicators, not conclusions: inspect the exact repeated "
                            "amounts behind each spike bin, stratify by manual-vs-system entry source and GL "
                            "account class, and sample manual entries with round-dollar plugs or sub-threshold "
                            "clusters for voucher substantiation; never rerun the digit tests after deleting "
                            "spike rows (whack-a-mole); top-side/manual entries warrant 100% review instead of "
                            "digit tests."
                            if is_suspicious
                            else (
                                "Leading-digit distribution and round-number frequency conform to expected "
                                "organic transaction patterns; treat the digit statistics as screening "
                                "indicators only and do not rerun the tests after removing spikes."
                                + (" Stratify manual vs system entries before relying on conformity."
                                   if stratification_hint else "")
                            )
                        ),
                        affected_columns=benford_eligible_cols[:4] or monetary_cols[:4],
                    )
                )

        # ------------------------------------------------------------------
        # 3. Layered Duplicate Invoice & Credit-Memo Reversal Scan
        #    Layer 0: pair credit-memo reversals (+X vs -X) FIRST and keep them
        #             out of duplicate-payment exposure (industry practice).
        #    Layer 1: exact (vendor, abs(amount)) grouping.
        #    Layer 2: fuzzy OCR-variant matching -- Levenshtein <= 1 on the
        #             normalized invoice number +/-3% amount tolerance + a
        #             30-day invoice-date window (WA SAO / ACFE layered rules).
        # ------------------------------------------------------------------
        vendor_cols = find_cols(
            ("vendor_id", "vendor", "supplier_id", "lifnr", "customer_id", "kunnr"),
            ("vendor", "supplier", "lifnr", "kunnr"),
        )
        if not vendor_cols:
            # Corporate T&E expense reports have no vendor dimension: the employee is
            # the claiming counterparty for duplicate disbursement detection.
            vendor_cols = find_cols(("employee_id", "employee_no"), ("employee_id", "employee_no"))
        inv_amt_cols = find_cols(
            ("invoice_amount", "amount", "dmbtr", "wrbtr", "payable_balance", "debit", "credit"),
            ("invoice_amount", "amount", "dmbtr", "wrbtr", "payable"),
        )
        # Disbursement amount = invoice-side amount only (exclude PO / goods-receipt
        # companions so duplicate and three-way scans key on what was actually billed).
        disb_amt_cols = [
            c for c in inv_amt_cols if not c.lower().startswith(("po_", "grn_", "goods_receipt"))
        ] or inv_amt_cols
        if vendor_cols and disb_amt_cols and rows:
            v_col = vendor_cols[0]
            a_col = disb_amt_cols[0]
            inv_col = invoice_cols[0] if invoice_cols else (voucher_cols[0] if voucher_cols else None)
            inv_date_col = next(
                (
                    c
                    for c in (
                        find_cols(("invoice_date",), ("invoice_date",))
                        + find_cols(("document_date",), ("document_date",))
                        + find_cols(("expense_date",), ("expense_date",))
                        + find_cols(("posting_date", "budat"), ("posting_date", "budat"))
                    )
                    if c
                ),
                None,
            )

            scan = self._layered_duplicate_scan(rows, v_col, a_col, inv_col, inv_date_col)
            reversal_pairs = scan["reversal_pairs"]
            clusters = scan["clusters"]
            fuzzy_pair_count = scan["fuzzy_pair_count"]
            pair_evidence = scan["pair_evidence"]

            duplicate_exposure = sum(c["exposure"] for c in clusters)

            duplicate_severity = "warning" if clusters else "insight"
            if mat_thr is not None and clusters:
                # SAB 99 materiality ladder: exposure < 10% threshold -> insight,
                # 10%-100% -> warning, > 100% -> critical.
                exposure_ratio = duplicate_exposure / mat_thr if mat_thr > 0 else 0.0
                if exposure_ratio > 1.0:
                    duplicate_severity = "critical"
                elif exposure_ratio < 0.10:
                    duplicate_severity = "insight"
                else:
                    duplicate_severity = "warning"
            else:
                exposure_ratio = None

            findings.append(
                DomainFinding(
                    finding_id="acct_finding_duplicate_invoices_and_reversals",
                    title="Layered Duplicate Invoice (Exact + Fuzzy OCR) & Credit-Memo Reversal Forensic Scan",
                    severity=duplicate_severity,
                    metric_name="duplicate_invoice_exposure",
                    metric_value={
                        "duplicate_cluster_count": len(clusters),
                        "duplicate_exposure_amount": round(duplicate_exposure, 2),
                        "duplicate_clusters": [c["label"] for c in clusters[:10]],
                        "duplicate_cluster_patterns": [
                            {
                                "vendor": c["vendor"],
                                "invoices": c["invoices"][:3],
                                "exposure": round(c["exposure"], 2),
                                "match_pattern": next(
                                    (e["match_pattern"] for e in pair_evidence
                                     if e["vendor"] == c["vendor"] and e["invoice_a"] in c["invoices"]),
                                    "unknown",
                                ),
                            }
                            for c in clusters[:10]
                        ],
                        "fuzzy_duplicate_pair_count": fuzzy_pair_count,
                        "duplicate_pair_evidence": pair_evidence[:10],
                        "credit_memo_reversal_count": len(reversal_pairs),
                        "credit_memo_reversals": reversal_pairs[:10],
                        "materiality_threshold": mat_thr,
                        "materiality_threshold_column": mat_col_name,
                        "exposure_pct_of_materiality": (
                            round(exposure_ratio, 4) if exposure_ratio is not None else None
                        ),
                        "fuzzy_match_rule": (
                            "Levenshtein<=1 on normalized invoice_no AND |amount_delta|<=3% "
                            "AND invoice dates within 30 days (credit memos paired first)"
                        ),
                    },
                    interpretation=(
                        f"Layered counterparty disbursement scan across ({v_col}, {a_col}"
                        + (f", {inv_col}" if inv_col else "")
                        + "): exact layer groups on (vendor, abs(amount)); fuzzy layer adds "
                        "normalized-invoice Levenshtein<=1 with +/-3% amount tolerance inside a 30-day "
                        f"date window. Detected {len(clusters)} suspected duplicate cluster(s) "
                        f"(exposure=${duplicate_exposure:,.2f}; fuzzy-only pairs={fuzzy_pair_count}) "
                        f"and separated {len(reversal_pairs)} legitimate credit-memo reversal pair(s)."
                        + (
                            f" SAB 99 materiality scaling: exposure is {exposure_ratio:.1%} of the "
                            f"{mat_col_name} ({mat_thr:,.2f})."
                            if exposure_ratio is not None
                            else ""
                        )
                    ),
                    recommended_action=(
                        "Hold disbursement on flagged duplicate invoice pairs (fuzzy pairs indicate OCR "
                        "re-submission or amount-perturbed double payment) and verify three-way match "
                        "against original Goods Receipts."
                        if clusters
                        else "No unreversed duplicate counterparty invoices detected in sample."
                    ),
                    affected_columns=[v_col, a_col] + ([inv_col] if inv_col else []),
                )
            )

        # ------------------------------------------------------------------
        # 4. Segregation of Duties (SoD), Weekend Postings & Cut-Off Backdating Scan
        # ------------------------------------------------------------------
        creator_cols = find_cols(
            ("created_by", "prepared_by", "entered_by", "posted_by", "usnam", "user_id", "employee_id", "employee_no"),
            ("created_by", "prepared_by", "entered_by", "posted_by", "usnam", "employee_id", "employee_no"),
        )
        approver_cols = find_cols(
            ("approved_by", "approver_id", "reviewed_by", "reviewer_id"),
            ("approved_by", "approver", "reviewed_by"),
        )
        post_cols = find_cols(
            ("posting_date", "post_date", "posted_at", "entry_date", "budat", "trandate", "txndate", "gl_posting_date"),
            ("posting_date", "post_date", "budat", "trandate", "txndate"),
        )
        eff_cols = find_cols(
            ("effective_date", "document_date", "doc_date", "invoice_date", "bldat", "expense_date", "bank_stmt_date", "acquisition_date"),
            ("effective_date", "document_date", "invoice_date", "bldat", "expense_date", "bank_stmt_date"),
        )

        if rows and (creator_cols or post_cols):
            cr_col = creator_cols[0] if creator_cols else None
            ap_col = approver_cols[0] if approver_cols else None
            p_col = post_cols[0] if post_cols else None
            e_col = eff_cols[0] if eff_cols else None
            v_col = voucher_cols[0] if voucher_cols else None

            sod_vouchers: list[str] = []
            weekend_vouchers: list[str] = []
            backdated_vouchers: list[str] = []

            for idx, r in enumerate(rows):
                v_id = self._clean_str(r.get(v_col)) if v_col else f"row_{idx}"
                if cr_col and ap_col:
                    c_u = self._clean_str(r.get(cr_col))
                    a_u = self._clean_str(r.get(ap_col))
                    if c_u and a_u and c_u.lower() == a_u.lower():
                        sod_vouchers.append(f"{v_id}({c_u})")
                if p_col:
                    p_dt = self._parse_date(r.get(p_col))
                    if p_dt and p_dt.weekday() in (5, 6):
                        weekend_vouchers.append(f"{v_id}({p_dt.isoformat()})")
                    if p_dt and e_col:
                        e_dt = self._parse_date(r.get(e_col))
                        if e_dt and (p_dt - e_dt).days > 15:
                            backdated_vouchers.append(f"{v_id}(+{(p_dt - e_dt).days}d)")

            has_control_breach = bool(sod_vouchers or weekend_vouchers or backdated_vouchers)
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_sod_weekend_and_backdating",
                    title="SOX 404 Segregation of Duties (SoD), Weekend & Backdated Cut-Off Scan",
                    severity="critical" if sod_vouchers else ("warning" if has_control_breach else "insight"),
                    metric_name="internal_control_exception_count",
                    metric_value={
                        "sod_violation_count": len(sod_vouchers),
                        "sod_vouchers": sod_vouchers[:10],
                        "weekend_posting_count": len(weekend_vouchers),
                        "weekend_vouchers": weekend_vouchers[:10],
                        "backdated_cutoff_count": len(backdated_vouchers),
                        "backdated_vouchers": backdated_vouchers[:10],
                    },
                    interpretation=(
                        f"Internal control scan across {len(rows)} row(s): SoD self-approvals={len(sod_vouchers)}, "
                        f"Weekend (Sat/Sun) postings={len(weekend_vouchers)}, "
                        f"Backdated cut-off lags (>15d)={len(backdated_vouchers)}."
                    ),
                    recommended_action=(
                        "Escalate self-approved and backdated vouchers to Internal Audit for SOX 404 substantive testing."
                        if has_control_breach
                        else "All inspected entries satisfy SoD, business-day posting, and period cut-off controls."
                    ),
                    affected_columns=[c for c in (cr_col, ap_col, p_col, e_col) if c],
                )
            )

        # ------------------------------------------------------------------
        # 4b. ISA 240 ¶A44 Rare-Account / Rare-User Posting Test + Composite
        #     Per-Voucher JE Risk Score (additive, ranked top-10)
        # ------------------------------------------------------------------
        JE_RISK_WEIGHTS: dict[str, int] = {
            "sod": 35,
            "rare_account": 25,
            "rare_user": 20,
            "weekend": 20,
            "backdated": 20,
            "round_amount": 15,
        }
        if rows and voucher_cols and (gl_cols or creator_cols):
            v_col4b = voucher_cols[0]
            gl_col4b = gl_cols[0] if gl_cols else None
            cr_col4b = creator_cols[0] if creator_cols else None
            ap_col4b = approver_cols[0] if approver_cols else None
            p_col4b = post_cols[0] if post_cols else None
            e_col4b = eff_cols[0] if eff_cols else None

            def _row_amount(r: dict[str, Any]) -> float | None:
                dv = 0.0
                cv = 0.0
                for c in debit_cols:
                    val = self._to_float(r.get(c))
                    if val is not None:
                        dv += val
                for c in credit_cols:
                    val = self._to_float(r.get(c))
                    if val is not None:
                        cv += val
                if (debit_cols or credit_cols) and (abs(dv) > 0.0 or abs(cv) > 0.0):
                    return max(abs(dv), abs(cv))
                if shkzg_cols and sap_amt_cols:
                    sap = self._to_float(r.get(sap_amt_cols[0]))
                    if sap is not None and abs(sap) > 0.0:
                        return abs(sap)
                if disb_amt_cols:
                    alt = self._to_float(r.get(disb_amt_cols[0]))
                    if alt is not None and abs(alt) > 0.0:
                        return abs(alt)
                return None

            account_counts: dict[str, int] = {}
            user_counts: dict[str, int] = {}
            for r in rows:
                if gl_col4b:
                    acct = self._clean_str(r.get(gl_col4b))
                    if acct:
                        account_counts[acct] = account_counts.get(acct, 0) + 1
                if cr_col4b:
                    user = self._clean_str(r.get(cr_col4b))
                    if user:
                        user_counts[user] = user_counts.get(user, 0) + 1

            def _rare_entities(counts: dict[str, int]) -> set[str]:
                """Seldom-used accounts / infrequent posters: entities in the low
                posting-frequency tail (count <= max(1, max_count // 2)) -- only
                when the population has >= 3 distinct entities and a dominant
                frequent entity (max count >= 3), so uniformly sparse samples
                are not flagged."""
                if len(counts) < 3:
                    return set()
                max_count = max(counts.values())
                if max_count < 3:
                    return set()
                threshold = max(1, max_count // 2)
                return {k for k, c in counts.items() if c <= threshold}

            rare_accounts = _rare_entities(account_counts)
            rare_users = _rare_entities(user_counts)

            voucher_info: dict[str, dict[str, Any]] = {}
            for idx, r in enumerate(rows):
                v_key = self._clean_str(r.get(v_col4b)) or f"row_{idx}"
                info = voucher_info.setdefault(
                    v_key, {"flags": set(), "amount": 0.0, "gl": "", "user": "", "date": None}
                )
                c_u = self._clean_str(r.get(cr_col4b)) if cr_col4b else ""
                a_u = self._clean_str(r.get(ap_col4b)) if ap_col4b else ""
                if c_u and a_u and c_u.lower() == a_u.lower():
                    info["flags"].add("sod")
                p_dt = self._parse_date(r.get(p_col4b)) if p_col4b else None
                if p_dt and p_dt.weekday() in (5, 6):
                    info["flags"].add("weekend")
                e_dt = self._parse_date(r.get(e_col4b)) if e_col4b else None
                if p_dt and e_dt and (p_dt - e_dt).days > 15:
                    info["flags"].add("backdated")
                amt = _row_amount(r)
                if amt is not None:
                    info["amount"] = max(info["amount"], amt)
                    if amt >= 100.0 and abs(amt % 100.0) < 1e-6:
                        info["flags"].add("round_amount")
                if gl_col4b:
                    g = self._clean_str(r.get(gl_col4b))
                    if g:
                        info["gl"] = info["gl"] or g
                        if g in rare_accounts:
                            info["flags"].add("rare_account")
                if c_u:
                    info["user"] = info["user"] or c_u
                    if c_u in rare_users:
                        info["flags"].add("rare_user")
                if p_dt and info["date"] is None:
                    info["date"] = p_dt

            scored_vouchers: list[dict[str, Any]] = []
            rare_account_postings = 0
            rare_user_postings = 0
            for v_key, info in voucher_info.items():
                if "rare_account" in info["flags"]:
                    rare_account_postings += 1
                if "rare_user" in info["flags"]:
                    rare_user_postings += 1
                score = sum(JE_RISK_WEIGHTS[f] for f in info["flags"])
                if score > 0:
                    scored_vouchers.append(
                        {
                            "voucher": v_key,
                            "score": score,
                            "flags": sorted(info["flags"]),
                            "amount": round(info["amount"], 2),
                            "gl_account": info["gl"],
                            "created_by": info["user"],
                            "posting_date": info["date"].isoformat() if info["date"] else None,
                        }
                    )

            if scored_vouchers:
                scored_vouchers.sort(key=lambda s: (-s["score"], s["voucher"]))
                top10 = scored_vouchers[:10]
                high_risk = [s for s in scored_vouchers if s["score"] >= 60]
                high_risk_exposure = sum(s["amount"] for s in high_risk)
                je_risk_severity = "warning" if high_risk else "insight"
                # SAB 99 ladder on the aggregate high-risk exposure.
                if high_risk and mat_thr is not None and mat_thr > 0 and high_risk_exposure > mat_thr:
                    je_risk_severity = "critical"
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_je_risk_ranking",
                        title="ISA 240 ¶A44 Rare-Account/Rare-User Postings & Composite JE Risk Ranking",
                        severity=je_risk_severity,
                        metric_name="composite_je_risk_score",
                        metric_value={
                            "risk_weights": dict(JE_RISK_WEIGHTS),
                            "evaluated_vouchers": len(voucher_info),
                            "rare_accounts": sorted(rare_accounts),
                            "rare_account_posting_count": rare_account_postings,
                            "rare_users": sorted(rare_users),
                            "rare_user_posting_count": rare_user_postings,
                            "high_risk_voucher_count": len(high_risk),
                            "high_risk_exposure": round(high_risk_exposure, 2),
                            "top_voucher": top10[0]["voucher"] if top10 else None,
                            "top_voucher_score": top10[0]["score"] if top10 else 0,
                            "ranked_vouchers": top10,
                            "materiality_threshold": mat_thr,
                        },
                        interpretation=(
                            f"ISA 240 journal-entry risk scan across {len(voucher_info)} voucher(s): "
                            f"{rare_account_postings} posting(s) hit seldom-used account(s) "
                            f"({', '.join(sorted(rare_accounts)[:3]) or 'none'}) and "
                            f"{rare_user_postings} posting(s) came from infrequent user(s) "
                            f"({', '.join(sorted(rare_users)[:3]) or 'none'}). "
                            f"{len(high_risk)} voucher(s) score >= 60 on the additive composite "
                            f"(sod 35 / rare-account 25 / rare-user 20 / weekend 20 / backdated 20 / "
                            f"round 15); top voucher {top10[0]['voucher']} scores {top10[0]['score']}."
                        ),
                        recommended_action=(
                            "Pull supporting documentation for the top-ranked vouchers first: ISA 240 "
                            "requires substantive testing of entries to seldom-used accounts, posted by "
                            "infrequent users, self-approved, weekend/backdated, or in round amounts."
                            if high_risk
                            else "No voucher breaches the composite risk floor; retain the ranking for sampling support."
                        ),
                        affected_columns=[
                            c
                            for c in (v_col4b, gl_col4b, cr_col4b, ap_col4b, p_col4b, e_col4b)
                            if c
                        ],
                    )
                )

        # ------------------------------------------------------------------
        # 5. Sub-Ledger Reconciliation, Three-Way Match, Aging/CECL & Beneish M-Score Scan
        # ------------------------------------------------------------------
        subledger_cols = find_cols(
            (
                "po_amount",
                "grn_amount",
                "open_ar_balance",
                "aging_90_plus",
                "bad_debt_reserve",
                "bank_stmt_amount",
                "gl_book_amount",
                "reconciling_variance",
                "opening_balance",
                "ending_balance",
                "net_book_value",
                "beneish_m_score",
                "tata",
                "dsri",
                "net_income",
                "operating_cash_flow",
            ),
            (
                "po_amount",
                "grn_amount",
                "aging_",
                "bad_debt",
                "bank_stmt",
                "reconciling",
                "opening_balance",
                "ending_balance",
                "book_value",
                "net_book_value",
                "beneish",
                "tata",
                "dsri",
            ),
        )
        if rows and subledger_cols:
            sub_metrics: dict[str, float] = {}
            anomaly_flags = 0
            for sc in subledger_cols[:6]:
                vals = [self._to_float(r.get(sc)) for r in rows]
                valid_v = [v for v in vals if v is not None]
                if valid_v:
                    sub_metrics[f"{sc}_sum"] = round(sum(valid_v), 2)
                    sub_metrics[f"{sc}_max"] = round(max(valid_v), 2)
                    if "beneish" in sc.lower() and max(valid_v) > -1.78:
                        anomaly_flags += 1
                    elif "reconciling_variance" in sc.lower() and any(abs(v) > 0.01 for v in valid_v):
                        anomaly_flags += 1
                    elif "aging_90_plus" in sc.lower() and sum(valid_v) > 0:
                        anomaly_flags += 1

            # Negative-balance integrity scan: open AR balances, aging buckets, and
            # recorded book values in an audit population must be non-negative
            # (a negative open receivable is an unapplied credit / data error).
            negative_balance_patterns = ("open_ar_balance", "receivable", "aging_", "book_value")
            negative_balance_rows: list[str] = []
            for sc in subledger_cols:
                if not any(p in sc.lower() for p in negative_balance_patterns):
                    continue
                for idx, r in enumerate(rows):
                    val = self._to_float(r.get(sc))
                    if val is not None and val < 0.0:
                        negative_balance_rows.append(f"row {idx}: {sc}={val:,.2f}")
            if negative_balance_rows:
                anomaly_flags += 1

            # Customer credit-limit breach scan (AR exposure above sanctioned limit).
            credit_limit_breach_rows: list[str] = []
            limit_cols = find_cols(("credit_limit", "customer_credit_limit"), ("credit_limit",))
            if limit_cols:
                lim_col = limit_cols[0]
                bal_col = next(
                    (
                        sc
                        for sc in subledger_cols
                        if "receivable" in sc.lower() or "ar_balance" in sc.lower()
                    ),
                    None,
                )
                if bal_col:
                    for idx, r in enumerate(rows):
                        lim = self._to_float(r.get(lim_col))
                        bal = self._to_float(r.get(bal_col))
                        if lim is not None and bal is not None and lim > 0.0 and bal > lim:
                            credit_limit_breach_rows.append(
                                f"row {idx}: {bal_col}={bal:,.2f} > {lim_col}={lim:,.2f}"
                            )
                    if credit_limit_breach_rows:
                        anomaly_flags += 1

            # Aged trial balance integrity (Arens Ch.16 / ACCA): recompute
            # days-past-due from due_date on a COMMON as-of date. Each row's
            # reported days_past_due implies its own as-of (due_date + DPD);
            # the population as-of is the max implied date. Rows whose reported
            # DPD disagrees with the recomputed value by > 3 days cannot all
            # belong to a single aged trial balance.
            aging_recompute_rows: list[str] = []
            aging_asof: date | None = None
            recomputed_90_plus_count = 0
            dpd_cols = find_cols(("days_past_due",), ())
            due_date_cols = find_cols(("due_date",), ("due_date",))
            if rows and dpd_cols and due_date_cols:
                dpd_col = dpd_cols[0]
                due_col = due_date_cols[0]
                implied: list[date] = []
                parsed_dpd: list[tuple[int, date, float]] = []
                for idx, r in enumerate(rows):
                    due = self._parse_date(r.get(due_col))
                    dpd = self._to_float(r.get(dpd_col))
                    if due is not None and dpd is not None and dpd >= 0:
                        implied.append(due + timedelta(days=int(dpd)))
                        parsed_dpd.append((idx, due, dpd))
                if implied:
                    aging_asof = max(implied)
                    for idx, due, dpd in parsed_dpd:
                        recomputed = (aging_asof - due).days
                        if abs(recomputed - dpd) > 3:
                            aging_recompute_rows.append(
                                f"row {idx}: {dpd_col}={dpd:.0f} vs recomputed {recomputed} "
                                f"({due_col}={due.isoformat()}, as-of={aging_asof.isoformat()})"
                            )
                        if recomputed > 90:
                            recomputed_90_plus_count += 1
                    if aging_recompute_rows:
                        anomaly_flags += 1

            if sub_metrics or aging_recompute_rows or aging_asof is not None:
                sub_affected = list(subledger_cols[:6])
                if aging_asof is not None:
                    sub_affected += [due_date_cols[0], dpd_cols[0]] if (dpd_cols and due_date_cols) else []
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_subledger_reconciliation_and_accruals",
                        title="Sub-Ledger Reconciliation, AR/AP Aging Recompute, Three-Way Match & Accrual Quality Scan",
                        severity="warning" if anomaly_flags > 0 else "insight",
                        metric_name="subledger_and_earnings_quality_summary",
                        metric_value={
                            "evaluated_rows": len(rows),
                            "anomaly_flag_count": anomaly_flags,
                            "negative_balance_count": len(negative_balance_rows),
                            "negative_balance_rows": negative_balance_rows[:10],
                            "credit_limit_breach_count": len(credit_limit_breach_rows),
                            "credit_limit_breach_rows": credit_limit_breach_rows[:10],
                            "aging_asof_date": aging_asof.isoformat() if aging_asof else None,
                            "aging_recompute_mismatch_count": len(aging_recompute_rows),
                            "aging_recompute_rows": aging_recompute_rows[:10],
                            "recomputed_90_plus_count": recomputed_90_plus_count,
                            "subledger_metrics": sub_metrics,
                        },
                        interpretation=(
                            f"Evaluated sub-ledger reconciliation and earnings quality metrics across {len(rows)} row(s): "
                            f"{sub_metrics} (anomaly triggers={anomaly_flags}"
                            + (
                                f"; {len(negative_balance_rows)} negative balance row(s)"
                                if negative_balance_rows
                                else ""
                            )
                            + (
                                f"; {len(credit_limit_breach_rows)} credit-limit breach(es)"
                                if credit_limit_breach_rows
                                else ""
                            )
                            + (
                                f"; {len(aging_recompute_rows)} row(s) where reported days_past_due is "
                                f"inconsistent with due_date on a common as-of date "
                                f"({aging_asof.isoformat() if aging_asof else 'n/a'})"
                                if aging_recompute_rows
                                else ""
                            )
                            + ")."
                        ),
                        recommended_action=(
                            "Reconcile sub-ledger variances, aged 90+ receivables, negative/credit balances, "
                            "credit-limit breaches, days-past-due aging recomputations, and Beneish accrual "
                            "flags to supporting schedules."
                        ),
                        affected_columns=sub_affected,
                    )
                )

        # ------------------------------------------------------------------
        # 6. Payroll Register Tie-Out (Gross Pay == Tax Withheld + Net Pay)
        # ------------------------------------------------------------------
        gross_pay_cols = find_cols(
            ("gross_pay_debit", "gross_pay", "gross_pay_amount"),
            ("gross_pay",),
        )
        tax_withheld_cols = find_cols(
            ("tax_withholding_credit", "tax_withholding", "employee_tax_withheld"),
            ("tax_withholding", "tax_withheld"),
        )
        net_pay_cols = find_cols(("net_pay_credit", "net_pay", "net_pay_amount"), ("net_pay",))
        if rows and gross_pay_cols and net_pay_cols:
            gross_col = gross_pay_cols[0]
            net_col = net_pay_cols[0]
            tax_col = tax_withheld_cols[0] if tax_withheld_cols else None
            payroll_mismatch_rows: list[str] = []
            for idx, r in enumerate(rows):
                gross = self._to_float(r.get(gross_col))
                net = self._to_float(r.get(net_col))
                tax = self._to_float(r.get(tax_col)) if tax_col else 0.0
                if gross is None or net is None:
                    continue
                credit_total = (tax or 0.0) + net
                delta = gross - credit_total
                if abs(delta) > 0.01:
                    payroll_mismatch_rows.append(
                        f"row {idx}: {gross_col}={gross:,.2f} vs ({net_col}"
                        + (f" + {tax_col}" if tax_col else "")
                        + f")={credit_total:,.2f} (delta={delta:,.2f})"
                    )
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_payroll_tie_out",
                    title="Payroll Register Tie-Out: Gross Pay vs (Tax Withheld + Net Pay)",
                    severity="warning" if payroll_mismatch_rows else "insight",
                    metric_name="payroll_tie_out_mismatch_count",
                    metric_value={
                        "evaluated_rows": len(rows),
                        "mismatch_count": len(payroll_mismatch_rows),
                        "mismatch_rows": payroll_mismatch_rows[:10],
                    },
                    interpretation=(
                        f"Reconciled {len(rows)} payroll line(s) on {gross_col} vs ({net_col}"
                        + (f" + {tax_col}" if tax_col else "")
                        + f"): {len(payroll_mismatch_rows)} row(s) fail the gross-to-net tie-out."
                    ),
                    recommended_action=(
                        "Investigate out-of-balance payroll vouchers for ghost employees, missing deduction lines, or diverted net pay."
                        if payroll_mismatch_rows
                        else "Payroll register ties out: gross pay equals withheld taxes plus net pay on every inspected row."
                    ),
                    affected_columns=[gross_col, net_col] + ([tax_col] if tax_col else []),
                )
            )

        # ------------------------------------------------------------------
        # 7. FX Rate Integrity: Decimal-Shift & Cross-Currency Outlier Scan
        # ------------------------------------------------------------------
        fx_curr_cols = find_cols(
            ("currency", "curr", "currency_code", "txn_currency", "waers"),
            ("currency", "waers"),
        )
        fx_rate_cols = find_cols(
            ("fx_rate", "exchange_rate", "kursf"),
            ("fx_rate", "exchange_rate", "kursf"),
        )
        if rows and fx_curr_cols and fx_rate_cols:
            fx_cur_col = fx_curr_cols[0]
            fx_col = fx_rate_cols[0]
            fx_by_currency: dict[str, list[float]] = {}
            for r in rows:
                cur = self._clean_str(r.get(fx_cur_col)).upper()
                rate = self._to_float(r.get(fx_col))
                if cur and rate is not None and rate > 0.0:
                    fx_by_currency.setdefault(cur, []).append(rate)
            fx_outlier_rows: list[str] = []
            for idx, r in enumerate(rows):
                cur = self._clean_str(r.get(fx_cur_col)).upper()
                rate = self._to_float(r.get(fx_col))
                if not cur or rate is None or rate <= 0.0:
                    continue
                peers = fx_by_currency.get(cur, [])
                if len(peers) < 2:
                    continue
                peers_sorted = sorted(peers)
                median_rate = peers_sorted[len(peers_sorted) // 2]
                if median_rate > 0.0 and (rate / median_rate > 10.0 or rate / median_rate < 0.1):
                    fx_outlier_rows.append(
                        f"row {idx}: {cur} fx_rate={rate} vs per-currency median={median_rate}"
                    )
            if fx_outlier_rows:
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_fx_rate_integrity",
                        title="FX Rate Integrity: Decimal-Shift & Cross-Currency Outlier Scan",
                        severity="warning",
                        metric_name="fx_rate_outlier_count",
                        metric_value={
                            "currency_col": fx_cur_col,
                            "fx_col": fx_col,
                            "fx_outlier_count": len(fx_outlier_rows),
                            "fx_outlier_rows": fx_outlier_rows[:10],
                        },
                        interpretation=(
                            f"Detected {len(fx_outlier_rows)} FX rate outlier(s) in {fx_col} deviating more than 10x "
                            "from the per-currency median rate (classic decimal-shift keying errors that corrupt "
                            "functional-currency aggregation and consolidation)."
                        ),
                        recommended_action=(
                            "Re-source FX rates from the period-end central bank / treasury feed and re-run "
                            "functional currency translation before any balance aggregation or close."
                        ),
                        affected_columns=[fx_cur_col, fx_col],
                    )
                )

        # ------------------------------------------------------------------
        # 8. SOX 404 ICFR Control Testing Exception & Deficiency Scan
        # ------------------------------------------------------------------
        control_result_cols = find_cols(
            ("control_result", "control_effective", "test_outcome"),
            ("control_result", "control_effective", "test_outcome"),
        )
        control_exception_cols = find_cols(
            ("exceptions_count", "exception_count", "exceptions_found"),
            ("exceptions_count", "exception_count"),
        )
        if rows and (control_result_cols or control_exception_cols):
            deficient_rows: list[str] = []
            for idx, r in enumerate(rows):
                flagged_reasons: list[str] = []
                for cr_col in control_result_cols:
                    res = self._clean_str(r.get(cr_col)).lower()
                    if res in (
                        "fail",
                        "failed",
                        "exception",
                        "exceptions",
                        "deficient",
                        "ineffective",
                        "material_weakness",
                        "significant_deficiency",
                    ):
                        flagged_reasons.append(f"{cr_col}={res}")
                for exc_col in control_exception_cols:
                    exc = self._to_float(r.get(exc_col))
                    if exc is not None and exc > 0:
                        flagged_reasons.append(f"{exc_col}={exc}")
                if flagged_reasons:
                    deficient_rows.append(f"row {idx} ({', '.join(flagged_reasons)})")
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_sox_control_testing",
                    title="SOX 404 ICFR Control Testing Exception & Deficiency Scan",
                    severity="warning" if deficient_rows else "insight",
                    metric_name="control_deficiency_count",
                    metric_value={
                        "evaluated_controls": len(rows),
                        "control_deficiency_count": len(deficient_rows),
                        "deficient_rows": deficient_rows[:10],
                    },
                    interpretation=(
                        f"Evaluated {len(rows)} SOX 404 control test(s): {len(deficient_rows)} control(s) failed "
                        "or reported testing exceptions (potential control deficiency or material weakness)."
                    ),
                    recommended_action=(
                        "Escalate deficient controls to the ICFR remediation committee, evaluate compensating "
                        "controls, and increase substantive testing over affected accounts."
                        if deficient_rows
                        else "All tested ICFR controls operated effectively with no testing exceptions."
                    ),
                    affected_columns=list(control_result_cols + control_exception_cols),
                )
            )

        # ------------------------------------------------------------------
        # 9. Three-Way Match (PO vs Goods Receipt vs Invoice) Variance Audit
        # ------------------------------------------------------------------
        po_cols = find_cols(("po_amount",), ("po_amount",))
        grn_cols = find_cols(
            ("grn_amount", "goods_receipt_amount", "grn_value"),
            ("grn_amount", "goods_receipt_amount"),
        )
        if rows and po_cols and disb_amt_cols:
            po_col = po_cols[0]
            tw_inv_col = disb_amt_cols[0]
            grn_col = grn_cols[0] if grn_cols else None
            THREE_WAY_TOLERANCE = 0.10
            price_variance_rows, missing_gr_rows, variance_dollars = self._three_way_match_exceptions(
                rows, po_col, tw_inv_col, grn_col, THREE_WAY_TOLERANCE
            )
            tw_exception_count = len(price_variance_rows) + len(missing_gr_rows)
            tw_severity = "warning" if tw_exception_count > 0 else "insight"
            # SAB 99 ladder on the overbilling dollars.
            if tw_exception_count > 0 and mat_thr is not None and mat_thr > 0 and variance_dollars > mat_thr:
                tw_severity = "critical"
            findings.append(
                DomainFinding(
                    finding_id="acct_finding_three_way_match_exceptions",
                    title="Procure-to-Pay Three-Way Match (PO vs GRN vs Invoice) Exception Audit",
                    severity=tw_severity,
                    metric_name="three_way_match_exception_count",
                    metric_value={
                        "tolerance": THREE_WAY_TOLERANCE,
                        "evaluated_rows": len(rows),
                        "exception_count": tw_exception_count,
                        "price_variance_count": len(price_variance_rows),
                        "price_variance_rows": price_variance_rows[:10],
                        "missing_gr_count": len(missing_gr_rows),
                        "missing_gr_rows": missing_gr_rows[:10],
                        "overbilling_exposure": round(variance_dollars, 2),
                        "materiality_threshold": mat_thr,
                    },
                    interpretation=(
                        f"Re-performed the three-way match on {len(rows)} PO-backed invoice line(s) "
                        f"using `{tw_inv_col}` vs `{po_col}` (tolerance {THREE_WAY_TOLERANCE:.0%})"
                        + (f" and `{grn_col}`" if grn_col else "")
                        + f": {len(price_variance_rows)} invoice(s) exceed the PO by more than "
                        f"{THREE_WAY_TOLERANCE:.0%} and {len(missing_gr_rows)} PO-backed invoice(s) "
                        f"lack a goods receipt (overbilling exposure=${variance_dollars:,.2f})."
                        if tw_exception_count
                        else f"Three-way match verified on {len(rows)} PO-backed invoice line(s): no "
                        f"price variance beyond {THREE_WAY_TOLERANCE:.0%}"
                        + (" and all goods receipts present." if grn_col else ".")
                    ),
                    recommended_action=(
                        "Block payment on price-variant invoices pending PO change order, investigate "
                        "missing goods receipts for phantom-goods billing, and review receiving controls."
                        if tw_exception_count
                        else "Three-way match control operating effectively across the tested population."
                    ),
                    affected_columns=[po_col, tw_inv_col] + ([grn_col] if grn_col else []),
                )
            )

        # ------------------------------------------------------------------
        # 10. Sequential Voucher / Document Number Gap Audit (CAQ JET query #2)
        # ------------------------------------------------------------------
        if rows and voucher_cols:
            entity_cols = find_cols(
                ("entity_id", "entity_code", "bukrs", "company_code", "subsidiary"),
                ("entity_id", "entity_code", "bukrs", "company_code", "subsidiary"),
            )
            period_cols = find_cols(
                ("fiscal_period", "gjahr", "monat", "postingperiod"),
                ("fiscal_period", "gjahr", "postingperiod"),
            )
            gap_groups, evaluated_groups, sample_like_groups, total_gap_count = (
                self._voucher_sequence_gap_groups(
                    rows,
                    voucher_cols[0],
                    entity_cols[0] if entity_cols else None,
                    period_cols[0] if period_cols else None,
                )
            )
            if evaluated_groups:
                seq_severity = "warning" if gap_groups else "insight"
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_voucher_sequence_gaps",
                        title="Sequential Voucher / Document Number Gap Audit (Population Completeness)",
                        severity=seq_severity,
                        metric_name="voucher_sequence_gap_count",
                        metric_value={
                            "voucher_column": voucher_cols[0],
                            "evaluated_group_count": evaluated_groups,
                            "gap_group_count": len(gap_groups),
                            "total_gap_count": total_gap_count,
                            "sequence_gap_groups": gap_groups[:10],
                            "sample_like_group_count": sample_like_groups,
                        },
                        interpretation=(
                            f"Extracted numeric suffixes from `{voucher_cols[0]}` per (entity, fiscal period): "
                            f"{evaluated_groups} sequence group(s) with >= 5 numbered vouchers evaluated; "
                            f"detected {total_gap_count} missing document number(s) across {len(gap_groups)} "
                            f"group(s) (possible deleted or suppressed vouchers)."
                            + (
                                f" {sample_like_groups} group(s) were excluded as sample-like "
                                "(missing-number ratio > 30% of the observed range)."
                                if sample_like_groups
                                else ""
                            )
                        ),
                        recommended_action=(
                            "Trace the missing voucher numbers to deletion logs / archive tables: JE "
                            "population completeness is a PCAOB Audit Focus and CAQ JET query -- gaps can "
                            "indicate suppressed or deleted entries."
                            if gap_groups
                            else "Voucher numbering is contiguous within every evaluated entity/period group."
                        ),
                        affected_columns=list(voucher_cols[:1]) + (entity_cols[:1] if entity_cols else []) + (period_cols[:1] if period_cols else []),
                    )
                )

        # ------------------------------------------------------------------
        # 11. Period-End Revenue Cut-Off Spike Test (SAB 99 accrual angle)
        # ------------------------------------------------------------------
        rev_cols = find_cols(
            ("revenue", "recognized_revenue", "total_revenue", "sales_revenue", "revenue_amount"),
            (),
        )
        if rows and rev_cols and post_cols:
            rev_col = rev_cols[0]
            spike_date_col = post_cols[0]
            daily_revenue: dict[date, float] = {}
            for r in rows:
                rev = self._to_float(r.get(rev_col))
                dt = self._parse_date(r.get(spike_date_col))
                if rev is not None and abs(rev) > 0.0 and dt:
                    daily_revenue[dt] = daily_revenue.get(dt, 0.0) + abs(rev)
            if len(daily_revenue) >= 8:
                ordered_days = sorted(daily_revenue.items())
                daily_totals = [amt for _, amt in ordered_days]
                n_days = len(daily_totals)
                daily_mean = sum(daily_totals) / n_days
                daily_std = math.sqrt(sum((a - daily_mean) ** 2 for a in daily_totals) / n_days)
                spike_threshold = daily_mean + 2.0 * daily_std
                last3 = ordered_days[-3:]
                last3_sum = sum(amt for _, amt in last3)
                grand_total = sum(daily_totals)
                last3_share = last3_sum / grand_total if grand_total else 0.0
                spike_days = [
                    {"posting_date": d.isoformat(), "revenue": round(amt, 2)}
                    for d, amt in last3
                    if amt > spike_threshold
                ]
                spike_severity = "warning" if spike_days else "insight"
                spike_exposure = sum(sd["revenue"] for sd in spike_days)
                if spike_days and mat_thr is not None and mat_thr > 0 and spike_exposure > mat_thr:
                    spike_severity = "critical"
                findings.append(
                    DomainFinding(
                        finding_id="acct_finding_period_end_revenue_spike",
                        title="Period-End Revenue Cut-Off Spike Test (Last-3-Days vs Mean + 2 Sigma)",
                        severity=spike_severity,
                        metric_name="period_end_revenue_spike_day_count",
                        metric_value={
                            "revenue_column": rev_col,
                            "posting_date_column": spike_date_col,
                            "distinct_posting_days": n_days,
                            "daily_mean": round(daily_mean, 2),
                            "daily_std": round(daily_std, 2),
                            "spike_threshold": round(spike_threshold, 2),
                            "last3_days": [d.isoformat() for d, _ in last3],
                            "last3_share_pct": round(last3_share * 100.0, 2),
                            "spike_day_count": len(spike_days),
                            "spike_days": spike_days,
                            "materiality_threshold": mat_thr,
                        },
                        interpretation=(
                            f"Stratified daily `{rev_col}` postings by `{spike_date_col}` across "
                            f"{n_days} distinct days: the final 3 days carry {last3_share * 100.0:.1f}% "
                            f"of period revenue versus a daily mean of ${daily_mean:,.2f} "
                            f"(spike threshold = mean + 2 sigma = ${spike_threshold:,.2f}); "
                            f"{len(spike_days)} final-period day(s) exceed the spike threshold."
                        ),
                        recommended_action=(
                            "Vouch the period-end revenue entries behind the spike days: SAB 99 treats "
                            "quantitatively small cut-off shifts as qualitatively material when they "
                            "mask a trend or flip a period's results."
                            if spike_days
                            else "Daily revenue posting pattern shows no period-end cut-off concentration."
                        ),
                        affected_columns=[rev_col, spike_date_col],
                    )
                )

        return findings

    def get_competition_insights(self, sub_domain: str) -> list[CompetitionInsight]:
        """Return best-practice forensic accounting and financial analytics insights."""
        return [
            CompetitionInsight(
                source_competition_or_benchmark="Nigrini Forensic Digital Analysis & AICPA Journal Entry Testing Benchmark",
                winning_technique=(
                    "Benford's Law First-Digit & First-Two-Digit Conformity via Mean Absolute Deviation (MAD) "
                    "and Chi-Square tests, partitioned by GL Account Class and Manual vs Automated source."
                ),
                when_to_apply=(
                    "When auditing General Ledger line items or AP invoices with > 500 un-capped monetary records "
                    "spanning multiple orders of magnitude."
                ),
                anti_pattern_to_avoid=(
                    "Applying Benford's Law to assigned fixed fees, bounded price lists, or small samples (< 100 rows) "
                    "where p-values and Chi-Square statistics produce false positives."
                ),
            ),
            CompetitionInsight(
                source_competition_or_benchmark="ACFE Disbursement Fraud & Big-4 P2P Forensic Playbook",
                winning_technique=(
                    "Multi-Key Fuzzy Duplicate Invoice Matching on (vendor_id, abs(amount), |date_1 - date_2| <= 7 days) "
                    "combined with normalized Levenshtein distance <= 1 on invoice_number to catch OCR homoglyphs (0/O, 1/I) "
                    "and trailing alpha suffixes (INV-1001 vs INV-1001A), while separating credit-memo reversals."
                ),
                when_to_apply=(
                    "During Accounts Payable (AP) disbursement audits, vendor master cleanups, and working capital leakage reviews."
                ),
                anti_pattern_to_avoid=(
                    "Checking only exact string duplicates on `invoice_number` while ignoring credit memo reversals or "
                    "same-amount invoices billed to sibling vendor IDs."
                ),
            ),
            CompetitionInsight(
                source_competition_or_benchmark="Beneish M-Score & Quantitative Earnings Quality Forensics",
                winning_technique=(
                    "Compute Total Accruals to Total Assets TATA = (Net_Income - Operating_Cash_Flow) / Total_Assets "
                    "alongside Days Sales in Receivables Index (DSRI) and Gross Margin Index (GMI); flag composite M-Score > -1.78."
                ),
                when_to_apply=(
                    "When analyzing multi-period Financial Statements, Trial Balances, and Revenue/AR growth divergence."
                ),
                anti_pattern_to_avoid=(
                    "Evaluating EBITDA or Net Income growth in isolation without reconciling accrual expansion against "
                    "Operating Cash Flow and AR 60+/90+ aging migration."
                ),
            ),
            CompetitionInsight(
                source_competition_or_benchmark="IFRS 9 / ASC 326 CECL Cohort Aging Survival Curves",
                winning_technique=(
                    "Build monthly vintage roll-rate transition matrices across aging buckets (Current -> 1-30 -> 31-60 -> 61-90 -> 90+ -> Write-Off) "
                    "to estimate expected credit loss rates and Collection Effectiveness Index (CEI)."
                ),
                when_to_apply=(
                    "When evaluating Accounts Receivable (AR) liquidity, bad-debt reserve adequacy, and customer credit risk."
                ),
                anti_pattern_to_avoid=(
                    "Using a single aggregate DSO number that masks deteriorating 90+ day toxic receivable tails."
                ),
            ),
        ]

    def get_step_by_step_workflow(self, sub_domain: str) -> list[str]:
        """Return ordered step-by-step workflow for the specific accounting sub-domain."""
        playbook = get_sub_domain_playbook(sub_domain)
        return list(playbook.get("workflow_steps", []))

    @staticmethod
    def _clean_str(val: Any) -> str:
        """Normalize a string value and filter out common null markers."""
        if val is None:
            return ""
        text = str(val).strip()
        if text.lower() in _NULL_STRINGS:
            return ""
        return text

    @staticmethod
    def _leading_digit(val: float) -> int | None:
        """Extract the leading non-zero digit (1..9) of a positive number."""
        mag = abs(val)
        if mag <= 0.0 or math.isnan(mag) or math.isinf(mag):
            return None
        s = f"{mag:.12e}"
        for ch in s:
            if ch in "123456789":
                return int(ch)
        return None

    @staticmethod
    def _leading_two_digits(val: float) -> int | None:
        """Extract the first two significant digits (10..99) of a magnitude >= 10."""
        mag = abs(val)
        if mag < 10.0 or math.isnan(mag) or math.isinf(mag):
            return None
        s = f"{mag:.12e}"
        sig: list[str] = []
        for ch in s.split("e")[0]:
            if ch.isdigit():
                if not sig:
                    if ch != "0":
                        sig.append(ch)
                else:
                    sig.append(ch)
                if len(sig) == 2:
                    break
        if len(sig) == 2:
            return int("".join(sig))
        return None

    @staticmethod
    def _chi2_sf(x: float, df: int) -> float:
        """Chi-square survival function P(X > x) via the regularized upper
        incomplete gamma Q(df/2, x/2) (Numerical Recipes gser/gcf). Reported
        for context only -- never a trigger (excess power at large n, L08 F6)."""
        if x <= 0.0:
            return 1.0
        a = df / 2.0
        z = x / 2.0
        if z < a + 1.0:
            # Series expansion for the regularized LOWER incomplete gamma P(a, z).
            ap = a
            total = 1.0 / a
            delt = total
            for _ in range(1, 256):
                ap += 1.0
                delt *= z / ap
                total += delt
                if abs(delt) < abs(total) * 1e-12:
                    break
            p_val = total * math.exp(-z + a * math.log(z) - math.lgamma(a)) if z > 0 else 1.0
            return max(0.0, min(1.0, 1.0 - p_val))
        # Continued fraction for the regularized UPPER incomplete gamma Q(a, z).
        tiny = 1e-300
        b = z + 1.0 - a
        c = 1.0 / tiny
        d = 1.0 / b if b != 0.0 else 1.0 / tiny
        h = d
        for i in range(1, 256):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < tiny:
                d = tiny
            c = b + an / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-12:
                break
        q_val = math.exp(-z + a * math.log(z) - math.lgamma(a)) * h
        return max(0.0, min(1.0, q_val))

    @staticmethod
    def _benford_column_class(name: str) -> tuple[str, str]:
        """Classify a column for Benford applicability (P1.8, L08 F2/F3).

        Returns (class, reason). Assigned or constrained values must not be
        digit-tested: IDs, account numbers and codes (human-assigned), dates
        and periods, FX/percentage rates, and policy thresholds. Name-pattern
        based by design; tokenised on non-alphanumerics with SAP-sig flat
        names (DMBTR/WRBTR) special-cased. Monetary columns (amount/balance/
        value/debit/credit tokens) stay eligible unless they are also
        date- or rate-typed.
        """
        tokens = {t for t in re.split(r"[^0-9a-z]+", name.lower()) if t}
        if name.lower() in ("dmbtr", "wrbtr"):
            return "eligible", "SAP amount column (unsigned local/document currency)"
        if any(t in tokens for t in ("threshold", "limit")):
            return "policy_threshold", "approval-limit / policy-threshold column (constrained values)"
        monetary = any(
            t in tokens
            for t in (
                "amount", "amt", "value", "balance", "total", "sum", "debit", "credit", "revenue",
                "cogs", "ebitda", "income", "cost", "price", "fee", "budget", "book", "debt",
                "reserve", "assets", "pay", "paid", "payment", "cash", "dr", "cr", "net",
            )
        )
        date_like = any(t in tokens for t in ("date", "day", "days", "month", "year", "period", "fiscal", "budat", "bldat"))
        rate_like = any(t in tokens for t in ("rate", "fx", "kursf", "pct", "percent", "percentage"))
        if monetary and date_like:
            return "date_or_period", "date/period-typed column"
        if monetary and rate_like:
            return "rate", "FX/percentage rate column"
        if monetary:
            return "eligible", "monetary amount column"
        if rate_like:
            return "rate", "FX/percentage rate column"
        if date_like:
            return "date_or_period", "date/period-typed column"
        if any(
            t in tokens
            for t in ("id", "no", "num", "number", "code", "key", "ref", "reference",
                      "account", "acct", "gl", "hkont", "saknr", "coa", "seq", "docnum", "voucher", "invoice")
        ):
            return "id_or_code", "ID / account-number / document-code column (assigned values)"
        return "non_monetary", "numeric column with no monetary name signal"

    @staticmethod
    def _ipe_checklist(meta: dict[str, Any]) -> list[dict[str, Any]]:
        """Render the nine recurring auditor IPE questions (L08 F10, Optro) as a
        machine-checkable checklist; each item is answered from the provenance
        metadata keys the caller supplied with the extract."""
        questions: tuple[tuple[str, str, tuple[str, ...]], ...] = (
            ("ipe_data_source", "What system/report was the data extracted from?", ("source_system", "data_source")),
            ("ipe_generation_mode", "Is the information system-generated or manually prepared?", ("generation_mode", "entry_source")),
            ("ipe_completeness", "How is completeness of the population proven (trial-balance / control-total reconciliation)?", ("completeness_proof", "trial_balance")),
            ("ipe_accuracy", "How is accuracy proven (re-performed totals, record counts)?", ("accuracy_proof", "control_totals")),
            ("ipe_manipulation_protection", "Is the extract protected against post-generation manipulation?", ("manipulation_protection",)),
            ("ipe_closer_source", "Is a data source closer to the origination point available?", ("closer_source",)),
            ("ipe_report_logic", "What report logic/parameters produced the extract?", ("report_logic", "extract_parameters")),
            ("ipe_scope", "Does the scope match the audit population (entity, period, ledger, currency)?", ("scope",)),
            ("ipe_system_controls", "What controls operate over the source system?", ("system_controls",)),
        )
        return [
            {
                "id": qid,
                "question": text,
                "evidence_keys": list(keys),
                "answered": any(k in meta and meta.get(k) not in (None, "", [], {}) for k in keys),
            }
            for qid, text, keys in questions
        ]

    @staticmethod
    def _normalize_invoice_no(val: Any) -> str:
        """Normalize an invoice/document number for fuzzy matching: uppercase,
        strip punctuation/whitespace, strip the INV/INVOICE prefix and leading
        zeros (so 'INV-09012O' and 'inv09012O' compare equal)."""
        if val is None:
            return ""
        text = str(val).strip().upper()
        if not text or text.lower() in _NULL_STRINGS:
            return ""
        text = re.sub(r"[^0-9A-Z]", "", text)
        for prefix in ("INVOICE", "INV"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        return text.lstrip("0")

    @staticmethod
    def _levenshtein_le_one(a: str, b: str) -> bool:
        """Return True when edit distance between a and b is <= 1
        (single substitution, insertion, or deletion)."""
        if a == b:
            return True
        la, lb = len(a), len(b)
        if abs(la - lb) > 1:
            return False
        if la == lb:
            return sum(1 for x, y in zip(a, b) if x != y) <= 1
        if la > lb:
            a, b = b, a
        # a is now the shorter string: b must be a plus one inserted char.
        i = 0
        j = 0
        skipped = False
        while i < len(a) and j < len(b):
            if a[i] == b[j]:
                i += 1
                j += 1
            else:
                if skipped:
                    return False
                skipped = True
                j += 1
        return True

    @staticmethod
    def _trailing_number(text: str) -> int | None:
        """Extract the trailing integer from a voucher/document id (VCH-1001 -> 1001)."""
        m = re.search(r"(\d+)\s*$", text.strip())
        return int(m.group(1)) if m else None

    @staticmethod
    def _to_float(val: Any) -> float | None:
        """Safely convert a value to float, handling currency symbols, percentages, and accounting parentheses."""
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
            cleaned = (
                raw.replace(",", "")
                .replace("$", "")
                .replace("€", "")
                .replace("£", "")
                .replace("¥", "")
                .replace("%", "")
                .strip()
            )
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

    @staticmethod
    def _parse_date(val: Any) -> date | None:
        """Safely parse an ISO/ERP date/datetime string (including SAP YYYYMMDD) or date object."""
        if val is None:
            return None
        if isinstance(val, datetime):
            return val.date()
        if isinstance(val, date):
            return val
        if isinstance(val, str):
            text = val.strip()
            if not text or text.lower() in _NULL_STRINGS:
                return None
            for fmt in (
                "%Y-%m-%d",
                "%Y%m%d",
                "%Y/%m/%d",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M:%S",
                "%d-%m-%Y",
                "%m/%d/%Y",
            ):
                try:
                    return datetime.strptime(text[:19], fmt).date()
                except ValueError:
                    continue
        return None


def scan_duplicate_payments(
    rows: list[dict[str, Any]],
    vendor_col: str,
    amount_col: str,
    invoice_col: str | None = None,
    invoice_date_col: str | None = None,
) -> dict[str, Any]:
    """Standalone layered duplicate-payment scan on raw rows (R5 item 9, Wave 2).

    The exact engine behind the ``duplicate_invoice_or_payment`` gate —
    credit-memo reversal pairing (layer 0), exact (vendor, abs(amount))
    grouping (layer 1) and fuzzy OCR-variant matching (layer 2:
    normalized-invoice Levenshtein <= 1, +/-3% amount tolerance, 30-day
    invoice-date window) — exposed for pre-integration screening of a raw AP
    file WITHOUT lake/harness routing. This is a thin public wrapper over
    :meth:`AccountingHarness._layered_duplicate_scan`; the engine is not
    duplicated or modified. Column detection is the CALLER's job (see
    ``studio/dupes.py`` for the harness's find_cols conventions).

    Returns the raw scan dict: ``{"reversal_pairs", "clusters",
    "fuzzy_pair_count", "pair_evidence"}`` (clusters sorted by descending
    exposure — deterministic).
    """
    return AccountingHarness()._layered_duplicate_scan(
        rows, vendor_col, amount_col, invoice_col, invoice_date_col
    )
