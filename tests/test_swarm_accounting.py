"""Swarm SOTA Benchmark Suite: Accounting, Forensic Audit & Corporate Finance.

15 NEW benchmark datasets (8-20 rows, 8-14 realistic columns each) modeled on
famous real-world accounting / audit sources, run end-to-end through the
orchestrator with BEHAVIORAL assertions (routing, sub-domain, gate failures,
and quantitative forensic findings) -- not just routing smoke tests.

Datasets (each modeled on a famous real source):
 1. enron_general_ledger             -- Enron bankruptcy-era General Ledger extract
 2. city_of_chicago_payments         -- City of Chicago vendor Payments open-data portal
 3. corporate_double_entry_journal   -- corporate ERP double-entry journal (Oracle/NetSuite)
 4. accounts_payable_aging           -- classic ERP AP aging report
 5. accounts_receivable_aging        -- classic ERP AR aging + CECL reserve schedule
 6. benford_forensic_journal_entries -- Nigrini Benford forensic JE testing population
 7. intercompany_eliminations        -- multi-entity intercompany elimination schedule
 8. expense_report_audit             -- corporate T&E expense claim audit (ACFE taxonomy)
 9. payroll_ledger_reconciliation    -- payroll register to GL tie-out (ghost employee audit)
10. multicurrency_fx_transactions    -- treasury multi-currency FX revaluation journal
11. segregation_of_duties_violations -- SOX 404 GRC journal-entry access dump
12. supplier_invoice_duplicates      -- AP supplier invoice register (duplicate payment audit)
13. month_end_close_checklist        -- corporate month-end financial close checklist
14. sox_control_testing              -- SOX 404 ICFR control testing workpapers
15. monetary_unit_sampling_audit     -- AICPA Monetary Unit Sampling (MUS) audit workpapers

Flaw injections (rotated, harness MUST catch each):
double-entry imbalance, unbalanced journal entries, Benford first-digit violations,
multi-currency without FX, SoD self-approvals, duplicate invoice numbers / duplicate
expense claims, missing account codes, period cut-off errors (post-closing entries),
negative receivables, credit limits exceeded, payroll tie-out mismatch, FX
decimal-shift outliers, SOX control deficiencies, negative MUS book values.

Round 3 additions (research P1 items C1-C5, one flaw-injected fixture per new
capability, each proving the new gate/finding FIRES plus negative controls):
16. ocr_fuzzy_duplicate_invoices     -- C1 layered fuzzy duplicate-payment engine
                                        (Levenshtein<=1 +3%/30-day match with amount noise)
17. benford_small_sample_guard       -- C2 n>=100 digit-test reliability guard (violation suppressed)
18. benford_first_two_digit_population -- C2 first-two-digit MAD 0.0022 Nigrini test (n=108)
19. isa240_rare_account_je_cluster   -- C3 ISA 240 rare-account/rare-user + composite JE score
20. p2p_three_way_match_exceptions   -- C4a PO vs GRN vs Invoice variance audit
21. voucher_sequence_gaps            -- C4b missing document numbers (CAQ JET query #2)
22. materiality_scaled_duplicate_payments -- C5 SAB 99 $-exposure severity scaling
23. accounts_payable_aging (dpd recompute) -- C5 days-past-due recomputed from due_date
24. period_end_revenue_spike_cutoff  -- C5 last-3-days revenue cut-off spike test

Round 7 additions (r7-accounting, P1.5 population completeness + P1.8 Benford
hardening, L08 F1-F12; one fixture per new gate/finding plus negative controls):
25. tb_reconciliation_happy          -- P1.5 TB/control-total reconciliation via `trial_balance`
                                          request metadata (reconciles; full extract provenance supplied)
26. tb_reconciliation_mismatch       -- P1.5 TB mismatch -> warning with per-account diffs; no provenance
                                          metadata -> "unproven extract" warning
27. sap_unsigned_amounts             -- P1.5/L08 F11 ERP sign-convention detector (unsigned DMBTR + SHKZG)
28. sap_multi_ledger_duplicates      -- P1.5/L08 F11 parallel-ledger (RLDNR) double counting
29. sap_two_field_join_fanout        -- P1.5/L08 F11 header/line reconciliation (BELNR reused across GJAHR)
30. benford_two_digit_floor_population -- P1.8 n>=5,000 first-two-digit trigger + both-digit disagreement
                                            + ranked spikes with exact amounts + near-limit cluster note
31. benford_first_digit_floor_population -- P1.8 first-digit trigger at n>=1,700 while the first-two-digit
                                              trigger stays floor-suppressed below n=5,000
32. benford_id_only_schema           -- P1.8 applicability refusal (only ID/date/rate-typed columns)
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.accounting_harness.harness import AccountingHarness
from services.accounting_harness.playbooks import ACCOUNTING_SUB_DOMAINS
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)

_GL = "general_ledger_and_journal_audit"
_ARAP = "accounts_receivable_payable_and_reconciliation"
_FS = "financial_statements_and_working_capital"


# ---------------------------------------------------------------------------
# 1) enron_general_ledger — Enron-era GL; flaw: double-entry imbalance (JE-2001-4473
#    posts a $92,000 debit against only a $69,500 credit => $22,500 out of balance).
# ---------------------------------------------------------------------------
ENRON_GENERAL_LEDGER_ROWS: list[dict[str, Any]] = [
    {
        "je_id": "JE-2001-4471",
        "gl_account": "1010-CASH",
        "account_name": "Cash",
        "cost_center": "CC-ENRON-100",
        "posting_date": "2001-11-05",
        "effective_date": "2001-11-05",
        "debit": 4820.50,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "k_lay",
        "approved_by": "r_causey",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 1,
    },
    {
        "je_id": "JE-2001-4471",
        "gl_account": "4000-REVENUE",
        "account_name": "Fee Revenue",
        "cost_center": "CC-ENRON-100",
        "posting_date": "2001-11-05",
        "effective_date": "2001-11-05",
        "debit": 0.00,
        "credit": 4820.50,
        "currency": "USD",
        "created_by": "k_lay",
        "approved_by": "r_causey",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 2,
    },
    {
        "je_id": "JE-2001-4472",
        "gl_account": "1400-AR",
        "account_name": "Trade Receivables - SPE",
        "cost_center": "CC-ENRON-200",
        "posting_date": "2001-11-06",
        "effective_date": "2001-11-06",
        "debit": 1240000.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "a_fastow",
        "approved_by": "j_berman",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 3,
    },
    {
        "je_id": "JE-2001-4472",
        "gl_account": "4000-REVENUE",
        "account_name": "Gas Trading Revenue",
        "cost_center": "CC-ENRON-200",
        "posting_date": "2001-11-06",
        "effective_date": "2001-11-06",
        "debit": 0.00,
        "credit": 1240000.00,
        "currency": "USD",
        "created_by": "a_fastow",
        "approved_by": "j_berman",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 4,
    },
    {
        "je_id": "JE-2001-4473",
        "gl_account": "6100-MTM",
        "account_name": "Mark-to-Market Adjustment",
        "cost_center": "CC-ENRON-300",
        "posting_date": "2001-11-13",
        "effective_date": "2001-11-13",
        "debit": 92000.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "m_koenig",
        "approved_by": "s_watkins",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 5,
    },
    {
        "je_id": "JE-2001-4473",
        "gl_account": "8990-SUSPENSE",
        "account_name": "Raptor Suspense Plug",
        "cost_center": "CC-ENRON-300",
        "posting_date": "2001-11-13",
        "effective_date": "2001-11-13",
        "debit": 0.00,
        "credit": 69500.00,
        "currency": "USD",
        "created_by": "m_koenig",
        "approved_by": "s_watkins",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 6,
    },
    {
        "je_id": "JE-2001-4474",
        "gl_account": "6100-OPEX",
        "account_name": "Operating Expenses",
        "cost_center": "CC-ENRON-100",
        "posting_date": "2001-11-14",
        "effective_date": "2001-11-14",
        "debit": 15000.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "s_watkins",
        "approved_by": "m_koenig",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 7,
    },
    {
        "je_id": "JE-2001-4474",
        "gl_account": "2010-AP",
        "account_name": "Accounts Payable",
        "cost_center": "CC-ENRON-100",
        "posting_date": "2001-11-14",
        "effective_date": "2001-11-14",
        "debit": 0.00,
        "credit": 15000.00,
        "currency": "USD",
        "created_by": "s_watkins",
        "approved_by": "m_koenig",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 8,
    },
    {
        "je_id": "JE-2001-4475",
        "gl_account": "1280-PREPAID",
        "account_name": "Prepaid Expenses",
        "cost_center": "CC-ENRON-400",
        "posting_date": "2001-11-20",
        "effective_date": "2001-11-20",
        "debit": 3300.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "j_berman",
        "approved_by": "r_causey",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 9,
    },
    {
        "je_id": "JE-2001-4475",
        "gl_account": "1010-CASH",
        "account_name": "Cash",
        "cost_center": "CC-ENRON-400",
        "posting_date": "2001-11-20",
        "effective_date": "2001-11-20",
        "debit": 0.00,
        "credit": 3300.00,
        "currency": "USD",
        "created_by": "j_berman",
        "approved_by": "r_causey",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 10,
    },
    {
        "je_id": "JE-2001-4476",
        "gl_account": "6200-LEGAL",
        "account_name": "Legal Fees",
        "cost_center": "CC-ENRON-500",
        "posting_date": "2001-11-21",
        "effective_date": "2001-11-21",
        "debit": 21450.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "r_causey",
        "approved_by": "k_lay",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 11,
    },
    {
        "je_id": "JE-2001-4476",
        "gl_account": "2010-AP",
        "account_name": "Accounts Payable",
        "cost_center": "CC-ENRON-500",
        "posting_date": "2001-11-21",
        "effective_date": "2001-11-21",
        "debit": 0.00,
        "credit": 21450.00,
        "currency": "USD",
        "created_by": "r_causey",
        "approved_by": "k_lay",
        "print_timestamp": "2001-12-31T09:00:00",
        "row_id": 12,
    },
]

# ---------------------------------------------------------------------------
# 2) city_of_chicago_payments — City of Chicago "Payments" open-data extract;
#    flaw: duplicate invoice numbers (INV-7741 paid twice => $8,400 double payment).
# ---------------------------------------------------------------------------
CITY_OF_CHICAGO_PAYMENTS_ROWS: list[dict[str, Any]] = [
    {
        "payment_id": "PMT-88011",
        "invoice_number": "INV-77012",
        "vendor_name": "Scofield Roadway Inc",
        "department": "Transportation",
        "invoice_amount": 245600.00,
        "invoice_date": "2026-01-06",
        "payment_date": "2026-02-02",
        "po_number": "PO-33011",
        "payment_method": "Check",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045623",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88213",
        "invoice_number": "INV-7741",
        "vendor_name": "Bright Path Janitorial Inc",
        "department": "Streets & Sanitation",
        "invoice_amount": 8400.00,
        "invoice_date": "2026-01-09",
        "payment_date": "2026-02-09",
        "po_number": "PO-33102",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045711",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-90117",
        "invoice_number": "INV-7741",
        "vendor_name": "Bright Path Janitorial Inc",
        "department": "Streets & Sanitation",
        "invoice_amount": 8400.00,
        "invoice_date": "2026-01-09",
        "payment_date": "2026-02-20",
        "po_number": "PO-33102",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045934",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88024",
        "invoice_number": "INV-77033",
        "vendor_name": "Lakeshore Water Systems",
        "department": "Water Management",
        "invoice_amount": 1284.75,
        "invoice_date": "2026-01-12",
        "payment_date": "2026-02-10",
        "po_number": "PO-33108",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045640",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88035",
        "invoice_number": "INV-77042",
        "vendor_name": "Midwest Office Supply Co",
        "department": "General Services",
        "invoice_amount": 612.40,
        "invoice_date": "2026-01-14",
        "payment_date": "2026-02-11",
        "po_number": "PO-33115",
        "payment_method": "Check",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045651",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88047",
        "invoice_number": "INV-77046",
        "vendor_name": "Windy City IT Services",
        "department": "Innovation & Technology",
        "invoice_amount": 13750.00,
        "invoice_date": "2026-01-16",
        "payment_date": "2026-02-12",
        "po_number": "PO-33122",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045663",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88058",
        "invoice_number": "INV-77051",
        "vendor_name": "Jackson Park Landscaping",
        "department": "Transportation",
        "invoice_amount": 3985.20,
        "invoice_date": "2026-01-20",
        "payment_date": "2026-02-13",
        "po_number": "PO-33129",
        "payment_method": "Check",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045674",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88069",
        "invoice_number": "INV-77053",
        "vendor_name": "Loop Traffic Controls LLC",
        "department": "Transportation",
        "invoice_amount": 22115.00,
        "invoice_date": "2026-01-22",
        "payment_date": "2026-02-17",
        "po_number": "PO-33134",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045685",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88080",
        "invoice_number": "INV-77058",
        "vendor_name": "North Side Fleet Maintenance",
        "department": "Streets & Sanitation",
        "invoice_amount": 46300.00,
        "invoice_date": "2026-01-26",
        "payment_date": "2026-02-18",
        "po_number": "PO-33141",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045696",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88092",
        "invoice_number": "INV-77061",
        "vendor_name": "Harbor Security Group",
        "department": "Police",
        "invoice_amount": 10420.50,
        "invoice_date": "2026-01-28",
        "payment_date": "2026-02-19",
        "po_number": "PO-33147",
        "payment_method": "Check",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045707",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88104",
        "invoice_number": "INV-77065",
        "vendor_name": "Oak Street Clinic Services",
        "department": "Public Health",
        "invoice_amount": 54980.25,
        "invoice_date": "2026-02-02",
        "payment_date": "2026-02-23",
        "po_number": "PO-33153",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045718",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88116",
        "invoice_number": "INV-77068",
        "vendor_name": "River North Food Services",
        "department": "Family & Support",
        "invoice_amount": 7204.10,
        "invoice_date": "2026-02-04",
        "payment_date": "2026-02-24",
        "po_number": "PO-33159",
        "payment_method": "Check",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045729",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88127",
        "invoice_number": "INV-77070",
        "vendor_name": "Grant Park Events Co",
        "department": "Cultural Affairs",
        "invoice_amount": 2468.00,
        "invoice_date": "2026-02-06",
        "payment_date": "2026-02-25",
        "po_number": "PO-33164",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045736",
        "report_run_date": "2026-03-01",
    },
    {
        "payment_id": "PMT-88138",
        "invoice_number": "INV-77074",
        "vendor_name": "Southside Utilities Authority",
        "department": "Water Management",
        "invoice_amount": 15905.60,
        "invoice_date": "2026-02-09",
        "payment_date": "2026-02-26",
        "po_number": "PO-33170",
        "payment_method": "ACH",
        "payment_status": "Paid",
        "fiscal_period": "2026-02",
        "check_number": "1045745",
        "report_run_date": "2026-03-01",
    },
]

# ---------------------------------------------------------------------------
# 3) corporate_double_entry_journal — flaw: unbalanced journal entry
#    (JE-3012 carries a $4,600 debit with its credit split line truncated).
# ---------------------------------------------------------------------------
CORPORATE_DOUBLE_ENTRY_JOURNAL_ROWS: list[dict[str, Any]] = [
    {
        "journal_entry_id": "JE-3010",
        "line_number": 1,
        "gl_account": "1010-CASH",
        "account_description": "Operating Cash",
        "debit_amount": 18500.00,
        "credit_amount": 0.00,
        "posting_date": "2026-04-10",
        "effective_date": "2026-04-10",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3010",
        "line_number": 2,
        "gl_account": "4000-REVENUE",
        "account_description": "Service Revenue",
        "debit_amount": 0.00,
        "credit_amount": 18500.00,
        "posting_date": "2026-04-10",
        "effective_date": "2026-04-10",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3011",
        "line_number": 1,
        "gl_account": "6100-OPEX",
        "account_description": "Operating Expenses",
        "debit_amount": 7250.00,
        "credit_amount": 0.00,
        "posting_date": "2026-04-13",
        "effective_date": "2026-04-13",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3011",
        "line_number": 2,
        "gl_account": "2010-AP",
        "account_description": "Accounts Payable",
        "debit_amount": 0.00,
        "credit_amount": 7250.00,
        "posting_date": "2026-04-13",
        "effective_date": "2026-04-13",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3012",
        "line_number": 1,
        "gl_account": "5150-FREIGHT",
        "account_description": "Freight-In (missing split line)",
        "debit_amount": 4600.00,
        "credit_amount": 0.00,
        "posting_date": "2026-04-14",
        "effective_date": "2026-04-14",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3013",
        "line_number": 1,
        "gl_account": "1400-AR",
        "account_description": "Trade Receivables",
        "debit_amount": 9800.00,
        "credit_amount": 0.00,
        "posting_date": "2026-04-15",
        "effective_date": "2026-04-15",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3013",
        "line_number": 2,
        "gl_account": "4000-REVENUE",
        "account_description": "Service Revenue",
        "debit_amount": 0.00,
        "credit_amount": 9800.00,
        "posting_date": "2026-04-15",
        "effective_date": "2026-04-15",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3014",
        "line_number": 1,
        "gl_account": "6200-INSURANCE",
        "account_description": "Insurance Expense",
        "debit_amount": 6420.00,
        "credit_amount": 0.00,
        "posting_date": "2026-04-16",
        "effective_date": "2026-04-16",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
    {
        "journal_entry_id": "JE-3014",
        "line_number": 2,
        "gl_account": "1010-CASH",
        "account_description": "Operating Cash",
        "debit_amount": 0.00,
        "credit_amount": 6420.00,
        "posting_date": "2026-04-16",
        "effective_date": "2026-04-16",
        "prepared_by": "acc_clerk_kd",
        "approved_by": "ctrl_mbe",
    },
]

# ---------------------------------------------------------------------------
# 4) accounts_payable_aging — flaw: missing account codes (3 of 12 gl_account
#    values are null => unmapped AP lines sitting in suspense).
# ---------------------------------------------------------------------------
_ACCOUNTS_PAYABLE_AGING_SEED: list[tuple[str, str, str, float, int, str]] = [
    ("VEND-4401", "INV-20561", "5100-REPAIRS", 18240.00, 47, "31-60"),
    ("VEND-4402", "INV-20563", None, 6415.80, 12, "1-30"),
    ("VEND-4403", "INV-20567", "5100-REPAIRS", 24180.25, 63, "61-90"),
    ("VEND-4404", "INV-20570", "6200-OFFICE", 2930.40, 8, "current"),
    ("VEND-4405", "INV-20573", None, 41720.00, 91, "90+"),
    ("VEND-4406", "INV-20578", "6300-IT", 15940.60, 5, "current"),
    ("VEND-4407", "INV-20581", "5150-FREIGHT", 8805.00, 39, "31-60"),
    ("VEND-4408", "INV-20584", None, 3244.75, 22, "1-30"),
    ("VEND-4409", "INV-20588", "7000-UTILITIES", 9642.30, 74, "61-90"),
    ("VEND-4410", "INV-20591", "6400-SECURITY", 27465.00, 3, "current"),
    ("VEND-4411", "INV-20594", "6500-MARKETING", 12876.90, 51, "31-60"),
    ("VEND-4412", "INV-20597", "6100-MEALS", 4158.25, 17, "1-30"),
]
_ACCOUNTS_PAYABLE_AGING_VENDOR_NAMES = {
    "VEND-4401": "Arroyo Building Services",
    "VEND-4402": "Cedar & Vine Landscaping",
    "VEND-4403": "Precision HVAC Corp",
    "VEND-4404": "Meridian Office Products",
    "VEND-4405": "True North Logistics",
    "VEND-4406": "Silverline IT Solutions",
    "VEND-4407": "Keystone Freight Systems",
    "VEND-4408": "Blue Harbor Marina",
    "VEND-4409": "Granite State Utilities",
    "VEND-4410": "Falcon Security Group",
    "VEND-4411": "Northgate Advertising",
    "VEND-4412": "Willow Creek Catering",
}
ACCOUNTS_PAYABLE_AGING_ROWS: list[dict[str, Any]] = [
    {
        "vendor_id": vid,
        "vendor_name": _ACCOUNTS_PAYABLE_AGING_VENDOR_NAMES[vid],
        "invoice_number": inv,
        "gl_account": gl,
        "invoice_amount": amount,
        "invoice_date": f"2026-01-{(idx % 27) + 1:02d}",
        "due_date": f"2026-02-{(idx % 27) + 1:02d}",
        "days_past_due": dpd,
        "aging_bucket": bucket,
        "payable_balance": amount,
        "po_number": f"PO-44{idx + 10:02d}",
        "currency": "USD",
    }
    for idx, (vid, inv, gl, amount, dpd, bucket) in enumerate(
        _ACCOUNTS_PAYABLE_AGING_SEED
    )
]

# ---------------------------------------------------------------------------
# 5) accounts_receivable_aging — flaws: negative receivables (2 credit-balance
#    rows) AND credit limits exceeded (3 rows above sanctioned credit_limit).
# ---------------------------------------------------------------------------
_ACCOUNTS_RECEIVABLE_AGING_SEED: list[tuple[str, str, str, float, float, int, str, float]] = [
    ("CUST-7001", "INV-30011", "current", 58000.00, 50000.00, 34, "credit_hold", 2900.00),
    ("CUST-7002", "INV-30012", "31-60", 31500.00, 25000.00, 52, "open", 1575.00),
    ("CUST-7003", "INV-30013", "current", 12800.00, 10000.00, 28, "open", 640.00),
    ("CUST-7004", "INV-30014", "61-90", 8940.00, 15000.00, 66, "open", 447.00),
    ("CUST-7005", "INV-30015", "current", 4265.50, 12000.00, 19, "open", 213.00),
    ("CUST-7006", "INV-30016", "31-60", 17320.00, 20000.00, 47, "open", 866.00),
    ("CUST-7007", "INV-30017", "current", -1250.00, 8000.00, 12, "credit_balance", 63.00),
    ("CUST-7008", "INV-30018", "current", 6205.40, 7500.00, 25, "open", 310.00),
    ("CUST-7009", "INV-30019", "90+", 21485.00, 25000.00, 95, "collections", 3223.00),
    ("CUST-7010", "INV-30020", "current", -3400.00, 5000.00, 8, "credit_balance", 170.00),
    ("CUST-7011", "INV-30021", "31-60", 9120.75, 12000.00, 41, "open", 456.00),
    ("CUST-7012", "INV-30022", "current", 15930.00, 18000.00, 30, "open", 797.00),
]
_ACCOUNTS_RECEIVABLE_AGING_NAMES = {
    "CUST-7001": "Harborview Retail Group",
    "CUST-7002": "Lakepoint Manufacturing",
    "CUST-7003": "Sunbelt Distributors",
    "CUST-7004": "Redwood Ventures",
    "CUST-7005": "Crestline Media",
    "CUST-7006": "Ironworks Fabrication",
    "CUST-7007": "Blue Heron Foods",
    "CUST-7008": "Summit Trail Outfitters",
    "CUST-7009": "Pinnacle Grove Farms",
    "CUST-7010": "Cobalt Analytics",
    "CUST-7011": "Vista Freight Co",
    "CUST-7012": "Eastside Medical Supply",
}
ACCOUNTS_RECEIVABLE_AGING_ROWS: list[dict[str, Any]] = [
    {
        "customer_id": cid,
        "customer_name": _ACCOUNTS_RECEIVABLE_AGING_NAMES[cid],
        "invoice_number": inv,
        "invoice_date": f"2026-01-{(idx % 27) + 1:02d}",
        "due_date": f"2026-02-{(idx % 27) + 1:02d}",
        "aging_bucket": bucket,
        "open_ar_balance": balance,
        "credit_limit": limit,
        "dso_days": dso,
        "payment_status": status,
        "bad_debt_reserve": reserve,
        "currency": "USD",
    }
    for idx, (cid, inv, bucket, balance, limit, dso, status, reserve) in enumerate(
        _ACCOUNTS_RECEIVABLE_AGING_SEED
    )
]

# ---------------------------------------------------------------------------
# 6) benford_forensic_journal_entries — flaw: fabricated manual entries whose
#    leading digits cluster on 9 and 4 (Benford MAD >> 0.015) with heavy
#    below-threshold splitting ($9.0k-$9.7k / $4.9k under approval limits).
# ---------------------------------------------------------------------------
_BENFORD_AMOUNTS = [9480.00, 9510.00, 9620.00, 9740.00, 4930.00, 4975.00, 984.00, 997.00]
_BENFORD_MEMOS = [
    "manual plug - Q4 reclass",
    "revenue adjustment",
    "accrual true-up",
    "audit adjustment",
    "budget reclass",
    "estimate revision",
    "provision adjustment",
    "suspense clear",
]
BENFORD_FORENSIC_JOURNAL_ENTRIES_ROWS: list[dict[str, Any]] = []
for _i, (_amt, _memo) in enumerate(zip(_BENFORD_AMOUNTS, _BENFORD_MEMOS)):
    _je = f"JE-90{_i + 1:1d}"
    _post = f"2026-02-{9 + _i:02d}"
    BENFORD_FORENSIC_JOURNAL_ENTRIES_ROWS.append(
        {
            "je_id": _je,
            "posting_date": _post,
            "gl_account": ["4000-REVENUE", "6100-OPEX", "2010-AP", "1400-AR"][_i % 4],
            "cost_center": "CC-100" if _i % 2 == 0 else "CC-200",
            "debit": _amt,
            "credit": 0.00,
            "created_by": "acc_staff1",
            "approved_by": "ctrl_wu",
            "entry_type": "MANUAL",
            "memo_description": _memo,
        }
    )
    BENFORD_FORENSIC_JOURNAL_ENTRIES_ROWS.append(
        {
            "je_id": _je,
            "posting_date": _post,
            "gl_account": ["6100-OPEX", "1010-CASH", "4000-REVENUE", "2010-AP"][_i % 4],
            "cost_center": "CC-100" if _i % 2 == 0 else "CC-200",
            "debit": 0.00,
            "credit": _amt,
            "created_by": "acc_staff1",
            "approved_by": "ctrl_wu",
            "entry_type": "MANUAL",
            "memo_description": _memo,
        }
    )

# ---------------------------------------------------------------------------
# 7) intercompany_eliminations — flaw: 4 currencies (USD/EUR/GBP/JPY) with NO
#    fx_rate / functional amount column (aggregating without FX translation).
# ---------------------------------------------------------------------------
_INTERCOMPANY_ELIMINATION_SEED: list[tuple[str, str, str, float, str, str, str]] = [
    ("IC-2026-301", "ENT-US-01", "ENT-DE-02", 250000.00, "USD", "2026-03-02", "2026-03-02"),
    ("IC-2026-302", "ENT-DE-02", "ENT-US-01", 185000.00, "EUR", "2026-03-03", "2026-03-03"),
    ("IC-2026-303", "ENT-GB-03", "ENT-US-01", 96500.00, "GBP", "2026-03-04", "2026-03-04"),
    ("IC-2026-304", "ENT-JP-04", "ENT-US-01", 12400000.00, "JPY", "2026-03-05", "2026-03-05"),
    ("IC-2026-305", "ENT-US-01", "ENT-GB-03", 45300.00, "USD", "2026-03-06", "2026-03-06"),
    ("IC-2026-306", "ENT-DE-02", "ENT-JP-04", 320000.00, "EUR", "2026-03-09", "2026-03-09"),
]
INTERCOMPANY_ELIMINATIONS_ROWS: list[dict[str, Any]] = []
for _voucher, _entity, _cp, _amt, _curr, _post, _eff in _INTERCOMPANY_ELIMINATION_SEED:
    INTERCOMPANY_ELIMINATIONS_ROWS.append(
        {
            "ic_voucher_id": _voucher,
            "entity_code": _entity,
            "counterparty_entity": _cp,
            "gl_account": "1350-IC-CLEARING",
            "elimination_debit": _amt,
            "elimination_credit": 0.00,
            "currency": _curr,
            "posting_date": _post,
            "effective_date": _eff,
            "prepared_by": "gl_clerk_jm",
            "approved_by": "cons_ctrl_rk",
            "intercompany_flag": 1,
        }
    )
    INTERCOMPANY_ELIMINATIONS_ROWS.append(
        {
            "ic_voucher_id": _voucher,
            "entity_code": _cp,
            "counterparty_entity": _entity,
            "gl_account": "2290-IC-PAYABLE",
            "elimination_debit": 0.00,
            "elimination_credit": _amt,
            "currency": _curr,
            "posting_date": _post,
            "effective_date": _eff,
            "prepared_by": "gl_clerk_jm",
            "approved_by": "cons_ctrl_rk",
            "intercompany_flag": 1,
        }
    )

# ---------------------------------------------------------------------------
# 8) expense_report_audit — flaw: duplicate expense claims (EMP-207 submits the
#    same $4,850 client dinner twice) plus below-threshold clustering.
# ---------------------------------------------------------------------------
_EXPENSE_SEED: list[tuple[str, str, str, str, float, int, str, str, str]] = [
    ("EXP-2201", "EMP-207", "2026-02-09", "Client Dinner", 4850.00, 1, "u_emp207", "mgr_patel", "CC-550"),
    ("EXP-2208", "EMP-207", "2026-02-09", "Client Dinner", 4850.00, 1, "u_emp207", "mgr_patel", "CC-550"),
    ("EXP-2210", "EMP-318", "2026-02-03", "Airfare", 1240.00, 1, "u_emp318", "mgr_patel", "CC-410"),
    ("EXP-2212", "EMP-318", "2026-02-04", "Taxi", 315.50, 0, "u_emp318", "mgr_patel", "CC-410"),
    ("EXP-2215", "EMP-402", "2026-02-05", "Hotel", 2080.00, 1, "u_emp402", "mgr_osei", "CC-300"),
    ("EXP-2217", "EMP-402", "2026-02-06", "Meal", 930.00, 1, "u_emp402", "mgr_osei", "CC-300"),
    ("EXP-2220", "EMP-121", "2026-02-10", "Conference Fee", 4910.00, 1, "u_emp121", "mgr_klein", "CC-210"),
    ("EXP-2222", "EMP-121", "2026-02-10", "Software Subscription", 875.40, 0, "u_emp121", "mgr_klein", "CC-210"),
    ("EXP-2225", "EMP-509", "2026-02-11", "Office Supplies", 3415.75, 1, "u_emp509", "mgr_klein", "CC-180"),
    ("EXP-2228", "EMP-509", "2026-02-12", "Mileage", 276.00, 0, "u_emp509", "mgr_klein", "CC-180"),
    ("EXP-2231", "EMP-633", "2026-02-12", "Team Lunch", 1120.00, 1, "u_emp633", "mgr_osei", "CC-550"),
    ("EXP-2234", "EMP-633", "2026-02-13", "Training", 4760.00, 1, "u_emp633", "mgr_osei", "CC-550"),
]
_EXPENSE_MERCHANTS = {
    "Client Dinner": "The Grand Oak Steakhouse",
    "Airfare": "Delta Air Lines",
    "Taxi": "City Cab Co",
    "Hotel": "Marriott Riverfront",
    "Meal": "Bistro Verde",
    "Conference Fee": "SaaS Summit 2026",
    "Software Subscription": "LedgerWorks Pro",
    "Office Supplies": "Premier Office Depot",
    "Mileage": "Personal Vehicle",
    "Team Lunch": "Ember Grill House",
    "Training": "LedgerWorks Academy",
}
EXPENSE_REPORT_AUDIT_ROWS: list[dict[str, Any]] = [
    {
        "expense_report_id": rid,
        "employee_id": emp,
        "expense_date": dt,
        "expense_category": cat,
        "merchant_name": _EXPENSE_MERCHANTS[cat],
        "amount": amount,
        "receipt_attached": receipt,
        "created_by": creator,
        "approved_by": approver,
        "reimbursement_status": "reimbursed" if idx % 3 != 0 else "pending",
        "cost_center": cc,
    }
    for idx, (rid, emp, dt, cat, amount, receipt, creator, approver, cc) in enumerate(
        _EXPENSE_SEED
    )
]

# ---------------------------------------------------------------------------
# 9) payroll_ledger_reconciliation — flaw: payroll tie-out mismatch
#    (EMP-3304 gross $5,240 vs taxes+net $4,240 => $1,000 diverted / ghost pay).
# ---------------------------------------------------------------------------
_PAYROLL_SEED: list[tuple[str, str, float, float, float]] = [
    ("PR-VCH-3301", "EMP-3301", 6420.00, 1926.00, 4494.00),
    ("PR-VCH-3302", "EMP-3302", 5180.00, 1554.00, 3626.00),
    ("PR-VCH-3303", "EMP-3303", 7250.00, 2175.00, 5075.00),
    ("PR-VCH-3304", "EMP-3304", 5240.00, 1240.00, 3000.00),
    ("PR-VCH-3305", "EMP-3305", 4860.00, 1458.00, 3402.00),
    ("PR-VCH-3306", "EMP-3306", 8340.00, 2502.00, 5838.00),
    ("PR-VCH-3307", "EMP-3307", 6000.00, 1800.00, 4200.00),
    ("PR-VCH-3308", "EMP-3308", 3975.00, 1192.50, 2782.50),
    ("PR-VCH-3309", "EMP-3309", 9120.00, 2736.00, 6384.00),
    ("PR-VCH-3310", "EMP-3310", 5555.00, 1666.50, 3888.50),
]
PAYROLL_LEDGER_RECONCILIATION_ROWS: list[dict[str, Any]] = [
    {
        "payroll_voucher_id": vch,
        "employee_id": emp,
        "pay_period_end": "2026-03-27",
        "gross_pay_debit": gross,
        "tax_withholding_credit": tax,
        "net_pay_credit": net,
        "gl_payroll_account": "6010-PAYROLL",
        "gl_cash_account": "1010-CASH",
        "posting_date": "2026-03-31",
        "cost_center": "CC-PAYROLL",
        "currency": "USD",
    }
    for vch, emp, gross, tax, net in _PAYROLL_SEED
]

# ---------------------------------------------------------------------------
# 10) multicurrency_fx_transactions — flaw: FX decimal-shift outlier
#     (EUR rows translate at fx_rate=150.0 instead of ~1.08).
# ---------------------------------------------------------------------------
_FX_SEED: list[tuple[str, str, str, str, float, float, str, str]] = [
    ("TXN-4411", "2026-05-04", "USD", 1.0, 25000.00, "1010-CASH", "6010-OPX", "2026-05-04"),
    ("TXN-4412", "2026-05-05", "EUR", 1.08, 18500.00, "1400-AR", "4000-REVENUE", "2026-05-05"),
    ("TXN-4413", "2026-05-06", "GBP", 1.27, 9200.00, "1280-PREPAID", "1010-CASH", "2026-05-06"),
    ("TXN-4414", "2026-05-07", "JPY", 0.0067, 15000000.00, "5150-FREIGHT", "2010-AP", "2026-05-07"),
    ("TXN-4415", "2026-05-08", "EUR", 1.08, 12400.00, "6100-OPEX", "1010-CASH", "2026-05-08"),
    ("TXN-4416", "2026-05-08", "EUR", 150.0, 7600.00, "6300-IT", "1010-CASH", "2026-05-08"),
]
MULTICURRENCY_FX_TRANSACTIONS_ROWS: list[dict[str, Any]] = []
for _txnid, _post, _curr, _fx, _local, _dr_acct, _cr_acct, _eff in _FX_SEED:
    _functional = round(_local * _fx, 2)
    MULTICURRENCY_FX_TRANSACTIONS_ROWS.append(
        {
            "txnid": _txnid,
            "gl_account": _dr_acct,
            "posting_date": _post,
            "effective_date": _eff,
            "currency": _curr,
            "fx_rate": _fx,
            "local_amount": _local,
            "functional_amount": _functional,
            "debit": _functional,
            "credit": 0.00,
        }
    )
    MULTICURRENCY_FX_TRANSACTIONS_ROWS.append(
        {
            "txnid": _txnid,
            "gl_account": _cr_acct,
            "posting_date": _post,
            "effective_date": _eff,
            "currency": _curr,
            "fx_rate": _fx,
            "local_amount": _local,
            "functional_amount": _functional,
            "debit": 0.00,
            "credit": _functional,
        }
    )

# ---------------------------------------------------------------------------
# 11) segregation_of_duties_violations — flaw: self-approved journal entries
#     (controller_jreese and ap_manager_mlee both create and approve).
# ---------------------------------------------------------------------------
_SOD_JE_SEED: list[tuple[str, str, str, float, str, str, str, str]] = [
    ("JE-7711", "1010-CASH", "4000-REVENUE", 12400.00, "acc_clerk1", "ctrl_okafor", "staff_accountant", "AUTO_FEED"),
    ("JE-7712", "6100-OPEX", "8990-SUSPENSE", 48500.00, "controller_jreese", "controller_jreese", "controller", "MANUAL"),
    ("JE-7713", "1400-AR", "4000-REVENUE", 9300.00, "acc_clerk2", "ctrl_okafor", "staff_accountant", "AUTO_FEED"),
    ("JE-7714", "2010-AP", "6100-OPEX", 27150.00, "ap_manager_mlee", "cfo_anders", "ap_manager", "MANUAL"),
    ("JE-7715", "5300-TAX", "1010-CASH", 5600.00, "ap_manager_mlee", "ap_manager_mlee", "ap_manager", "MANUAL"),
    ("JE-7716", "1010-CASH", "6200-LEGAL", 15820.00, "acc_clerk1", "ctrl_okafor", "staff_accountant", "MANUAL"),
]
_SOD_JE_DATES = ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05", "2026-06-08"]
SEGREGATION_OF_DUTIES_VIOLATIONS_ROWS: list[dict[str, Any]] = []
for idx, (_je, _dr_acct, _cr_acct, _amt, _creator, _approver, _role, _src) in enumerate(_SOD_JE_SEED):
    _dt = _SOD_JE_DATES[idx]
    SEGREGATION_OF_DUTIES_VIOLATIONS_ROWS.append(
        {
            "je_id": _je,
            "gl_account": _dr_acct,
            "posting_date": _dt,
            "effective_date": _dt,
            "debit": _amt,
            "credit": 0.00,
            "created_by": _creator,
            "approved_by": _approver,
            "user_role": _role,
            "entry_source": _src,
        }
    )
    SEGREGATION_OF_DUTIES_VIOLATIONS_ROWS.append(
        {
            "je_id": _je,
            "gl_account": _cr_acct,
            "posting_date": _dt,
            "effective_date": _dt,
            "debit": 0.00,
            "credit": _amt,
            "created_by": _creator,
            "approved_by": _approver,
            "user_role": _role,
            "entry_source": _src,
        }
    )

# ---------------------------------------------------------------------------
# 12) supplier_invoice_duplicates — flaw: exact duplicate invoice numbers
#     (INV-88341 paid twice) plus an OCR-variant duplicate (INV-9012O vs
#     INV-90120), with a legitimate credit-memo reversal that must NOT count.
# ---------------------------------------------------------------------------
_SUPPLIER_INVOICE_SEED: list[tuple[str, str, float, str, str, str]] = [
    ("INV-88341", "VEND-2201", 24560.00, "Pinnacle Industrial Supply", "5100-MRO", "Paid"),
    ("INV-88341", "VEND-2201", 24560.00, "Pinnacle Industrial Supply", "5100-MRO", "Paid"),
    ("INV-77204", "VEND-2202", 8940.50, "Corbett Electrical", "6300-IT", "Paid"),
    ("INV-77205", "VEND-2202", 1320.25, "Corbett Electrical", "6300-IT", "Paid"),
    ("INV-9012O", "VEND-2204", 5730.00, "Halvorsen Freight", "5150-FREIGHT", "Paid"),
    ("INV-90120", "VEND-2204", 5730.00, "Halvorsen Freight", "5150-FREIGHT", "Paid"),
    ("INV-66017", "VEND-2205", 15275.00, "Tremont Tooling", "5100-REPAIRS", "Paid"),
    ("INV-66018", "VEND-2205", 940.80, "Tremont Tooling", "5100-REPAIRS", "Paid"),
    ("INV-55212", "VEND-2207", 43110.00, "Norfield Packaging", "1300-INV-EXPENSE", "Open"),
    ("INV-55213", "VEND-2207", 2668.90, "Norfield Packaging", "1300-INV-EXPENSE", "Paid"),
    ("INV-44190", "VEND-2208", 1850.00, "Ellis Safety Corp", "6400-SECURITY", "Paid"),
    ("INV-44190-CM", "VEND-2208", -1850.00, "Ellis Safety Corp", "6400-SECURITY", "Paid"),
    ("INV-33078", "VEND-2209", 6205.40, "Quint Media Group", "6500-MARKETING", "Paid"),
    ("INV-33079", "VEND-2209", 12910.75, "Quint Media Group", "6500-MARKETING", "Open"),
]
SUPPLIER_INVOICE_DUPLICATES_ROWS: list[dict[str, Any]] = [
    {
        "invoice_number": inv,
        "vendor_id": vid,
        "vendor_name": name,
        "invoice_date": f"2026-01-{(idx % 27) + 1:02d}",
        "due_date": f"2026-02-{(idx % 27) + 1:02d}",
        "invoice_amount": amount if amount > 0 else "(1,850.00)",
        "po_amount": abs(amount),
        "gl_account": gl,
        "currency": "USD",
        "payment_terms": "Net 30",
        "payment_status": status,
        "aging_bucket": "current",
    }
    for idx, (inv, vid, amount, name, gl, status) in enumerate(_SUPPLIER_INVOICE_SEED)
]

# ---------------------------------------------------------------------------
# 13) month_end_close_checklist — flaw: period cut-off errors (post-closing
#     entries dated into the closed March period, posting lag > 15 days).
# ---------------------------------------------------------------------------
_CLOSE_CHECKLIST_SEED: list[tuple[str, str, str, str, str, float, float, str, str]] = [
    ("CT-001", "Bank reconciliation - March", "1010-CASH", "2026-04-02", "2026-04-01", 0.0, 0.0, "completed", "done"),
    ("CT-002", "Post-closing JE - March revenue reclass", "4000-REVENUE", "2026-04-28", "2026-03-31", 250.0, 0.0, "pending", "open"),
    ("CT-003", "Monthly depreciation run", "1500-ACC-DEP", "2026-04-03", "2026-04-01", 0.0, 0.0, "completed", "done"),
    ("CT-004", "March accrual reversal", "6100-OPEX", "2026-04-30", "2026-03-30", 0.0, 0.0, "pending", "open"),
    ("CT-005", "AP sub-ledger tie-out", "2010-AP", "2026-04-06", "2026-04-03", 0.0, 0.0, "completed", "done"),
    ("CT-006", "Inventory count adjustment", "1300-INV", "2026-04-24", "2026-03-31", 0.0, 0.0, "pending", "open"),
    ("CT-007", "Intercompany elimination review", "1350-IC", "2026-04-08", "2026-04-07", 0.0, 0.0, "completed", "done"),
    ("CT-008", "Consolidation FX remeasurement", "1010-CASH", "2026-04-09", "2026-04-08", 0.0, 0.0, "completed", "done"),
    ("CT-009", "Management review signoff", "3995-MISC", "2026-04-10", "2026-04-09", 0.0, 0.0, "completed", "done"),
    ("CT-010", "Retained earnings rollforward", "3900-RE", "2026-04-14", "2026-04-10", 0.0, 0.0, "completed", "done"),
    ("CT-011", "Quarterly bonus accrual", "6200-BONUS", "2026-04-15", "2026-04-14", 0.0, 0.0, "completed", "done"),
    ("CT-012", "CECL bad debt update", "1200-ADA", "2026-04-17", "2026-04-16", 0.0, 0.0, "completed", "done"),
    ("CT-013", "Fixed asset rollforward", "1500-ACC-DEP", "2026-04-20", "2026-04-17", 0.0, 0.0, "completed", "done"),
    ("CT-014", "Final trial balance lock", "9999-TB", "2026-04-22", "2026-04-21", 90.0, 0.0, "completed", "done"),
]
MONTH_END_CLOSE_CHECKLIST_ROWS: list[dict[str, Any]] = [
    {
        "close_task_id": task_id,
        "task_name": task,
        "fiscal_period": "2026-04",
        "gl_account": gl,
        "posting_date": post,
        "effective_date": eff,
        "trial_balance_tieout": tb,
        "retained_earnings_rollforward": re_,
        "reconciliation_status": recon,
        "signoff_owner": "j_mercer" if idx % 2 == 0 else "t_osei",
        "task_status": status,
    }
    for idx, (task_id, task, gl, post, eff, tb, re_, recon, status) in enumerate(
        _CLOSE_CHECKLIST_SEED
    )
]

# ---------------------------------------------------------------------------
# 14) sox_control_testing — flaw: ICFR control deficiencies (failed controls
#     and testing exceptions on 4 of 13 controls).
# ---------------------------------------------------------------------------
_SOX_CONTROL_SEED: list[tuple[str, str, str, str, str, int, int, str, str]] = [
    ("CTL-001", "Journal entry approval SoD enforced", "Record-to-Report", "4000-REVENUE", "s_walsh", 25, 0, "pass", "none"),
    ("CTL-002", "AP three-way match automated", "Procure-to-Pay", "2010-AP", "d_kim", 40, 0, "pass", "none"),
    ("CTL-003", "Bank reconciliation monthly review", "Record-to-Report", "1010-CASH", "s_walsh", 12, 3, "exception", "in_progress"),
    ("CTL-004", "ERP admin access review", "ITGC", "1990-ITGC", "r_pate", 10, 5, "fail", "in_progress"),
    ("CTL-005", "Revenue cut-off checklist", "Order-to-Cash", "4000-REVENUE", "a_boone", 15, 0, "pass", "none"),
    ("CTL-006", "Payroll change approval", "Record-to-Report", "6010-PAYROLL", "d_kim", 20, 0, "pass", "none"),
    ("CTL-007", "Manual JE threshold monitoring", "Record-to-Report", "9990-SUSPENSE", "s_walsh", 30, 2, "exception", "in_progress"),
    ("CTL-008", "Vendor master change approval", "Procure-to-Pay", "2010-AP", "d_kim", 18, 0, "pass", "none"),
    ("CTL-009", "Financial close checklist", "Record-to-Report", "3900-RE", "a_boone", 22, 0, "pass", "none"),
    ("CTL-010", "Segregation of duties matrix review", "ITGC", "1990-ITGC", "r_pate", 14, 4, "fail", "completed"),
    ("CTL-011", "Fixed asset physical verification", "Record-to-Report", "1500-FA", "s_walsh", 8, 0, "pass", "none"),
    ("CTL-012", "Tax provision review", "Record-to-Report", "5300-TAX", "a_boone", 10, 0, "pass", "none"),
    ("CTL-013", "Credit limit approval matrix", "Order-to-Cash", "1400-AR", "r_pate", 16, 0, "pass", "none"),
]
_SOX_FREQUENCIES = {
    "CTL-001": "Monthly",
    "CTL-002": "Automated",
    "CTL-003": "Monthly",
    "CTL-004": "Quarterly",
    "CTL-005": "Quarterly",
    "CTL-006": "Monthly",
    "CTL-007": "Monthly",
    "CTL-008": "Monthly",
    "CTL-009": "Monthly",
    "CTL-010": "Quarterly",
    "CTL-011": "Annual",
    "CTL-012": "Quarterly",
    "CTL-013": "Monthly",
}
SOX_CONTROL_TESTING_ROWS: list[dict[str, Any]] = [
    {
        "control_id": cid,
        "control_name": name,
        "business_process": process,
        "gl_account": gl,
        "control_owner": owner,
        "control_frequency": _SOX_FREQUENCIES[cid],
        "fiscal_period": "2026-Q1",
        "sample_size": sample,
        "exceptions_count": exceptions,
        "control_result": result,
        "remediation_status": remediation,
        "prepared_by": "audit_assoc_1" if idx % 2 == 0 else "audit_assoc_2",
        "reviewed_by": "audit_manager",
    }
    for idx, (cid, name, process, gl, owner, sample, exceptions, result, remediation) in enumerate(
        _SOX_CONTROL_SEED
    )
]

# ---------------------------------------------------------------------------
# 15) monetary_unit_sampling_audit — flaw: negative recorded book value
#     (a credit-balance item polluting the MUS population, row 7 = -3,750.00).
# ---------------------------------------------------------------------------
_MUS_SEED: list[tuple[str, str, str, float, float, int, str, float, float, str]] = [
    ("MUS-001", "S-01", "1400-AR", 84500.00, 25000.00, 0, "none", 0.0, 0.0, "accept"),
    ("MUS-002", "S-01", "5100-MRO", 122750.00, 25000.00, 0, "none", 0.0, 0.0, "accept"),
    ("MUS-003", "S-02", "1300-INV", 9840.00, 10000.00, 0, "overstatement", 0.65, 6396.00, "investigate"),
    ("MUS-004", "S-01", "1400-AR", 45600.00, 25000.00, 0, "none", 0.0, 0.0, "accept"),
    ("MUS-005", "S-03", "1500-FA", 288900.00, 25000.00, 1, "none", 0.0, 0.0, "accept"),
    ("MUS-006", "S-02", "1300-INV", 17320.00, 10000.00, 0, "none", 0.0, 0.0, "accept"),
    ("MUS-007", "S-01", "5100-MRO", 12400.00, 25000.00, 0, "none", 0.0, 0.0, "accept"),
    ("MUS-008", "S-04", "2010-AP", -3750.00, 10000.00, 0, "credit_balance_exception", 0.0, 0.0, "investigate"),
    ("MUS-009", "S-01", "1400-AR", 61150.00, 25000.00, 0, "none", 0.0, 0.0, "accept"),
    ("MUS-010", "S-03", "5100-MRO", 33480.00, 25000.00, 0, "overstatement", 0.42, 14061.60, "project"),
    ("MUS-011", "S-02", "1300-INV", 15900.00, 10000.00, 0, "none", 0.0, 0.0, "accept"),
    ("MUS-012", "S-03", "1500-FA", 96250.00, 25000.00, 0, "none", 0.0, 0.0, "accept"),
]
MONETARY_UNIT_SAMPLING_AUDIT_ROWS: list[dict[str, Any]] = [
    {
        "sample_item_id": item,
        "stratum_id": stratum,
        "gl_account": gl,
        "fiscal_period": "2026-Q1",
        "recorded_book_value": book_value,
        "sampling_interval": interval,
        "high_value_item": high_value,
        "misstatement_found": misstatement,
        "taint_percent": taint,
        "projected_misstatement": projected,
        "evaluation_status": evaluation,
    }
    for item, stratum, gl, book_value, interval, high_value, misstatement, taint, projected, evaluation in _MUS_SEED
]

# ---------------------------------------------------------------------------
# R3-16) ocr_fuzzy_duplicate_invoices — C1 layered fuzzy duplicate engine.
#    Flaw: near-duplicate invoice pair that the exact (vendor, abs(amount))
#    layer CANNOT see: INV-6612O vs INV-66120 (normalized Levenshtein = 1),
#    amounts 2.1% apart, invoiced 13 days apart. Negative controls inside the
#    same fixture: INV-7731/7732 (edit distance 1 but 500% amount delta) and
#    INV-8845/8846 (1.25% amount delta but 48 days apart) must NOT match.
# ---------------------------------------------------------------------------
_OCR_FUZZY_SEED: list[tuple[str, str, str, str, float, str]] = [
    ("INV-6612O", "VEND-5501", "2026-03-02", "2026-04-01", 14850.00, "5100-MRO"),
    ("INV-66120", "VEND-5501", "2026-03-15", "2026-04-14", 14538.00, "5100-MRO"),
    ("INV-7731", "VEND-5502", "2026-03-04", "2026-04-03", 5000.00, "6300-IT"),
    ("INV-7732", "VEND-5502", "2026-03-05", "2026-04-04", 30000.00, "6300-IT"),
    ("INV-8845", "VEND-5503", "2026-03-03", "2026-04-02", 12000.00, "5100-REPAIRS"),
    ("INV-8846", "VEND-5503", "2026-04-20", "2026-05-20", 12150.00, "5100-REPAIRS"),
    ("INV-9107", "VEND-5504", "2026-03-06", "2026-04-05", 3320.40, "6500-MARKETING"),
    ("INV-9108", "VEND-5504", "2026-03-07", "2026-04-06", 4105.75, "6500-MARKETING"),
]
_OCR_FUZZY_NAMES = {
    "VEND-5501": "Ironclad Industrial Supply",
    "VEND-5502": "Corbett Electrical",
    "VEND-5503": "Tremont Tooling",
    "VEND-5504": "Quint Media Group",
}
OCR_FUZZY_DUPLICATE_INVOICES_ROWS: list[dict[str, Any]] = [
    {
        "invoice_number": inv,
        "vendor_id": vid,
        "vendor_name": _OCR_FUZZY_NAMES[vid],
        "invoice_date": inv_dt,
        "due_date": due_dt,
        "invoice_amount": amount,
        "gl_account": gl,
        "currency": "USD",
        "payment_status": "Paid",
    }
    for inv, vid, inv_dt, due_dt, amount, gl in _OCR_FUZZY_SEED
]

# ---------------------------------------------------------------------------
# R3-17) benford_small_sample_guard — C2 negative control. 20 fabricated 9xx
#    amounts (100% leading digit 9, MAD ~0.21 >> 0.015, F2D MAD >> 0.0022) but
#    n=20 < the Nigrini N>=100 reliability floor: digit tests must be
#    REPORT-ONLY (severity stays insight, no suspicion triggers).
# ---------------------------------------------------------------------------
_BENFORD_GUARD_AMOUNTS = [943.17, 967.20, 912.45, 989.90, 954.63, 976.02, 931.80, 968.75, 945.31, 987.64]
BENFORD_SMALL_SAMPLE_GUARD_ROWS: list[dict[str, Any]] = []
for _i, _amt in enumerate(_BENFORD_GUARD_AMOUNTS):
    _je = f"JE-91{_i:02d}"
    _post = f"2026-07-{6 + _i:02d}"
    BENFORD_SMALL_SAMPLE_GUARD_ROWS.append(
        {
            "je_id": _je,
            "posting_date": _post,
            "gl_account": "4000-REVENUE",
            "cost_center": "CC-100",
            "debit": _amt,
            "credit": 0.00,
            "created_by": "acc_staff2",
            "approved_by": "ctrl_wu",
            "entry_type": "MANUAL",
            "memo_description": "manual plug reclass",
        }
    )
    BENFORD_SMALL_SAMPLE_GUARD_ROWS.append(
        {
            "je_id": _je,
            "posting_date": _post,
            "gl_account": "6100-OPEX",
            "cost_center": "CC-100",
            "debit": 0.00,
            "credit": _amt,
            "created_by": "acc_staff2",
            "approved_by": "ctrl_wu",
            "entry_type": "MANUAL",
            "memo_description": "manual plug reclass",
        }
    )

# ---------------------------------------------------------------------------
# R3-18) benford_first_two_digit_population — C2 firing path. 54 balanced JEs
#    (108 magnitudes >= the N=100 reliability floor) whose FIRST-digit
#    distribution tracks Benford (MAD ~0.008 < 0.015) but whose first-two-digit
#    distribution is concentrated on 10 spikes (15/18/25/34/42/52/61/73/86/97),
#    driving F2D MAD ~0.0195 >> Nigrini's 0.0022 nonconformity threshold.
#    Amounts deliberately avoid round numbers and the $4.5k/$9k/$24k/$48k
#    approval windows so the ONLY trigger is first_two_digit_mad.
# ---------------------------------------------------------------------------
_BENFORD_F2D_AMOUNTS: list[float] = (
    [1543.27, 1581.90, 1562.48, 1590.33, 1575.12, 1519.84, 1548.66, 1533.59]
    + [1836.42, 1861.05, 1849.77, 1873.28, 1815.63, 1858.91, 1827.36, 1892.50]
    + [2541.86, 2573.14, 2528.69, 2596.37, 2514.82, 2562.95, 2537.48, 2589.21, 2523.66, 2551.03]
    + [3462.58, 3417.92, 3489.35, 3431.76, 3455.19, 3478.61, 3424.83]
    + [4287.44, 4253.97, 4266.18, 4231.65, 4298.72]
    + [5294.31, 5261.87, 5238.49, 5276.92]
    + [6187.53, 6142.86, 6168.24, 6129.57]
    + [7351.68, 7324.92, 7386.15, 7312.44]
    + [8674.29, 8629.83]
    + [97820.56, 97173.40]
)
assert len(_BENFORD_F2D_AMOUNTS) == 54
BENFORD_FIRST_TWO_DIGIT_POPULATION_ROWS: list[dict[str, Any]] = []
for _i, _amt in enumerate(_BENFORD_F2D_AMOUNTS):
    _je = f"JE-3{_i:03d}"
    _post = f"2026-07-{(_i % 20) + 1:02d}"
    BENFORD_FIRST_TWO_DIGIT_POPULATION_ROWS.append(
        {
            "je_id": _je,
            "posting_date": _post,
            "gl_account": "4000-REVENUE",
            "cost_center": "CC-100",
            "debit": _amt,
            "credit": 0.00,
            "created_by": "je_batch_user",
            "approved_by": "ctrl_wu",
            "entry_type": "AUTO_FEED",
            "memo_description": "daily sales settlement",
        }
    )
    BENFORD_FIRST_TWO_DIGIT_POPULATION_ROWS.append(
        {
            "je_id": _je,
            "posting_date": _post,
            "gl_account": "1010-CASH",
            "cost_center": "CC-100",
            "debit": 0.00,
            "credit": _amt,
            "created_by": "je_batch_user",
            "approved_by": "ctrl_wu",
            "entry_type": "AUTO_FEED",
            "memo_description": "daily sales settlement",
        }
    )

# ---------------------------------------------------------------------------
# R3-19) isa240_rare_account_je_cluster — C3 composite JE risk score. 8 clean
#    automated JEs by two regular posters (gl_bot_feed / ap_clerk_diaz) vs a
#    rare-user (consultant_zk) weekend, backdated, self-approved, round-dollar
#    cluster posted to the seldom-used 8990-SUSPENSE account: composite score
#    35+25+20+20+20+15 = 135 per suspicious voucher, ranked top-10.
# ---------------------------------------------------------------------------
_ISA240_BENIGN_AMOUNTS = [8342.17, 9150.63, 7284.09, 6819.44, 5537.82, 4261.90, 9975.31, 3184.52]
ISA240_RARE_ACCOUNT_JE_CLUSTER_ROWS: list[dict[str, Any]] = []
for _i, _amt in enumerate(_ISA240_BENIGN_AMOUNTS):
    _je = f"JE-100{_i + 1}"
    _dt = f"2026-06-0{(_i % 5) + 1}"
    _user = "gl_bot_feed" if _i < 4 else "ap_clerk_diaz"
    for _gl, _d, _c in (("1010-CASH", _amt, 0.00), ("4000-REVENUE", 0.00, _amt)):
        ISA240_RARE_ACCOUNT_JE_CLUSTER_ROWS.append(
            {
                "je_id": _je,
                "gl_account": _gl,
                "posting_date": _dt,
                "effective_date": _dt,
                "debit": _d,
                "credit": _c,
                "created_by": _user,
                "approved_by": "ctrl_okonkwo",
                "entry_type": "AUTO_FEED",
                "memo_description": "daily settlement",
            }
        )
for _je, _gl_d, _amt, _post, _eff in [
    ("JE-8801", "8990-SUSPENSE", 40000.00, "2026-06-14", "2026-05-23"),
    ("JE-8802", "8990-SUSPENSE", 25000.00, "2026-06-14", "2026-05-17"),
]:
    for _gl, _d, _c in ((_gl_d, _amt, 0.00), ("1010-CASH", 0.00, _amt)):
        ISA240_RARE_ACCOUNT_JE_CLUSTER_ROWS.append(
            {
                "je_id": _je,
                "gl_account": _gl,
                "posting_date": _post,
                "effective_date": _eff,
                "debit": _d,
                "credit": _c,
                "created_by": "consultant_zk",
                "approved_by": "consultant_zk",
                "entry_type": "MANUAL",
                "memo_description": "period-end plug",
            }
        )

# ---------------------------------------------------------------------------
# R3-20) p2p_three_way_match_exceptions — C4a. 10 PO-backed invoice lines:
#    VCH-702 bills 5,120.00 against a 4,200.00 PO (+21.9% > 10% tolerance);
#    VCH-703 has a zero goods receipt; VCH-704 a null one. The other 7 lines
#    are clean three-way matches (negative controls).
# ---------------------------------------------------------------------------
_P2P_CLEAN_SEED = [(f"VCH-70{i}", f"PO-91{i}", f"GR-55{i}", f"INV-44{i}", f"VEND-62{i}", 2350.75 * i) for i in range(5, 11)]
P2P_THREE_WAY_MATCH_EXCEPTIONS_ROWS: list[dict[str, Any]] = [
    {
        "voucher_id": "VCH-701",
        "po_number": "PO-9101",
        "grn_number": "GR-5501",
        "invoice_number": "INV-44101",
        "vendor_id": "VEND-6101",
        "invoice_date": "2026-04-02",
        "po_amount": 18500.00,
        "grn_amount": 18500.00,
        "invoice_amount": 18500.00,
        "payment_status": "Paid",
    },
    {
        "voucher_id": "VCH-702",
        "po_number": "PO-9102",
        "grn_number": "GR-5502",
        "invoice_number": "INV-44102",
        "vendor_id": "VEND-6101",
        "invoice_date": "2026-04-03",
        "po_amount": 4200.00,
        "grn_amount": 4200.00,
        "invoice_amount": 5120.00,
        "payment_status": "Paid",
    },
    {
        "voucher_id": "VCH-703",
        "po_number": "PO-9103",
        "grn_number": "GR-5503",
        "invoice_number": "INV-44103",
        "vendor_id": "VEND-6102",
        "invoice_date": "2026-04-06",
        "po_amount": 9800.00,
        "grn_amount": 0.00,
        "invoice_amount": 9800.00,
        "payment_status": "Paid",
    },
    {
        "voucher_id": "VCH-704",
        "po_number": "PO-9104",
        "grn_number": None,
        "invoice_number": "INV-44104",
        "vendor_id": "VEND-6102",
        "invoice_date": "2026-04-07",
        "po_amount": 6400.00,
        "grn_amount": None,
        "invoice_amount": 6400.00,
        "payment_status": "Paid",
    },
]
P2P_THREE_WAY_MATCH_EXCEPTIONS_ROWS += [
    {
        "voucher_id": vch,
        "po_number": po,
        "grn_number": grn,
        "invoice_number": inv,
        "vendor_id": vend,
        "invoice_date": f"2026-04-{int(vch.split('-')[1]) - 696:02d}",
        "po_amount": amount,
        "grn_amount": amount,
        "invoice_amount": amount,
        "payment_status": "Paid",
    }
    for vch, po, grn, inv, vend, amount in _P2P_CLEAN_SEED
]

# ---------------------------------------------------------------------------
# R3-21) voucher_sequence_gaps — C4b. 10 balanced vouchers numbered
#    VCH-2001..VCH-2012 for one entity/period with VCH-2004 and VCH-2009
#    MISSING (deleted/suppressed documents); everything else is clean
#    (weekday postings, distinct preparer/approver, balanced pairs).
# ---------------------------------------------------------------------------
_VOUCHER_GAP_NUMBERS = [2001, 2002, 2003, 2005, 2006, 2007, 2008, 2010, 2011, 2012]
VOUCHER_SEQUENCE_GAP_ROWS: list[dict[str, Any]] = []
for _n in _VOUCHER_GAP_NUMBERS:
    _amt = 1250.75 + (_n % 7) * 13.5
    for _gl, _d, _c in (("1010-CASH", _amt, 0.00), ("2010-AP", 0.00, _amt)):
        VOUCHER_SEQUENCE_GAP_ROWS.append(
            {
                "voucher_id": f"VCH-{_n}",
                "entity_id": "ENT-01",
                "fiscal_period": "2026-07",
                "posting_date": "2026-07-06",
                "gl_account": _gl,
                "debit": _d,
                "credit": _c,
                "created_by": "clerk_amos",
                "approved_by": "ctrl_reyes",
            }
        )

# ---------------------------------------------------------------------------
# R3-22) materiality_scaled_duplicate_payments — C5 SAB 99 severity scaling.
#    Two exact duplicate pairs (38,500 + 26,200 = 64,700 exposure) against a
#    materiality_threshold column of 50,000 => 129% of materiality => the
#    duplicate finding must escalate to CRITICAL (not the default warning).
# ---------------------------------------------------------------------------
_MATERIALITY_DUP_SEED: list[tuple[str, str, str, str, float, str]] = [
    ("INV-3341", "VEND-7201", "2026-05-04", 38500.00, "6500-MARKETING", "Halcyon Media Group"),
    ("INV-3341", "VEND-7201", "2026-05-19", 38500.00, "6500-MARKETING", "Halcyon Media Group"),
    ("INV-5577", "VEND-7202", "2026-05-06", 26200.00, "5150-FREIGHT", "Corvus Logistics"),
    ("INV-5577", "VEND-7202", "2026-05-21", 26200.00, "5150-FREIGHT", "Corvus Logistics"),
    ("INV-8821", "VEND-7203", "2026-05-07", 7418.25, "5100-REPAIRS", "Aster Facilities"),
    ("INV-8822", "VEND-7204", "2026-05-08", 15230.60, "6200-OFFICE", "Berkley Print Co"),
    ("INV-8823", "VEND-7205", "2026-05-11", 9840.75, "7000-UTILITIES", "Delmar Utilities"),
    ("INV-8824", "VEND-7206", "2026-05-12", 23750.40, "6200-LEGAL", "Foxglove Legal"),
    ("INV-8825", "VEND-7207", "2026-05-13", 6110.90, "6300-IT", "Granite IT Services"),
    ("INV-8826", "VEND-7208", "2026-05-14", 18902.55, "6700-CONSULTING", "Larkspur Consulting"),
]
MATERIALITY_SCALED_DUPLICATE_PAYMENTS_ROWS: list[dict[str, Any]] = [
    {
        "invoice_number": inv,
        "vendor_id": vid,
        "vendor_name": name,
        "invoice_date": dt,
        "invoice_amount": amount,
        "materiality_threshold": 50000.00,
        "gl_account": gl,
        "currency": "USD",
        "payment_status": "Paid",
    }
    for inv, vid, dt, amount, gl, name in _MATERIALITY_DUP_SEED
]

# ---------------------------------------------------------------------------
# R3-24) period_end_revenue_spike_cutoff — C5 cut-off test. 15 daily revenue
#    postings: 12 organic days (28k-42k) then a final-3-day surge (195k/178k/
#    235k = 59.4% of period revenue); the last day clears mean + 2 sigma.
# ---------------------------------------------------------------------------
_REVENUE_SPIKE_AMOUNTS = [
    31200.00, 28450.00, 39800.00, 35125.00, 42310.00, 29600.00, 33475.00,
    38990.00, 30550.00, 41720.00, 36280.00, 28990.00, 195000.00, 178000.00, 235000.00,
]
PERIOD_END_REVENUE_SPIKE_ROWS: list[dict[str, Any]] = [
    {
        "je_id": f"JE-60{_i + 1:02d}",
        "posting_date": f"2026-06-{_i + 1:02d}",
        "gl_account": "4000-REVENUE",
        "revenue": _amt,
        "entity_id": "ENT-US-01",
        "created_by": "rev_rec_bot",
        "approved_by": "ctrl_house",
        "entry_type": "AUTO_FEED",
    }
    for _i, _amt in enumerate(_REVENUE_SPIKE_AMOUNTS)
]

# ---------------------------------------------------------------------------
# Dataset catalog with expected ground truth per the SWARM_BRIEF schema.
# ---------------------------------------------------------------------------
ACCOUNTING_SWARM_DATASETS: list[dict[str, Any]] = [
    {
        "dataset_name": "enron_general_ledger",
        "modeled_after": "Enron bankruptcy-era General Ledger forensic extract (JE-level double-entry audit)",
        "expected_sub_domain": _GL,
        "flaw_injected": "double_entry_imbalance",
        "expected_detection": "unbalanced_debits_credits blocker gate fails; critical double-entry finding",
        "rows": ENRON_GENERAL_LEDGER_ROWS,
    },
    {
        "dataset_name": "city_of_chicago_payments",
        "modeled_after": "City of Chicago Payments open-data portal (municipal vendor disbursements)",
        "expected_sub_domain": _ARAP,
        "flaw_injected": "duplicate_invoice_numbers",
        "expected_detection": "duplicate invoice warning finding with $8,400 duplicate exposure",
        "rows": CITY_OF_CHICAGO_PAYMENTS_ROWS,
    },
    {
        "dataset_name": "corporate_double_entry_journal",
        "modeled_after": "Corporate ERP double-entry journal (Oracle/NetSuite GL_JE_LINES audit extract)",
        "expected_sub_domain": _GL,
        "flaw_injected": "unbalanced_journal_entry",
        "expected_detection": "voucher-level unbalance JE-3012 flagged by gate and critical finding",
        "rows": CORPORATE_DOUBLE_ENTRY_JOURNAL_ROWS,
    },
    {
        "dataset_name": "accounts_payable_aging",
        "modeled_after": "Classic ERP AP aging report with GL account mapping",
        "expected_sub_domain": _ARAP,
        "flaw_injected": "missing_account_codes",
        "expected_detection": "missing_gl_or_voucher_id blocker gate fails on null gl_account",
        "rows": ACCOUNTS_PAYABLE_AGING_ROWS,
    },
    {
        "dataset_name": "accounts_receivable_aging",
        "modeled_after": "ERP AR aging + CECL bad-debt reserve schedule with customer credit limits",
        "expected_sub_domain": _ARAP,
        "flaw_injected": "negative_receivables_and_credit_limit_breaches",
        "expected_detection": "negative AR balances and credit-limit breaches flagged in sub-ledger finding",
        "rows": ACCOUNTS_RECEIVABLE_AGING_ROWS,
    },
    {
        "dataset_name": "benford_forensic_journal_entries",
        "modeled_after": "Nigrini Benford's Law forensic journal entry testing population",
        "expected_sub_domain": _GL,
        "flaw_injected": "benford_first_digit_violation",
        "expected_detection": "Benford MAD finding fires with MAD >> 0.015 and sub-threshold splits",
        "rows": BENFORD_FORENSIC_JOURNAL_ENTRIES_ROWS,
    },
    {
        "dataset_name": "intercompany_eliminations",
        "modeled_after": "Multi-entity intercompany elimination schedule (consolidation close workbook)",
        "expected_sub_domain": _GL,
        "flaw_injected": "multicurrency_without_fx_rate",
        "expected_detection": "multi_currency_unnormalized warning gate fails (no fx_rate column)",
        "rows": INTERCOMPANY_ELIMINATIONS_ROWS,
    },
    {
        "dataset_name": "expense_report_audit",
        "modeled_after": "Corporate T&E expense claim audit (ACFE duplicate-claim taxonomy)",
        "expected_sub_domain": _GL,
        "flaw_injected": "duplicate_expense_claims_and_threshold_splitting",
        "expected_detection": "duplicate employee claim exposure + sub-threshold split count",
        "rows": EXPENSE_REPORT_AUDIT_ROWS,
    },
    {
        "dataset_name": "payroll_ledger_reconciliation",
        "modeled_after": "Payroll register to GL tie-out (ghost-employee disbursement audit)",
        "expected_sub_domain": _GL,
        "flaw_injected": "payroll_tie_out_mismatch",
        "expected_detection": "payroll tie-out finding flags the $1,000 gross-vs-net mismatch",
        "rows": PAYROLL_LEDGER_RECONCILIATION_ROWS,
    },
    {
        "dataset_name": "multicurrency_fx_transactions",
        "modeled_after": "Treasury multi-currency FX revaluation journal (period-end translation)",
        "expected_sub_domain": _GL,
        "flaw_injected": "fx_decimal_shift_outlier",
        "expected_detection": "FX rate integrity finding flags fx_rate=150 vs median 1.08",
        "rows": MULTICURRENCY_FX_TRANSACTIONS_ROWS,
    },
    {
        "dataset_name": "segregation_of_duties_violations",
        "modeled_after": "SOX 404 GRC journal-entry access dump (preparer/approver conflict testing)",
        "expected_sub_domain": _GL,
        "flaw_injected": "sod_self_approval",
        "expected_detection": "segregation_of_duties_violation blocker gate fails (self-approvals)",
        "rows": SEGREGATION_OF_DUTIES_VIOLATIONS_ROWS,
    },
    {
        "dataset_name": "supplier_invoice_duplicates",
        "modeled_after": "AP supplier invoice register with duplicate-payment recovery audit patterns",
        "expected_sub_domain": _ARAP,
        "flaw_injected": "exact_and_ocr_duplicate_invoices",
        "expected_detection": "2 duplicate clusters ($30,290 exposure) + credit-memo reversal separation",
        "rows": SUPPLIER_INVOICE_DUPLICATES_ROWS,
    },
    {
        "dataset_name": "month_end_close_checklist",
        "modeled_after": "Corporate month-end financial close checklist (task-level close tracking)",
        "expected_sub_domain": _FS,
        "flaw_injected": "period_cutoff_backdated_postings",
        "expected_detection": "backdated_or_future_posting_anomaly gate fails; 3 cross-period lags",
        "rows": MONTH_END_CLOSE_CHECKLIST_ROWS,
    },
    {
        "dataset_name": "sox_control_testing",
        "modeled_after": "SOX 404 ICFR control testing workpapers (GRC control test results)",
        "expected_sub_domain": _GL,
        "flaw_injected": "control_deficiencies",
        "expected_detection": "SOX control testing finding flags 4 deficient controls",
        "rows": SOX_CONTROL_TESTING_ROWS,
    },
    {
        "dataset_name": "monetary_unit_sampling_audit",
        "modeled_after": "AICPA Monetary Unit Sampling (MUS) audit sampling workpapers",
        "expected_sub_domain": _GL,
        "flaw_injected": "negative_book_value_in_sampling_population",
        "expected_detection": "sub-ledger integrity finding flags the negative recorded book value",
        "rows": MONETARY_UNIT_SAMPLING_AUDIT_ROWS,
    },
]

# ---------------------------------------------------------------------------
# Round 3 capability fixtures (research P1 items C1-C5): one flaw-injected
# dataset per new gate/finding, each with its own ground truth. The
# benford_first_two_digit_population fixture carries 108 rows because the
# Nigrini N>=100 reliability floor can only be crossed with a real
# population-size extract (2 JE lines per amount => 108 magnitudes).
# ---------------------------------------------------------------------------
ACCOUNTING_R3_CAPABILITY_DATASETS: list[dict[str, Any]] = [
    {
        "dataset_name": "ocr_fuzzy_duplicate_invoices",
        "modeled_after": "WA State Auditor AP layered duplicate-payment recovery audit (OCR-variant invoice register)",
        "expected_sub_domain": _ARAP,
        "flaw_injected": "ocr_variant_duplicate_with_amount_noise (INV-6612O vs INV-66120, 2.1% amount delta, 13 days apart)",
        "expected_detection": "fuzzy layer of the duplicate engine fires: 1 cluster, $14,538 exposure, ocr-variant pair evidence; amount-only and date-window negative controls stay unmatched",
        "rows": OCR_FUZZY_DUPLICATE_INVOICES_ROWS,
    },
    {
        "dataset_name": "benford_small_sample_guard",
        "modeled_after": "Nigrini/Drake MAD critical-value small-sample reliability extract",
        "expected_sub_domain": _GL,
        "flaw_injected": "benford_violation_below_reliability_floor (100% leading digit 9 at n=20)",
        "expected_detection": "digit-test guard: MAD 0.212 and F2D MAD both huge but severity stays insight, digit_tests_reliable=False, no suspicion triggers",
        "rows": BENFORD_SMALL_SAMPLE_GUARD_ROWS,
    },
    {
        "dataset_name": "benford_first_two_digit_population",
        "modeled_after": "Nigrini first-two-digit conformity population (full-period GL journal extract)",
        "expected_sub_domain": _GL,
        "flaw_injected": "benford_first_two_digit_violation (first-digit MAD 0.008 < 0.015 but F2D MAD 0.0195 > 0.0022 at n=108)",
        "expected_detection": "first_two_digit_mad>0.0022 is the ONLY suspicion trigger; severity warning; top spike bin 25",
        "rows": BENFORD_FIRST_TWO_DIGIT_POPULATION_ROWS,
    },
    {
        "dataset_name": "isa240_rare_account_je_cluster",
        "modeled_after": "ISA 240 para A44 / CAQ 16-query journal entry testing population",
        "expected_sub_domain": _GL,
        "flaw_injected": "rare_account_rare_user_weekend_backdated_round_selfapproved JE cluster (8990-SUSPENSE via consultant_zk)",
        "expected_detection": "composite JE risk ranking: rare accounts/users detected, suspicious vouchers score 135 (all six flags), ranked top-10",
        "rows": ISA240_RARE_ACCOUNT_JE_CLUSTER_ROWS,
    },
    {
        "dataset_name": "p2p_three_way_match_exceptions",
        "modeled_after": "SAP MM three-way match exception report (MIRO invoice vs PO vs goods receipt)",
        "expected_sub_domain": _ARAP,
        "flaw_injected": "three_way_match_exceptions (invoice 5,120 vs 4,200 PO = +21.9% over tolerance; zero/null goods receipts on 2 PO-backed invoices)",
        "expected_detection": "three-way match finding: 3 exceptions (1 price variance + 2 missing GR), $920 overbilling exposure",
        "rows": P2P_THREE_WAY_MATCH_EXCEPTIONS_ROWS,
    },
    {
        "dataset_name": "voucher_sequence_gaps",
        "modeled_after": "SAP FI BELNR document-number sequence completeness extract (CAQ JET query #2)",
        "expected_sub_domain": _GL,
        "flaw_injected": "voucher_sequence_gaps (VCH-2004 and VCH-2009 missing from a contiguous document-number run)",
        "expected_detection": "sequence-gap finding: 2 missing numbers within entity/period group, warning severity",
        "rows": VOUCHER_SEQUENCE_GAP_ROWS,
    },
    {
        "dataset_name": "materiality_scaled_duplicate_payments",
        "modeled_after": "SAB 99 / SAB 104 materiality-scaled AP duplicate exposure workpaper",
        "expected_sub_domain": _ARAP,
        "flaw_injected": "duplicate_payments_above_materiality ($64,700 duplicate exposure vs a 50,000 materiality_threshold column)",
        "expected_detection": "duplicate finding severity escalates to critical at 129% of materiality (SAB 99 ladder)",
        "rows": MATERIALITY_SCALED_DUPLICATE_PAYMENTS_ROWS,
    },
    {
        "dataset_name": "period_end_revenue_spike_cutoff",
        "modeled_after": "SEC SAB 99 period-end revenue cut-off spike extract (daily revenue JE register)",
        "expected_sub_domain": _GL,
        "flaw_injected": "period_end_revenue_spike (last 3 days carry 59.4% of period revenue; final day clears mean + 2 sigma)",
        "expected_detection": "period-end revenue spike finding: >=1 spike day beyond mean + 2 sigma, last-3-day share > 50%",
        "rows": PERIOD_END_REVENUE_SPIKE_ROWS,
    },
]


# ---------------------------------------------------------------------------
# Round 7 fixtures (r7-accounting): P1.5 population completeness & ERP
# extraction gates + P1.8 Benford hardening.
# ---------------------------------------------------------------------------

# 25) TB reconciliation happy path: balanced GL lines per (account, period)
#     with a matching trial_balance metadata input AND full extract
#     provenance metadata (all nine IPE questions answerable).
TB_RECONCILIATION_HAPPY_ROWS: list[dict[str, Any]] = [
    {
        "je_id": "JE-8101",
        "gl_account": "4000-REVENUE",
        "fiscal_period": "2026-03",
        "posting_date": "2026-03-31",
        "debit": 0.00,
        "credit": 12000.00,
        "currency": "USD",
        "created_by": "acct_clerk_jz",
        "approved_by": "controller_rd",
    },
    {
        "je_id": "JE-8101",
        "gl_account": "1010-CASH",
        "fiscal_period": "2026-03",
        "posting_date": "2026-03-31",
        "debit": 12000.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "acct_clerk_jz",
        "approved_by": "controller_rd",
    },
    {
        "je_id": "JE-8102",
        "gl_account": "5000-EXPENSE",
        "fiscal_period": "2026-03",
        "posting_date": "2026-03-31",
        "debit": 3000.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "acct_clerk_jz",
        "approved_by": "controller_rd",
    },
    {
        "je_id": "JE-8102",
        "gl_account": "1010-CASH",
        "fiscal_period": "2026-03",
        "posting_date": "2026-03-31",
        "debit": 0.00,
        "credit": 3000.00,
        "currency": "USD",
        "created_by": "acct_clerk_jz",
        "approved_by": "controller_rd",
    },
    {
        "je_id": "JE-8103",
        "gl_account": "4000-REVENUE",
        "fiscal_period": "2026-04",
        "posting_date": "2026-04-30",
        "debit": 0.00,
        "credit": 5000.00,
        "currency": "USD",
        "created_by": "acct_clerk_jz",
        "approved_by": "controller_rd",
    },
    {
        "je_id": "JE-8103",
        "gl_account": "1010-CASH",
        "fiscal_period": "2026-04",
        "posting_date": "2026-04-30",
        "debit": 5000.00,
        "credit": 0.00,
        "currency": "USD",
        "created_by": "acct_clerk_jz",
        "approved_by": "controller_rd",
    },
]

TB_RECONCILIATION_HAPPY_METADATA: dict[str, Any] = {
    "trial_balance": [
        {"account": "4000-REVENUE", "period": "2026-03", "balance": 12000.00},
        {"account": "1010-CASH", "period": "2026-03", "balance": -9000.00},
        {"account": "5000-EXPENSE", "period": "2026-03", "balance": -3000.00},
        {"account": "4000-REVENUE", "period": "2026-04", "balance": 5000.00},
        {"account": "1010-CASH", "period": "2026-04", "balance": -5000.00},
    ],
    "extraction_date": "2026-05-02",
    "extract_parameters": {
        "report": "FBL3N GL line items",
        "company_code": "1000",
        "ledger": "0L",
        "periods": ["2026-03", "2026-04"],
    },
    "source_system": "SAP ECC 6.0 (FBL3N)",
    "control_totals": {"row_count": 6, "debit_sum": 20000.00, "credit_sum": 20000.00},
    "generation_mode": "system_generated",
    "completeness_proof": "TB reconciliation",
    "accuracy_proof": "re-performed row counts and debit/credit sums",
    "manipulation_protection": "read-only extract, SHA-256 manifest",
    "closer_source": "BSEG line items (BKPF header join)",
    "report_logic": "FBL3N variant / company 1000 / ledger 0L / 2026-03..04",
    "scope": "company 1000, ledger 0L, periods 2026-03 to 2026-04",
    "system_controls": "ITGC-04 batch-job change management, SOX key control",
}

# 26) TB reconciliation mismatch: same lines, but the trial balance disagrees
#     on 1010-CASH (off by $500) and carries a suspense account (6900) that
#     has no lines at all. No provenance metadata -> "unproven extract".
TB_RECONCILIATION_MISMATCH_METADATA: dict[str, Any] = {
    "trial_balance": [
        {"account": "4000-REVENUE", "period": "2026-03", "balance": 12000.00},
        {"account": "1010-CASH", "period": "2026-03", "balance": -8500.00},
        {"account": "5000-EXPENSE", "period": "2026-03", "balance": -3000.00},
        {"account": "4000-REVENUE", "period": "2026-04", "balance": 5000.00},
        {"account": "1010-CASH", "period": "2026-04", "balance": -5000.00},
        {"account": "6900-SUSPENSE", "period": "2026-03", "balance": 250.00},
    ],
}

# 27) SAP unsigned-amount extract (BKPF/BSEG-style): DMBTR is all-positive and
#     SHKZG carries the side -> summing DMBTR raw = turnover, not balance.
SAP_UNSIGNED_AMOUNTS_ROWS: list[dict[str, Any]] = [
    {
        "BUKRS": "1000",
        "BELNR": "5100000001",
        "GJAHR": "2026",
        "BUZEI": "001",
        "HKONT": "191100",
        "DMBTR": 4200.00,
        "SHKZG": "S",
        "BUDAT": "20260310",
        "USNAM": "FI_CLERK_MM",
        "WAERS": "USD",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5100000001",
        "GJAHR": "2026",
        "BUZEI": "002",
        "HKONT": "400000",
        "DMBTR": 4200.00,
        "SHKZG": "H",
        "BUDAT": "20260310",
        "USNAM": "FI_CLERK_MM",
        "WAERS": "USD",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5100000002",
        "GJAHR": "2026",
        "BUZEI": "001",
        "HKONT": "600500",
        "DMBTR": 1800.00,
        "SHKZG": "S",
        "BUDAT": "20260311",
        "USNAM": "FI_CLERK_MM",
        "WAERS": "USD",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5100000002",
        "GJAHR": "2026",
        "BUZEI": "002",
        "HKONT": "600700",
        "DMBTR": 2400.00,
        "SHKZG": "S",
        "BUDAT": "20260311",
        "USNAM": "FI_CLERK_MM",
        "WAERS": "USD",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5100000002",
        "GJAHR": "2026",
        "BUZEI": "003",
        "HKONT": "400000",
        "DMBTR": 4200.00,
        "SHKZG": "H",
        "BUDAT": "20260311",
        "USNAM": "FI_CLERK_MM",
        "WAERS": "USD",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5100000003",
        "GJAHR": "2026",
        "BUZEI": "001",
        "HKONT": "191100",
        "DMBTR": 950.00,
        "SHKZG": "S",
        "BUDAT": "20260312",
        "USNAM": "FI_CLERK_MM",
        "WAERS": "USD",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5100000003",
        "GJAHR": "2026",
        "BUZEI": "002",
        "HKONT": "400000",
        "DMBTR": 950.00,
        "SHKZG": "H",
        "BUDAT": "20260312",
        "USNAM": "FI_CLERK_MM",
        "WAERS": "USD",
    },
]

# 28) SAP multi-ledger extract (ACDOCA-style): the same (BUKRS, GJAHR, BELNR,
#     BUZEI) key appears under both the leading (0L) and a parallel (2L)
#     ledger -> unfiltered aggregation double counts every amount.
SAP_MULTI_LEDGER_ROWS: list[dict[str, Any]] = [
    {
        "BUKRS": "1000",
        "BELNR": "5200000001",
        "GJAHR": "2026",
        "BUZEI": "001",
        "RLDNR": "0L",
        "HKONT": "191100",
        "DMBTR": 250.00,
        "SHKZG": "S",
        "BUDAT": "20260310",
        "USNAM": "FI_CLERK_MM",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5200000001",
        "GJAHR": "2026",
        "BUZEI": "002",
        "RLDNR": "0L",
        "HKONT": "400000",
        "DMBTR": 250.00,
        "SHKZG": "H",
        "BUDAT": "20260310",
        "USNAM": "FI_CLERK_MM",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5200000001",
        "GJAHR": "2026",
        "BUZEI": "001",
        "RLDNR": "2L",
        "HKONT": "191100",
        "DMBTR": 250.00,
        "SHKZG": "S",
        "BUDAT": "20260310",
        "USNAM": "FI_CLERK_MM",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5200000001",
        "GJAHR": "2026",
        "BUZEI": "002",
        "RLDNR": "2L",
        "HKONT": "400000",
        "DMBTR": 250.00,
        "SHKZG": "H",
        "BUDAT": "20260310",
        "USNAM": "FI_CLERK_MM",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5200000002",
        "GJAHR": "2026",
        "BUZEI": "001",
        "RLDNR": "0L",
        "HKONT": "600500",
        "DMBTR": 180.00,
        "SHKZG": "S",
        "BUDAT": "20260311",
        "USNAM": "FI_CLERK_MM",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5200000002",
        "GJAHR": "2026",
        "BUZEI": "002",
        "RLDNR": "0L",
        "HKONT": "400000",
        "DMBTR": 180.00,
        "SHKZG": "H",
        "BUDAT": "20260311",
        "USNAM": "FI_CLERK_MM",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5200000002",
        "GJAHR": "2026",
        "BUZEI": "001",
        "RLDNR": "2L",
        "HKONT": "600500",
        "DMBTR": 180.00,
        "SHKZG": "S",
        "BUDAT": "20260311",
        "USNAM": "FI_CLERK_MM",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5200000002",
        "GJAHR": "2026",
        "BUZEI": "002",
        "RLDNR": "2L",
        "HKONT": "400000",
        "DMBTR": 180.00,
        "SHKZG": "H",
        "BUDAT": "20260311",
        "USNAM": "FI_CLERK_MM",
    },
]

# 29) SAP 2-field join fan-out: BELNR 5300000001 legitimately repeats across
#     fiscal years 2025 and 2026 (BELNR is only unique within BUKRS+GJAHR) —
#     joining headers to lines on the document number alone multiplies rows.
SAP_TWO_FIELD_JOIN_ROWS: list[dict[str, Any]] = [
    {
        "BUKRS": "1000",
        "BELNR": "5300000001",
        "GJAHR": "2025",
        "BUZEI": "001",
        "HKONT": "191100",
        "debit_amount": 3000.00,
        "credit_amount": 0.00,
        "posting_date": "2025-03-10",
        "created_by": "fi_clerk_ab",
        "approved_by": "controller_cd",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5300000001",
        "GJAHR": "2025",
        "BUZEI": "002",
        "HKONT": "400000",
        "debit_amount": 0.00,
        "credit_amount": 3000.00,
        "posting_date": "2025-03-10",
        "created_by": "fi_clerk_ab",
        "approved_by": "controller_cd",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5300000001",
        "GJAHR": "2026",
        "BUZEI": "001",
        "HKONT": "191100",
        "debit_amount": 2200.00,
        "credit_amount": 0.00,
        "posting_date": "2026-03-10",
        "created_by": "fi_clerk_ab",
        "approved_by": "controller_cd",
    },
    {
        "BUKRS": "1000",
        "BELNR": "5300000001",
        "GJAHR": "2026",
        "BUZEI": "002",
        "HKONT": "400000",
        "debit_amount": 0.00,
        "credit_amount": 2200.00,
        "posting_date": "2026-03-10",
        "created_by": "fi_clerk_ab",
        "approved_by": "controller_cd",
    },
]


def _benford_two_digit_floor_rows() -> list[dict[str, Any]]:
    """5,400-row population whose FIRST-digit shares follow Benford exactly
    (MAD ~ 0.0001 < 0.015) while every amount's first TWO digits are d5 —
    the first-two-digit MAD explodes (> 0.0022). At n=5,400 the two-digit
    trigger is eligible (Nigrini JoA 2022 floor is 5,000) and fires; the
    two tests disagree, proving both must always be computed."""
    rows: list[dict[str, Any]] = []
    variants = (0.00, 10.05, 20.10, 30.15, 40.35, 50.50, 60.60, 70.70, 80.80, 90.90)
    counts = {1: 1627, 2: 950, 3: 675, 4: 524, 5: 427, 6: 362, 7: 313, 8: 276, 9: 246}
    idx = 0
    for digit, count in counts.items():
        for k in range(count):
            amount = digit * 1000 + 500 + variants[k % 10]
            rows.append(
                {
                    "je_id": f"JE-{idx + 1:06d}",
                    "gl_account": "6000-EXPENSE",
                    "amount": round(amount, 2),
                    "posting_date": f"2026-{(idx % 3) + 1:02d}-{(idx % 27) + 1:02d}",
                }
            )
            idx += 1
    return rows


BENFORD_TWO_DIGIT_FLOOR_ROWS: list[dict[str, Any]] = _benford_two_digit_floor_rows()


def _benford_first_digit_floor_rows() -> list[dict[str, Any]]:
    """1,800-row population where 100% of amounts lead with digit 9 (first-digit
    MAD ~ 0.21 >> 0.015): n=1,800 clears the 1,700 first-digit floor so the
    first-digit trigger fires, while the first-two-digit trigger (floor 5,000)
    stays suppressed with an explicit floor message."""
    rows: list[dict[str, Any]] = []
    variants = (
        91234.50, 92345.75, 93456.25, 94567.10, 95678.35,
        96789.60, 97890.85, 98901.15, 99012.40, 90123.20,
    )
    for idx in range(1800):
        rows.append(
            {
                "je_id": f"JE-{idx + 1:06d}",
                "gl_account": "6000-EXPENSE",
                "amount": variants[idx % 10],
                "posting_date": f"2026-{(idx % 3) + 1:02d}-{(idx % 27) + 1:02d}",
            }
        )
    return rows


BENFORD_FIRST_DIGIT_FLOOR_ROWS: list[dict[str, Any]] = _benford_first_digit_floor_rows()

# 32) ID/date/rate-only schema: no monetary amount column exists, so the
#     digit tests must be REFUSED with reasons, not run on account numbers.
BENFORD_ID_ONLY_SCHEMA_ROWS: list[dict[str, Any]] = [
    {
        "je_id": f"JE-{i:04d}",
        "account_number": 6000 + (i % 4) * 100,
        "posting_date": f"2026-03-{(i % 20) + 1:02d}",
        "fx_rate": round(1.08 + (i % 5) * 0.005, 4),
        "fiscal_year": 2026,
    }
    for i in range(1, 13)
]

ACCOUNTING_R7_COMPLETENESS_DATASETS: list[dict[str, Any]] = [
    {
        "dataset_name": "tb_reconciliation_happy",
        "modeled_after": "Corporate GL journal extract with trial-balance reconciliation and full IPE provenance",
        "expected_sub_domain": _GL,
        "flaw_injected": "none (positive control: lines reconcile to the trial-balance movement per account-period)",
        "expected_detection": "acct_finding_tb_reconciliation info (reconciled, 5 account-periods, movement_direct) + acct_finding_extract_provenance info (9/9 IPE answered)",
        "rows": TB_RECONCILIATION_HAPPY_ROWS,
    },
    {
        "dataset_name": "tb_reconciliation_mismatch",
        "modeled_after": "Corporate GL journal extract whose trial balance disagrees (classic PCAOB completeness deficiency)",
        "expected_sub_domain": _GL,
        "flaw_injected": "tb_mismatch (1010-CASH off by $500; 6900-SUSPENSE on the TB with no journal lines; no provenance metadata)",
        "expected_detection": "acct_finding_tb_reconciliation warning with per-account diffs + acct_finding_extract_provenance warning ('unproven extract')",
        "rows": TB_RECONCILIATION_HAPPY_ROWS,
    },
    {
        "dataset_name": "sap_unsigned_amounts",
        "modeled_after": "SAP BSEG extract with unsigned DMBTR and SHKZG debit/credit indicator",
        "expected_sub_domain": _GL,
        "flaw_injected": "unsigned_amounts_with_dc_flag (all-positive DMBTR + SHKZG — raw sum = turnover, not balance)",
        "expected_detection": "acct_finding_erp_sign_convention warning ('unsigned amounts + debit/credit flag', SAP DMBTR/WRBTR pattern)",
        "rows": SAP_UNSIGNED_AMOUNTS_ROWS,
    },
    {
        "dataset_name": "sap_multi_ledger_duplicates",
        "modeled_after": "SAP ACDOCA universal journal extract with parallel ledgers (RLDNR 0L and 2L)",
        "expected_sub_domain": _GL,
        "flaw_injected": "parallel_ledger_double_counting (same BUKRS+GJAHR+BELNR+BUZEI key under two ledgers)",
        "expected_detection": "acct_finding_multi_ledger_duplicates warning ('parallel-ledger double counting — filter RLDNR', 4 duplicate keys)",
        "rows": SAP_MULTI_LEDGER_ROWS,
    },
    {
        "dataset_name": "sap_two_field_join_fanout",
        "modeled_after": "SAP BKPF/BSEG extract where BELNR repeats across fiscal years",
        "expected_sub_domain": _GL,
        "flaw_injected": "two_field_join_fanout (company+document repeats across GJAHR 2025 and 2026)",
        "expected_detection": "acct_finding_header_line_reconciliation warning (2-field join signature; BELNR unique only within BUKRS+GJAHR)",
        "rows": SAP_TWO_FIELD_JOIN_ROWS,
    },
    {
        "dataset_name": "benford_two_digit_floor_population",
        "modeled_after": "Nigrini first-two-digit conformity population large enough for the 5,000-record floor",
        "expected_sub_domain": _GL,
        "flaw_injected": "benford_first_two_digit_violation_at_scale (first-digit conforms, MAD ~ 0.0001; every amount starts d5, F2D MAD >> 0.0022 at n=5,400)",
        "expected_detection": "first_two_digit_mad>0.0022 fires at n>=5,000; both-digit disagreement surfaced; ranked spike table carries exact repeated amounts; near-limit cluster pre-note",
        "rows": BENFORD_TWO_DIGIT_FLOOR_ROWS,
    },
    {
        "dataset_name": "benford_first_digit_floor_population",
        "modeled_after": "Nigrini first-digit nonconformity population between the two digit-test floors",
        "expected_sub_domain": _GL,
        "flaw_injected": "benford_first_digit_violation (100% leading 9 at n=1,800 — clears the 1,700 first-digit floor; two-digit trigger still floor-suppressed)",
        "expected_detection": "first_digit_mad>0.015 fires; first_two_digit MAD reported-only with an explicit 5,000 floor message",
        "rows": BENFORD_FIRST_DIGIT_FLOOR_ROWS,
    },
]


def _orchestrate(
    name: str,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
):
    orchestrator = HarnessOrchestrator()
    return orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=name, rows=rows, metadata=metadata)
    )


def _gate_map(payload) -> dict[str, Any]:
    return {g.gate_id: g for g in payload.gate_results}


def _finding_map(payload) -> dict[str, Any]:
    return {f.finding_id: f for f in payload.real_data_findings}


def _critical_matched(payload) -> set[str]:
    return {c for fg in payload.what_is_critical for c in fg.matched_columns}


def _ignore_matched(payload) -> set[str]:
    return {c for fg in payload.what_to_ignore for c in fg.matched_columns}


def _assert_routing(
    name: str,
    rows: list[dict[str, Any]],
    expected_sub_domain: str,
    min_affinity: float,
    metadata: dict[str, Any] | None = None,
):
    """Shared end-to-end routing, affinity, and payload-shape assertions."""
    resp = _orchestrate(name, rows, metadata=metadata)
    assert resp.routing_decision.primary_industry == IndustryType.ACCOUNTING
    assert resp.primary_harness.industry == IndustryType.ACCOUNTING
    assert resp.primary_harness.sub_domain == expected_sub_domain
    scores = resp.routing_decision.scores
    assert scores.get("accounting", 0.0) >= max(
        (v for k, v in scores.items() if k != "accounting"), default=0.0
    )
    harness = AccountingHarness()
    profile = profile_tabular_data(name, rows)
    assert harness.detect_affinity(profile) >= min_affinity
    payload = resp.primary_harness
    assert len(payload.real_data_findings) >= 2
    assert len(payload.analysis_angles) == 6
    assert len(payload.quality_gates) == 9
    assert len(payload.gate_results) == 9
    assert {g.gate_id for g in payload.quality_gates} == {
        g.gate_id for g in payload.gate_results
    }
    assert len(payload.step_by_step_workflow) >= 5
    assert "AI Agent Data Analysis Harness Directive: ACCOUNTING" in payload.system_prompt_directive
    return resp, payload


# ---------------------------------------------------------------------------
# Catalog completeness
# ---------------------------------------------------------------------------
def test_swarm_accounting_catalog_completeness() -> None:
    """All 15 datasets are distinct, dimensioned per the brief, and ground-truthed."""
    assert len(ACCOUNTING_SWARM_DATASETS) == 15
    names = [d["dataset_name"] for d in ACCOUNTING_SWARM_DATASETS]
    assert len(set(names)) == 15
    for spec in ACCOUNTING_SWARM_DATASETS:
        rows = spec["rows"]
        assert 8 <= len(rows) <= 20, spec["dataset_name"]
        cols = {c for r in rows for c in r}
        assert 8 <= len(cols) <= 14, spec["dataset_name"]
        assert len({tuple(sorted(r.keys())) for r in rows}) == 1, spec["dataset_name"]
        assert spec["expected_sub_domain"] in ACCOUNTING_SUB_DOMAINS
        assert spec["flaw_injected"]
        assert spec["expected_detection"]
    # Distinct flaw types across the suite (rotation requirement).
    assert len({d["flaw_injected"] for d in ACCOUNTING_SWARM_DATASETS}) >= 13
    # All three sub-domains covered.
    assert len({d["expected_sub_domain"] for d in ACCOUNTING_SWARM_DATASETS}) == 3


# ---------------------------------------------------------------------------
# Round 3 capability catalog completeness (C1-C5 fixtures)
# ---------------------------------------------------------------------------
def test_swarm_accounting_r3_capability_catalog_completeness() -> None:
    """All 8 round-3 capability fixtures are distinct, ground-truthed, and wired to a C-item."""
    assert len(ACCOUNTING_R3_CAPABILITY_DATASETS) == 8
    names = [d["dataset_name"] for d in ACCOUNTING_R3_CAPABILITY_DATASETS]
    assert len(set(names)) == 8
    assert not set(names) & {d["dataset_name"] for d in ACCOUNTING_SWARM_DATASETS}
    for spec in ACCOUNTING_R3_CAPABILITY_DATASETS:
        rows = spec["rows"]
        # The Nigrini N>=100 floor forces one population-size fixture (108 rows);
        # every other round-3 fixture stays inside the 8-20 row brief band.
        assert 8 <= len(rows) <= 120, spec["dataset_name"]
        cols = {c for r in rows for c in r}
        assert 8 <= len(cols) <= 14, spec["dataset_name"]
        assert len({tuple(sorted(r.keys())) for r in rows}) == 1, spec["dataset_name"]
        assert spec["expected_sub_domain"] in ACCOUNTING_SUB_DOMAINS
        assert spec["flaw_injected"]
        assert spec["expected_detection"]
    # Every research P1 item (C1-C5) has at least one fixture.
    flaw_text = " ".join(d["flaw_injected"] for d in ACCOUNTING_R3_CAPABILITY_DATASETS).lower()
    for token in ("ocr_variant", "benford", "rare_account", "three_way", "sequence", "materiality", "spike"):
        assert token in flaw_text
    # Both GL and AR/AP sub-domains exercised by the new capabilities.
    assert len({d["expected_sub_domain"] for d in ACCOUNTING_R3_CAPABILITY_DATASETS}) == 2


# ---------------------------------------------------------------------------
# 1) Enron GL: double-entry imbalance
# ---------------------------------------------------------------------------
def test_01_enron_general_ledger_double_entry_imbalance() -> None:
    resp, payload = _assert_routing(
        "enron_general_ledger", ENRON_GENERAL_LEDGER_ROWS, _GL, min_affinity=0.85
    )
    gates = _gate_map(payload)
    bal = gates["unbalanced_debits_credits"]
    assert bal.passed is False
    assert bal.severity == "blocker"
    assert "imbalance=22,500.00" in bal.details
    assert "JE-2001-4473" in bal.details
    fnd = _finding_map(payload)["acct_finding_double_entry_tie_out"]
    assert fnd.severity == "critical"
    assert fnd.metric_value["total_debit"] == pytest.approx(1376570.50)
    assert fnd.metric_value["total_credit"] == pytest.approx(1354070.50)
    assert fnd.metric_value["net_imbalance"] == pytest.approx(22500.00)
    assert "JE-2001-4473" in fnd.metric_value["unbalanced_vouchers"]
    # Balanced controls elsewhere: SoD clean and ERP noise columns ignored.
    assert gates["segregation_of_duties_violation"].passed is True
    assert {"print_timestamp", "row_id"} <= _ignore_matched(payload)
    assert {"debit", "credit", "je_id", "gl_account", "posting_date"} <= _critical_matched(payload)
    # Enron-era SPE routing still routes with high confidence.
    assert resp.routing_decision.confidence >= 0.45


# ---------------------------------------------------------------------------
# 2) City of Chicago Payments: duplicate invoice numbers
# ---------------------------------------------------------------------------
def test_02_city_of_chicago_payments_duplicate_invoices() -> None:
    resp, payload = _assert_routing(
        "city_of_chicago_payments", CITY_OF_CHICAGO_PAYMENTS_ROWS, _ARAP, min_affinity=0.75
    )
    dup = _finding_map(payload)["acct_finding_duplicate_invoices_and_reversals"]
    assert dup.severity == "warning"
    assert dup.metric_value["duplicate_cluster_count"] == 1
    assert dup.metric_value["duplicate_exposure_amount"] == pytest.approx(8400.00)
    assert any("INV-7741" in cluster for cluster in dup.metric_value["duplicate_clusters"])
    # Municipal disbursement hygiene: identifiers complete, single currency.
    gates = _gate_map(payload)
    assert gates["missing_gl_or_voucher_id"].passed is True
    # Promoted gate (round 3b): the duplicate-payment control gate fails on the INV-7741 double payment.
    dup_gate = gates["duplicate_invoice_or_payment"]
    assert dup_gate.passed is False
    assert dup_gate.severity == "warning"
    assert dup_gate.evidence["duplicate_cluster_count"] == 1
    assert dup_gate.evidence["duplicate_exposure_amount"] == pytest.approx(8400.00)
    assert {"invoice_amount", "invoice_number"} <= _critical_matched(payload)
    assert "report_run_date" in _ignore_matched(payload)
    # AR/AP angles are prioritized for a payments dataset.
    top_angle_ids = {a.angle_id for a in payload.analysis_angles[:3]}
    assert "duplicate_invoice_and_vendor_anomaly" in top_angle_ids


# ---------------------------------------------------------------------------
# 3) Corporate double-entry journal: unbalanced journal entry
# ---------------------------------------------------------------------------
def test_03_corporate_double_entry_journal_unbalanced_voucher() -> None:
    resp, payload = _assert_routing(
        "corporate_double_entry_journal", CORPORATE_DOUBLE_ENTRY_JOURNAL_ROWS, _GL, min_affinity=0.85
    )
    gates = _gate_map(payload)
    bal = gates["unbalanced_debits_credits"]
    assert bal.passed is False
    assert "imbalance=4,600.00" in bal.details
    assert "JE-3012" in bal.details
    assert "journal_entry_id" in bal.affected_columns
    fnd = _finding_map(payload)["acct_finding_double_entry_tie_out"]
    assert fnd.severity == "critical"
    assert fnd.metric_value["net_imbalance"] == pytest.approx(4600.00)
    assert fnd.metric_value["unbalanced_vouchers"] == ["JE-3012"]
    assert fnd.metric_value["unbalanced_voucher_count"] == 1
    # SoD control is clean; the flaw is purely the truncated split line.
    assert gates["segregation_of_duties_violation"].passed is True


# ---------------------------------------------------------------------------
# 4) AP aging: missing account codes
# ---------------------------------------------------------------------------
def test_04_accounts_payable_aging_missing_gl_accounts() -> None:
    resp, payload = _assert_routing(
        "accounts_payable_aging", ACCOUNTS_PAYABLE_AGING_ROWS, _ARAP, min_affinity=0.70
    )
    gates = _gate_map(payload)
    missing = gates["missing_gl_or_voucher_id"]
    assert missing.passed is False
    assert missing.severity == "blocker"
    assert "gl_account" in missing.affected_columns
    profile = profile_tabular_data("accounts_payable_aging", ACCOUNTS_PAYABLE_AGING_ROWS)
    assert profile.get_column("gl_account").null_ratio == pytest.approx(0.25)
    # Aging hygiene findings still computed for the populated sub-ledger.
    assert len(payload.real_data_findings) >= 2
    assert {"vendor_id", "invoice_number", "payable_balance"} <= _critical_matched(payload)


# ---------------------------------------------------------------------------
# 5) AR aging: negative receivables + credit limits exceeded
# ---------------------------------------------------------------------------
def test_05_accounts_receivable_aging_negative_and_credit_breaches() -> None:
    resp, payload = _assert_routing(
        "accounts_receivable_aging", ACCOUNTS_RECEIVABLE_AGING_ROWS, _ARAP, min_affinity=0.70
    )
    sub = _finding_map(payload)["acct_finding_subledger_reconciliation_and_accruals"]
    assert sub.severity == "warning"
    assert sub.metric_value["negative_balance_count"] == 2
    assert any("open_ar_balance" in r and "-1,250.00" in r for r in sub.metric_value["negative_balance_rows"])
    assert any("-3,400.00" in r for r in sub.metric_value["negative_balance_rows"])
    assert sub.metric_value["credit_limit_breach_count"] == 3
    assert any("58,000.00" in r for r in sub.metric_value["credit_limit_breach_rows"])
    assert sub.metric_value["anomaly_flag_count"] >= 2
    assert {"open_ar_balance", "credit_limit"} <= _critical_matched(payload)


# ---------------------------------------------------------------------------
# 6) Benford forensic journal entries: first-digit violations
# ---------------------------------------------------------------------------
def test_06_benford_forensic_journal_entries_digit_violation() -> None:
    resp, payload = _assert_routing(
        "benford_forensic_journal_entries", BENFORD_FORENSIC_JOURNAL_ENTRIES_ROWS, _GL, min_affinity=0.85
    )
    bf = _finding_map(payload)["acct_finding_benford_and_thresholds"]
    assert bf.severity == "warning"
    assert bf.metric_value["benford_mad"] > 0.15
    assert bf.metric_value["benford_chi_square"] > 15.51
    assert bf.metric_value["sub_threshold_split_count"] == 12
    assert bf.metric_value["leading_digit_distribution"][9] == pytest.approx(0.75)
    assert bf.metric_value["sample_size"] == 16
    # The fabricated entries still balance: control failure is forensic, not arithmetic.
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True
    assert gates["segregation_of_duties_violation"].passed is True


# ---------------------------------------------------------------------------
# 7) Intercompany eliminations: multi-currency without FX
# ---------------------------------------------------------------------------
def test_07_intercompany_eliminations_multicurrency_without_fx() -> None:
    resp, payload = _assert_routing(
        "intercompany_eliminations", INTERCOMPANY_ELIMINATIONS_ROWS, _GL, min_affinity=0.85
    )
    gates = _gate_map(payload)
    fx = gates["multi_currency_unnormalized"]
    assert fx.passed is False
    assert fx.severity == "warning"
    assert "currency" in fx.affected_columns
    assert "EUR" in fx.details and "JPY" in fx.details
    assert "without" in fx.details
    # Eliminations themselves balance; the flaw is purely missing FX translation.
    assert gates["unbalanced_debits_credits"].passed is True
    assert gates["segregation_of_duties_violation"].passed is True


# ---------------------------------------------------------------------------
# 8) Expense report audit: duplicate claims + threshold splitting
# ---------------------------------------------------------------------------
def test_08_expense_report_audit_duplicate_claims() -> None:
    resp, payload = _assert_routing(
        "expense_report_audit", EXPENSE_REPORT_AUDIT_ROWS, _GL, min_affinity=0.70
    )
    dup = _finding_map(payload)["acct_finding_duplicate_invoices_and_reversals"]
    assert dup.severity == "warning"
    assert dup.metric_value["duplicate_cluster_count"] == 1
    assert dup.metric_value["duplicate_exposure_amount"] == pytest.approx(4850.00)
    assert any("EXP-2201" in c and "EXP-2208" in c for c in dup.metric_value["duplicate_clusters"])
    assert "employee_id" in dup.affected_columns
    bf = _finding_map(payload)["acct_finding_benford_and_thresholds"]
    assert bf.metric_value["sub_threshold_split_count"] == 4
    assert bf.severity == "warning"
    # SoD clean: claims are self-submitted but manager-approved.
    gates = _gate_map(payload)
    assert gates["segregation_of_duties_violation"].passed is True


# ---------------------------------------------------------------------------
# 9) Payroll ledger reconciliation: tie-out mismatch
# ---------------------------------------------------------------------------
def test_09_payroll_ledger_reconciliation_tie_out() -> None:
    resp, payload = _assert_routing(
        "payroll_ledger_reconciliation", PAYROLL_LEDGER_RECONCILIATION_ROWS, _GL, min_affinity=0.90
    )
    gates = _gate_map(payload)
    bal = gates["unbalanced_debits_credits"]
    assert bal.passed is False
    assert "imbalance=1,000.00" in bal.details
    assert "PR-VCH-3304" in bal.details
    pr = _finding_map(payload)["acct_finding_payroll_tie_out"]
    assert pr.severity == "warning"
    assert pr.metric_value["mismatch_count"] == 1
    assert "row 3" in pr.metric_value["mismatch_rows"][0]
    assert "delta=1,000.00" in pr.metric_value["mismatch_rows"][0]
    assert "gross_pay_debit" in pr.affected_columns


# ---------------------------------------------------------------------------
# 10) Multicurrency FX transactions: FX decimal-shift outlier
# ---------------------------------------------------------------------------
def test_10_multicurrency_fx_transactions_fx_outlier() -> None:
    resp, payload = _assert_routing(
        "multicurrency_fx_transactions", MULTICURRENCY_FX_TRANSACTIONS_ROWS, _GL, min_affinity=0.85
    )
    fx = _finding_map(payload)["acct_finding_fx_rate_integrity"]
    assert fx.severity == "warning"
    assert fx.metric_value["fx_outlier_count"] == 2
    assert any("EUR" in r and "fx_rate=150.0" in r for r in fx.metric_value["fx_outlier_rows"])
    # FX column present => the multicurrency normalization gate passes; the
    # decimal-shift outlier is caught by the deeper forensic scan instead.
    gates = _gate_map(payload)
    assert gates["multi_currency_unnormalized"].passed is True
    assert gates["unbalanced_debits_credits"].passed is True


# ---------------------------------------------------------------------------
# 11) Segregation of duties violations: self-approvals
# ---------------------------------------------------------------------------
def test_11_segregation_of_duties_violations_self_approval() -> None:
    resp, payload = _assert_routing(
        "segregation_of_duties_violations", SEGREGATION_OF_DUTIES_VIOLATIONS_ROWS, _GL, min_affinity=0.90
    )
    gates = _gate_map(payload)
    sod = gates["segregation_of_duties_violation"]
    assert sod.passed is False
    assert sod.severity == "blocker"
    assert "controller_jreese" in sod.details
    assert "ap_manager_mlee" in sod.details
    ctrl = _finding_map(payload)["acct_finding_sod_weekend_and_backdating"]
    assert ctrl.severity == "critical"
    assert ctrl.metric_value["sod_violation_count"] == 4
    # The self-approved journal entries are at least arithmetically balanced.
    assert gates["unbalanced_debits_credits"].passed is True


# ---------------------------------------------------------------------------
# 12) Supplier invoice duplicates: exact + OCR duplicates vs credit memo
# ---------------------------------------------------------------------------
def test_12_supplier_invoice_duplicates_and_reversals() -> None:
    resp, payload = _assert_routing(
        "supplier_invoice_duplicates", SUPPLIER_INVOICE_DUPLICATES_ROWS, _ARAP, min_affinity=0.75
    )
    dup = _finding_map(payload)["acct_finding_duplicate_invoices_and_reversals"]
    assert dup.severity == "warning"
    assert dup.metric_value["duplicate_cluster_count"] == 2
    assert dup.metric_value["duplicate_exposure_amount"] == pytest.approx(30290.00)
    clusters_text = " ".join(dup.metric_value["duplicate_clusters"])
    assert "INV-88341" in clusters_text
    assert "INV-9012O" in clusters_text and "INV-90120" in clusters_text
    assert dup.metric_value["credit_memo_reversal_count"] == 1
    gates = _gate_map(payload)
    assert gates["missing_gl_or_voucher_id"].passed is True
    # Promoted gate (round 3b): duplicate-payment gate fails with the credit-memo
    # separation carried into the gate evidence.
    dup_gate = gates["duplicate_invoice_or_payment"]
    assert dup_gate.passed is False
    assert dup_gate.evidence["duplicate_cluster_count"] == 2
    assert dup_gate.evidence["duplicate_exposure_amount"] == pytest.approx(30290.00)
    assert dup_gate.evidence["credit_memo_reversal_count"] == 1


# ---------------------------------------------------------------------------
# 13) Month-end close checklist: period cut-off errors
# ---------------------------------------------------------------------------
def test_13_month_end_close_checklist_cutoff_errors() -> None:
    resp, payload = _assert_routing(
        "month_end_close_checklist", MONTH_END_CLOSE_CHECKLIST_ROWS, _FS, min_affinity=0.85
    )
    gates = _gate_map(payload)
    cutoff = gates["backdated_or_future_posting_anomaly"]
    assert cutoff.passed is False
    assert cutoff.severity == "warning"
    assert "lag=28d" in cutoff.details
    assert "lag=31d" in cutoff.details
    assert "lag=24d" in cutoff.details
    ctrl = _finding_map(payload)["acct_finding_sod_weekend_and_backdating"]
    assert ctrl.metric_value["backdated_cutoff_count"] == 3
    assert ctrl.metric_value["weekend_posting_count"] == 0
    # Financial statement angles are prioritized for a close checklist.
    top_angle_ids = {a.angle_id for a in payload.analysis_angles[:2]}
    assert "accrual_to_cash_quality_and_cutoff" in top_angle_ids
    assert {"posting_date", "effective_date", "trial_balance_tieout"} <= _critical_matched(payload)


# ---------------------------------------------------------------------------
# 14) SOX control testing: control deficiencies
# ---------------------------------------------------------------------------
def test_14_sox_control_testing_deficiencies() -> None:
    resp, payload = _assert_routing(
        "sox_control_testing", SOX_CONTROL_TESTING_ROWS, _GL, min_affinity=0.70
    )
    sox = _finding_map(payload)["acct_finding_sox_control_testing"]
    assert sox.severity == "warning"
    assert sox.metric_value["control_deficiency_count"] == 4
    deficient_text = " ".join(sox.metric_value["deficient_rows"])
    assert "control_result=fail" in deficient_text
    assert "control_result=exception" in deficient_text
    assert "exceptions_count=5" in deficient_text
    # Workpaper hygiene: preparer/reviewer SoD clean and GL mapping complete.
    gates = _gate_map(payload)
    assert gates["segregation_of_duties_violation"].passed is True
    assert gates["missing_gl_or_voucher_id"].passed is True


# ---------------------------------------------------------------------------
# 15) Monetary unit sampling: negative book value in population
# ---------------------------------------------------------------------------
def test_15_monetary_unit_sampling_audit_negative_book_value() -> None:
    resp, payload = _assert_routing(
        "monetary_unit_sampling_audit", MONETARY_UNIT_SAMPLING_AUDIT_ROWS, _GL, min_affinity=0.85
    )
    sub = _finding_map(payload)["acct_finding_subledger_reconciliation_and_accruals"]
    assert sub.severity == "warning"
    assert sub.metric_value["negative_balance_count"] == 1
    assert any("recorded_book_value=-3,750.00" in r for r in sub.metric_value["negative_balance_rows"])
    assert "recorded_book_value" in sub.affected_columns
    # MUS workpapers carry complete GL mapping and identifiers.
    gates = _gate_map(payload)
    assert gates["missing_gl_or_voucher_id"].passed is True
    assert {"recorded_book_value", "sampling_interval", "gl_account"} <= _critical_matched(payload)


# ===========================================================================
# Round 3 capability tests (research P1 items C1-C5)
# ===========================================================================


# ---------------------------------------------------------------------------
# 16) C1: layered fuzzy duplicate-payment engine (OCR variant + amount noise)
# ---------------------------------------------------------------------------
def test_16_ocr_fuzzy_duplicate_invoices_fuzzy_layer_fires() -> None:
    resp, payload = _assert_routing(
        "ocr_fuzzy_duplicate_invoices", OCR_FUZZY_DUPLICATE_INVOICES_ROWS, _ARAP, min_affinity=0.75
    )
    dup = _finding_map(payload)["acct_finding_duplicate_invoices_and_reversals"]
    assert dup.severity == "warning"
    mv = dup.metric_value
    # The exact (vendor, abs(amount)) layer cannot see this pair: only the
    # fuzzy Levenshtein<=1 + 3% + 30-day layer catches it.
    assert mv["duplicate_cluster_count"] == 1
    assert mv["fuzzy_duplicate_pair_count"] == 1
    assert mv["duplicate_exposure_amount"] == pytest.approx(14538.00)
    clusters_text = " ".join(mv["duplicate_clusters"])
    assert "INV-6612O" in clusters_text and "INV-66120" in clusters_text
    # Structured pair evidence with the full match story.
    evidence = mv["duplicate_pair_evidence"]
    assert len(evidence) == 1
    pair = evidence[0]
    assert pair["match_pattern"] == "ocr-variant"
    assert pair["invoice_a"] == "INV-6612O" and pair["invoice_b"] == "INV-66120"
    assert pair["amount_a"] == pytest.approx(14850.00)
    assert pair["amount_b"] == pytest.approx(14538.00)
    assert pair["amount_delta_pct"] == pytest.approx(2.1, abs=0.05)
    assert pair["date_gap_days"] == 13
    # Negative controls: lev-1 number pairs outside the 3% amount tolerance
    # (INV-7731/7732) or the 30-day window (INV-8845/8846) must NOT match.
    all_evidence_text = str(evidence) + clusters_text
    assert "INV-7731" not in all_evidence_text and "INV-7732" not in all_evidence_text
    assert "INV-8845" not in all_evidence_text and "INV-8846" not in all_evidence_text
    assert mv["credit_memo_reversal_count"] == 0
    # No materiality column => no SAB 99 scaling on this dataset.
    assert mv["materiality_threshold"] is None
    # Promoted gate (round 3b): the duplicate-payment gate fails on the fuzzy match,
    # while the PO/sequence gates are correctly not applicable (no po_amount /
    # voucher column on this AP register).
    gates = _gate_map(payload)
    dup_gate = gates["duplicate_invoice_or_payment"]
    assert dup_gate.passed is False
    assert dup_gate.severity == "warning"
    assert dup_gate.evidence["fuzzy_duplicate_pair_count"] == 1
    assert gates["three_way_match_bypass"].passed is True
    assert gates["voucher_sequence_gap"].passed is True
    # Positive control: identifiers complete, single currency.
    assert gates["missing_gl_or_voucher_id"].passed is True
    assert gates["multi_currency_unnormalized"].passed is True


# ---------------------------------------------------------------------------
# 17) C2 negative control: Benford violation suppressed below the n>=100 guard
# ---------------------------------------------------------------------------
def test_17_benford_small_sample_guard_suppresses_digit_verdict() -> None:
    resp, payload = _assert_routing(
        "benford_small_sample_guard", BENFORD_SMALL_SAMPLE_GUARD_ROWS, _GL, min_affinity=0.85
    )
    bf = _finding_map(payload)["acct_finding_benford_and_thresholds"]
    mv = bf.metric_value
    # The digits grossly violate Benford (100% leading 9s) ...
    assert mv["sample_size"] == 20
    assert mv["benford_mad"] > 0.15
    assert mv["first_two_digit_mad"] is not None and mv["first_two_digit_mad"] > 0.0022
    # ... but n=20 < the Nigrini N>=100 reliability floor => report-only:
    # no digit-test suspicion trigger may fire and severity stays insight.
    assert mv["digit_tests_reliable"] is False
    assert mv["suspicion_triggers"] == []
    assert bf.severity == "insight"
    # Chi-square demoted to reported-only at all n (Nigrini anti-pattern).
    assert mv["chi_square_role"] == "reported_only_never_trigger"
    assert mv["benford_chi_square"] is not None
    # Positive control: the fabricated entries still balance and pass SoD.
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True
    assert gates["segregation_of_duties_violation"].passed is True


# ---------------------------------------------------------------------------
# 18) C2/C2b: first-two-digit MAD 0.0022 at n=108 — still computed and ranked
#     (Round 7, P1.8), but the two-digit TRIGGER is floor-suppressed below the
#     Nigrini JoA 2022 n>=5,000 floor, so the digit verdict is report-only.
# ---------------------------------------------------------------------------
def test_18_benford_first_two_digit_population_f2d_fires() -> None:
    resp, payload = _assert_routing(
        "benford_first_two_digit_population", BENFORD_FIRST_TWO_DIGIT_POPULATION_ROWS, _GL, min_affinity=0.85
    )
    bf = _finding_map(payload)["acct_finding_benford_and_thresholds"]
    mv = bf.metric_value
    assert mv["sample_size"] == 108
    # Round 7 (P1.8): the first-digit trigger floor is n>=1,700 (ISACA
    # simulation basis) and the first-two-digit trigger floor is n>=5,000
    # (Nigrini JoA 2022) — at n=108 BOTH triggers are floor-suppressed.
    assert mv["digit_tests_reliable"] is False
    assert mv["first_digit_trigger_eligible"] is False
    assert mv["first_two_digit_trigger_eligible"] is False
    # First-digit distribution still conforms (MAD < 0.015) and both tests are
    # still computed; the first-two-digit MAD still exposes the 25-bin spike.
    assert mv["benford_mad"] < 0.015
    assert mv["first_two_digit_mad"] > 0.0022
    assert mv["first_two_digit_mad"] == pytest.approx(0.0195, abs=0.002)
    # The 25-bin spike is still ranked with its exact repeated amounts...
    top_spike = mv["first_two_digit_top_spikes"][0]
    assert top_spike["first_two_digits"] == 25
    assert top_spike["actual_share"] == pytest.approx(0.1852, abs=0.001)
    assert top_spike["exact_amounts"] and all(a["count"] >= 1 for a in top_spike["exact_amounts"])
    # ... but no digit-test suspicion trigger may fire below the floors and
    # severity stays insight, with an explicit floor message (never silent).
    assert mv["suspicion_triggers"] == []
    assert bf.severity == "insight"
    # First-digit MAD conforms, so only the first-two-digit MAD carries a
    # floor message here.
    assert len(mv["digit_floor_messages"]) == 1
    f2d_floor = mv["digit_floor_messages"][0]
    assert "first-two-digit" in f2d_floor
    assert "5,000" in f2d_floor and "Nigrini" in f2d_floor
    # First-digit and first-two-digit are both computed and DISAGREE (first
    # digit conforms, first two do not) — the disagreement must be surfaced.
    assert mv["digit_tests_agree"] is False
    assert mv["digit_test_disagreement"] is not None
    assert "first-digit MAD conforms" in mv["digit_test_disagreement"]
    # Chi-square is demoted to reported-only at all n (Nigrini anti-pattern);
    # Round 7 also reports its p-value with the excess-power caveat.
    assert mv["chi_square_role"] == "reported_only_never_trigger"
    assert mv["benford_chi_square"] is not None
    assert "benford_chi_square_p" in mv
    assert "excess power" in mv["chi_square_note"]
    # The population is arithmetically clean: balanced vouchers, clean SoD, and
    # contiguous JE numbering (sequence-gap finding reports zero gaps).
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True
    assert gates["segregation_of_duties_violation"].passed is True
    seq = _finding_map(payload)["acct_finding_voucher_sequence_gaps"]
    assert seq.severity == "insight"
    assert seq.metric_value["total_gap_count"] == 0
    # Promoted gates (round 3b): all three new gates pass on a clean population.
    assert gates["voucher_sequence_gap"].passed is True
    assert gates["duplicate_invoice_or_payment"].passed is True
    assert gates["three_way_match_bypass"].passed is True


# ---------------------------------------------------------------------------
# 19) C3: ISA 240 rare-account/rare-user + composite JE risk ranking
# ---------------------------------------------------------------------------
def test_19_isa240_rare_account_je_cluster_composite_ranking() -> None:
    resp, payload = _assert_routing(
        "isa240_rare_account_je_cluster", ISA240_RARE_ACCOUNT_JE_CLUSTER_ROWS, _GL, min_affinity=0.85
    )
    comp = _finding_map(payload)["acct_finding_je_risk_ranking"]
    mv = comp.metric_value
    # ISA 240 para A44(a)-(b): seldom-used account + infrequent poster detected.
    assert mv["rare_accounts"] == ["8990-SUSPENSE"]
    assert mv["rare_users"] == ["consultant_zk"]
    assert mv["rare_account_posting_count"] == 2
    assert mv["rare_user_posting_count"] == 2
    # Additive composite weights (CAQ/Arbutus/MindBridge pattern).
    assert mv["risk_weights"] == {
        "sod": 35,
        "rare_account": 25,
        "rare_user": 20,
        "weekend": 20,
        "backdated": 20,
        "round_amount": 15,
    }
    # The suspicious cluster carries every flag: 35+25+20+20+20+15 = 135.
    assert mv["high_risk_voucher_count"] == 2
    assert mv["top_voucher_score"] == 135
    assert comp.severity == "warning"
    ranked = mv["ranked_vouchers"]
    assert len(ranked) == 2  # benign automated JEs score 0 and are excluded
    assert {r["voucher"] for r in ranked} == {"JE-8801", "JE-8802"}
    for entry in ranked:
        assert entry["score"] == 135
        assert set(entry["flags"]) == {
            "sod", "rare_account", "rare_user", "weekend", "backdated", "round_amount"
        }
        assert entry["gl_account"] == "8990-SUSPENSE"
        assert entry["created_by"] == "consultant_zk"
    # The flawed cluster also trips the classic controls (negative corroboration).
    gates = _gate_map(payload)
    assert gates["segregation_of_duties_violation"].passed is False
    assert gates["backdated_or_future_posting_anomaly"].passed is False
    assert gates["unbalanced_debits_credits"].passed is True


# ---------------------------------------------------------------------------
# 20) C4a: three-way match (PO vs GRN vs Invoice) exceptions
# ---------------------------------------------------------------------------
def test_20_p2p_three_way_match_exceptions_fire() -> None:
    resp, payload = _assert_routing(
        "p2p_three_way_match_exceptions", P2P_THREE_WAY_MATCH_EXCEPTIONS_ROWS, _ARAP, min_affinity=0.75
    )
    tw = _finding_map(payload)["acct_finding_three_way_match_exceptions"]
    assert tw.severity == "warning"
    mv = tw.metric_value
    assert mv["tolerance"] == 0.10
    assert mv["exception_count"] == 3
    assert mv["price_variance_count"] == 1
    assert mv["missing_gr_count"] == 2
    assert mv["overbilling_exposure"] == pytest.approx(920.00)
    assert any("5,120.00" in r and "4,200.00" in r and "+21.9%" in r
               for r in mv["price_variance_rows"])
    assert all("grn_amount" in r for r in mv["missing_gr_rows"])
    assert "po_amount" in tw.affected_columns and "invoice_amount" in tw.affected_columns
    # Negative controls: the 7 clean lines produce no exceptions, no duplicate
    # clusters (invoice amounts differ > 3% within vendor), and the contiguous
    # VCH-701..710 run reports zero sequence gaps.
    dup = _finding_map(payload)["acct_finding_duplicate_invoices_and_reversals"]
    assert dup.metric_value["duplicate_cluster_count"] == 0
    seq = _finding_map(payload)["acct_finding_voucher_sequence_gaps"]
    assert seq.metric_value["total_gap_count"] == 0
    # Promoted gate (round 3b): the three-way match gate fails with structured
    # evidence; the duplicate and sequence gates pass as negative controls.
    gates = _gate_map(payload)
    tw_gate = gates["three_way_match_bypass"]
    assert tw_gate.passed is False
    assert tw_gate.severity == "warning"
    assert tw_gate.evidence == {
        "price_variance_count": 1,
        "missing_gr_count": 2,
        "overbilling_exposure": 920.00,
    }
    assert gates["duplicate_invoice_or_payment"].passed is True
    assert gates["voucher_sequence_gap"].passed is True


# ---------------------------------------------------------------------------
# 21) C4b: voucher sequence-gap detection (missing document numbers)
# ---------------------------------------------------------------------------
def test_21_voucher_sequence_gaps_missing_documents() -> None:
    resp, payload = _assert_routing(
        "voucher_sequence_gaps", VOUCHER_SEQUENCE_GAP_ROWS, _GL, min_affinity=0.85
    )
    seq = _finding_map(payload)["acct_finding_voucher_sequence_gaps"]
    assert seq.severity == "warning"
    mv = seq.metric_value
    assert mv["voucher_column"] == "voucher_id"
    assert mv["evaluated_group_count"] == 1
    assert mv["total_gap_count"] == 2
    group = mv["sequence_gap_groups"][0]
    assert group["entity"] == "ENT-01"
    assert group["period"] == "2026-07"
    assert group["voucher_count"] == 10
    assert group["missing_numbers"] == [2004, 2009]
    # Negative control: a clean ledger otherwise -- balanced, SoD clean, no
    # backdating, no round amounts => no composite JE risk ranking at all.
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True
    assert gates["segregation_of_duties_violation"].passed is True
    assert gates["backdated_or_future_posting_anomaly"].passed is True
    assert "acct_finding_je_risk_ranking" not in _finding_map(payload)
    # Promoted gate (round 3b): the sequence-completeness gate fails on the
    # missing voucher numbers with structured evidence; the duplicate and
    # three-way gates are not applicable and pass clean.
    seq_gate = gates["voucher_sequence_gap"]
    assert seq_gate.passed is False
    assert seq_gate.severity == "warning"
    assert seq_gate.evidence["total_gap_count"] == 2
    assert seq_gate.evidence["sequence_gap_groups"][0]["missing_numbers"] == [2004, 2009]
    assert gates["duplicate_invoice_or_payment"].passed is True
    assert gates["three_way_match_bypass"].passed is True


# ---------------------------------------------------------------------------
# 22) C5: SAB 99 materiality scaling of duplicate-payment severity
# ---------------------------------------------------------------------------
def test_22_materiality_scaled_duplicate_payments_escalate_to_critical() -> None:
    resp, payload = _assert_routing(
        "materiality_scaled_duplicate_payments", MATERIALITY_SCALED_DUPLICATE_PAYMENTS_ROWS, _ARAP, min_affinity=0.75
    )
    dup = _finding_map(payload)["acct_finding_duplicate_invoices_and_reversals"]
    mv = dup.metric_value
    assert mv["duplicate_cluster_count"] == 2
    assert mv["duplicate_exposure_amount"] == pytest.approx(64700.00)
    # SAB 99 wiring: the materiality_threshold column is consumed to scale
    # severity by dollar exposure: 64,700 / 50,000 = 129% => critical.
    assert mv["materiality_threshold"] == pytest.approx(50000.00)
    assert mv["materiality_threshold_column"] == "materiality_threshold"
    assert mv["exposure_pct_of_materiality"] == pytest.approx(1.294)
    assert dup.severity == "critical"
    assert "129.4% of the materiality_threshold" in dup.interpretation

    # Ladder band controls via direct harness calls on the same population:
    harness = AccountingHarness()
    warning_band_rows = [dict(r, materiality_threshold=400000.00) for r in MATERIALITY_SCALED_DUPLICATE_PAYMENTS_ROWS]
    profile_w = profile_tabular_data("materiality_scaled_duplicate_payments", warning_band_rows)
    dup_w = {f.finding_id: f for f in harness.compute_real_data_findings(profile_w, sample_rows=warning_band_rows)}[
        "acct_finding_duplicate_invoices_and_reversals"
    ]
    assert dup_w.severity == "warning"  # 16.2% of threshold: 10%-100% band
    assert dup_w.metric_value["exposure_pct_of_materiality"] == pytest.approx(0.1618)
    insight_band_rows = [dict(r, materiality_threshold=1000000.00) for r in MATERIALITY_SCALED_DUPLICATE_PAYMENTS_ROWS]
    profile_i = profile_tabular_data("materiality_scaled_duplicate_payments", insight_band_rows)
    dup_i = {f.finding_id: f for f in harness.compute_real_data_findings(profile_i, sample_rows=insight_band_rows)}[
        "acct_finding_duplicate_invoices_and_reversals"
    ]
    assert dup_i.severity == "insight"  # 6.5% of threshold: below 10% band


# ---------------------------------------------------------------------------
# 23) C5: days-past-due recomputed from due_date (aged trial balance integrity)
# ---------------------------------------------------------------------------
def test_23_accounts_payable_aging_dpd_recompute_fires() -> None:
    """The AP fixture's days_past_due values cannot all be as of one report
    date; the new aging recompute must expose that (Arens Ch.16 aged-TB
    integrity: age from due_date on a common as-of date)."""
    resp, payload = _assert_routing(
        "accounts_payable_aging", ACCOUNTS_PAYABLE_AGING_ROWS, _ARAP, min_affinity=0.70
    )
    sub = _finding_map(payload)["acct_finding_subledger_reconciliation_and_accruals"]
    assert sub.severity == "warning"
    mv = sub.metric_value
    # Population as-of = max implied date (due_date + reported dpd) = May 7
    # (row 4: due 2026-02-05 + 91 days); recomputing every row against that
    # single as-of date exposes 11 of 12 rows as inconsistent.
    assert mv["aging_asof_date"] == "2026-05-07"
    assert mv["aging_recompute_mismatch_count"] == 11
    assert any("days_past_due=47 vs recomputed 95" in r for r in mv["aging_recompute_rows"])
    # The one self-consistent row (row 4: dpd 91) must NOT be flagged.
    assert not any("row 4:" in r for r in mv["aging_recompute_rows"])
    assert mv["anomaly_flag_count"] >= 1
    # Gate posture is unchanged: the null gl_account blocker still fails.
    gates = _gate_map(payload)
    assert gates["missing_gl_or_voucher_id"].passed is False


# ---------------------------------------------------------------------------
# 24) C5: period-end revenue cut-off spike test
# ---------------------------------------------------------------------------
def test_24_period_end_revenue_spike_cutoff_fires() -> None:
    resp, payload = _assert_routing(
        "period_end_revenue_spike_cutoff", PERIOD_END_REVENUE_SPIKE_ROWS, _GL, min_affinity=0.85
    )
    spike = _finding_map(payload)["acct_finding_period_end_revenue_spike"]
    assert spike.severity == "warning"
    mv = spike.metric_value
    assert mv["revenue_column"] == "revenue"
    assert mv["distinct_posting_days"] == 15
    assert mv["spike_day_count"] >= 1
    assert mv["spike_days"][0]["posting_date"] == "2026-06-15"
    assert mv["spike_days"][0]["revenue"] > mv["spike_threshold"]
    # Last 3 days carry > 50% of period revenue (59.4%).
    assert mv["last3_share_pct"] == pytest.approx(59.35, abs=0.2)
    assert mv["last3_days"] == ["2026-06-13", "2026-06-14", "2026-06-15"]
    assert {"revenue", "posting_date"} <= set(spike.affected_columns)
    # Positive control: automated revenue feed is balanced-by-construction
    # (no debit/credit columns) and SoD clean.
    gates = _gate_map(payload)
    assert gates["segregation_of_duties_violation"].passed is True


# ---------------------------------------------------------------------------
# Round 7 (r7-accounting) — P1.5 population completeness + ERP extraction
# gates + P1.8 Benford hardening (L08 F1-F12).
# ---------------------------------------------------------------------------


def test_swarm_accounting_r7_capability_catalog_completeness() -> None:
    """All 7 round-7 completeness/Benford fixtures are distinct, ground-truthed, and non-colliding."""
    assert len(ACCOUNTING_R7_COMPLETENESS_DATASETS) == 7
    names = [d["dataset_name"] for d in ACCOUNTING_R7_COMPLETENESS_DATASETS]
    assert len(set(names)) == 7
    assert not set(names) & {d["dataset_name"] for d in ACCOUNTING_SWARM_DATASETS}
    assert not set(names) & {d["dataset_name"] for d in ACCOUNTING_R3_CAPABILITY_DATASETS}
    for spec in ACCOUNTING_R7_COMPLETENESS_DATASETS:
        assert spec["expected_sub_domain"] in ACCOUNTING_SUB_DOMAINS
        assert spec["flaw_injected"]
        assert spec["expected_detection"]
        assert spec["rows"]
    # The generated digit populations honor the P1.8 floors: one sits at/above
    # the 5,000-record first-two-digit floor, one between the 1,700
    # first-digit floor and the 5,000 first-two-digit floor.
    assert len(BENFORD_TWO_DIGIT_FLOOR_ROWS) >= 5_000
    assert 1_700 <= len(BENFORD_FIRST_DIGIT_FLOOR_ROWS) < 5_000


# ---------------------------------------------------------------------------
# 25) TB reconciliation happy path + provenance present
# ---------------------------------------------------------------------------
def test_25_tb_reconciliation_happy_and_provenance_present() -> None:
    resp, payload = _assert_routing(
        "tb_reconciliation_happy",
        TB_RECONCILIATION_HAPPY_ROWS,
        _GL,
        min_affinity=0.85,
        metadata=TB_RECONCILIATION_HAPPY_METADATA,
    )
    fnd = _finding_map(payload)
    tb = fnd["acct_finding_tb_reconciliation"]
    assert tb.severity == "info"
    mv = tb.metric_value
    assert mv["tb_supplied"] is True
    assert mv["reconciled"] is True
    assert mv["mismatch_count"] == 0
    assert mv["accounts_compared"] == 5
    assert mv["sign_convention"] == "movement_direct"
    assert mv["completeness_status"] == "reconciled"
    # Balanced vouchers + clean SoD: this fixture is a pure completeness test.
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True
    assert gates["segregation_of_duties_violation"].passed is True
    # Provenance metadata present -> info severity, all nine IPE questions answerable.
    prov = fnd["acct_finding_extract_provenance"]
    assert prov.severity == "info"
    pmv = prov.metric_value
    assert pmv["row_count"] == 6
    assert pmv["extraction_date"] == "2026-05-02"
    assert pmv["extract_parameters"]["company_code"] == "1000"
    assert pmv["ipe_questions_unanswered"] == 0
    assert len(pmv["ipe_checklist"]) == 9
    assert all(q["answered"] for q in pmv["ipe_checklist"])
    assert pmv["per_period_row_counts"] == {"2026-03": 4, "2026-04": 2}
    assert pmv["control_totals"]["debit"] == {"sum": 20000.00, "non_null_count": 6}
    assert pmv["control_totals"]["credit"] == {"sum": 20000.00, "non_null_count": 6}
    assert "extraction_date" in pmv["provenance_metadata_keys_present"]
    assert "control_totals" in pmv["provenance_metadata_keys_present"]


# ---------------------------------------------------------------------------
# 26) TB reconciliation mismatch + provenance absent ("unproven extract")
# ---------------------------------------------------------------------------
def test_26_tb_reconciliation_mismatch_and_unproven_extract() -> None:
    resp, payload = _assert_routing(
        "tb_reconciliation_mismatch",
        TB_RECONCILIATION_HAPPY_ROWS,
        _GL,
        min_affinity=0.85,
        metadata=TB_RECONCILIATION_MISMATCH_METADATA,
    )
    fnd = _finding_map(payload)
    tb = fnd["acct_finding_tb_reconciliation"]
    assert tb.severity == "warning"
    mv = tb.metric_value
    assert mv["tb_supplied"] is True
    assert mv["reconciled"] is False
    assert mv["mismatch_count"] == 2
    mismatches = {m["account"]: m for m in mv["mismatches"]}
    cash = mismatches["1010-CASH"]
    assert cash["tb_balance"] == pytest.approx(-8500.00)
    assert cash["lines_movement"] == pytest.approx(-9000.00)
    assert cash["difference"] == pytest.approx(500.00)
    suspense = mismatches["6900-SUSPENSE"]
    assert suspense["lines_movement"] == pytest.approx(0.00)
    assert suspense["difference"] == pytest.approx(250.00)
    # Per-account diffs are named in the interpretation.
    assert "1010-CASH" in tb.interpretation
    assert "6900-SUSPENSE" in tb.interpretation
    # No provenance metadata -> warning "unproven extract" (PCAOB ~17% IPC
    # deficiency rate); only the completeness IPE question is answered (a
    # trial balance was at least supplied).
    prov = fnd["acct_finding_extract_provenance"]
    assert prov.severity == "warning"
    assert prov.metric_value["provenance_metadata_present"] is False
    assert prov.metric_value["provenance_metadata_keys_present"] == []
    assert prov.metric_value["ipe_questions_unanswered"] == 8
    assert "unproven extract" in prov.interpretation.lower()
    assert "17%" in prov.interpretation


# ---------------------------------------------------------------------------
# 27) SAP unsigned amounts: DMBTR all-positive + SHKZG side flag
# ---------------------------------------------------------------------------
def test_27_sap_unsigned_amounts_fire_sign_convention_gate() -> None:
    resp, payload = _assert_routing(
        "sap_unsigned_amounts", SAP_UNSIGNED_AMOUNTS_ROWS, _GL, min_affinity=0.85
    )
    fnd = _finding_map(payload)
    sign = fnd["acct_finding_erp_sign_convention"]
    assert sign.severity == "warning"
    mv = sign.metric_value
    assert mv["amount_column"] == "DMBTR"
    assert mv["dc_indicator_column"] == "SHKZG"
    assert mv["unsigned_amounts_detected"] is True
    assert mv["negative_amount_count"] == 0
    assert mv["distinct_dc_indicators"] == ["H", "S"]
    assert mv["sap_signature"] == "DMBTR/WRBTR (unsigned) + SHKZG (S=debit, H=credit)"
    assert "unsigned amounts + debit/credit flag" in sign.interpretation
    assert "turnover, not balance" in sign.interpretation
    assert "SAP DMBTR/WRBTR pattern" in sign.interpretation
    # Positive control: the double-entry engine signs via SHKZG, so the
    # extract still balances — proving the trap is invisible to raw sums.
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True
    # Missing TB -> info "completeness unproven" (PCAOB Audit Focus 2025).
    tb = fnd["acct_finding_tb_reconciliation"]
    assert tb.severity == "info"
    assert tb.metric_value["tb_supplied"] is False
    assert "completeness unproven" in tb.interpretation.lower()
    assert "PCAOB" in tb.interpretation
    # No ledger column -> no multi-ledger finding.
    assert "acct_finding_multi_ledger_duplicates" not in fnd
    # Clean document keys: header/line reconciliation reports sanity stats only.
    hl = fnd["acct_finding_header_line_reconciliation"]
    assert hl.severity == "insight"
    assert hl.metric_value["duplicate_doc_line_key_count"] == 0
    assert hl.metric_value["two_field_join_signature_count"] == 0
    assert hl.metric_value["lines_per_document"]["max"] == 3


# ---------------------------------------------------------------------------
# 28) SAP multi-ledger (RLDNR) duplicate keys across parallel ledgers
# ---------------------------------------------------------------------------
def test_28_sap_multi_ledger_duplicates_fire() -> None:
    resp, payload = _assert_routing(
        "sap_multi_ledger_duplicates", SAP_MULTI_LEDGER_ROWS, _GL, min_affinity=0.85
    )
    fnd = _finding_map(payload)
    ml = fnd["acct_finding_multi_ledger_duplicates"]
    assert ml.severity == "warning"
    mv = ml.metric_value
    assert mv["ledger_column"] == "RLDNR"
    assert mv["ledger_values"] == ["0L", "2L"]
    assert mv["missing_key_parts"] == []
    assert mv["cross_ledger_duplicate_key_count"] == 4
    assert len(mv["cross_ledger_duplicate_examples"]) == 4
    assert all("520000000" in ex for ex in mv["cross_ledger_duplicate_examples"])
    assert "parallel-ledger double counting" in ml.interpretation
    assert "filter RLDNR" in ml.interpretation
    # The same (company, year, doc, line) keys also trip the header/line
    # reconciliation scan (join fan-out without the RLDNR dimension).
    hl = fnd["acct_finding_header_line_reconciliation"]
    assert hl.severity == "warning"
    assert hl.metric_value["duplicate_doc_line_key_count"] == 4
    # Positive control: the double-entry engine still balances — the trap is
    # over-counting, not imbalance.
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True


# ---------------------------------------------------------------------------
# 29) SAP 2-field join fan-out: BELNR reused across fiscal years (GJAHR)
# ---------------------------------------------------------------------------
def test_29_sap_two_field_join_fanout_fires() -> None:
    resp, payload = _assert_routing(
        "sap_two_field_join_fanout", SAP_TWO_FIELD_JOIN_ROWS, _GL, min_affinity=0.85
    )
    fnd = _finding_map(payload)
    hl = fnd["acct_finding_header_line_reconciliation"]
    assert hl.severity == "warning"
    mv = hl.metric_value
    assert mv["document_column"] == "BELNR"
    assert mv["two_field_join_signature_count"] == 1
    # (document, line) keys are unique WITHIN (company, fiscal year): the
    # dup-line scan must not false-positive on legitimate cross-year reuse.
    assert mv["duplicate_doc_line_key_count"] == 0
    assert "2-field join" in hl.interpretation
    assert "2025" in hl.interpretation and "2026" in hl.interpretation
    assert "BUKRS" in hl.interpretation and "GJAHR" in hl.interpretation
    # No RLDNR column -> no multi-ledger finding.
    assert "acct_finding_multi_ledger_duplicates" not in fnd
    # Lines balance per document and SoD is clean.
    gates = _gate_map(payload)
    assert gates["unbalanced_debits_credits"].passed is True
    assert gates["segregation_of_duties_violation"].passed is True


# ---------------------------------------------------------------------------
# 30) Benford n>=5,000 first-two-digit firing path + disagreement + spikes
# ---------------------------------------------------------------------------
def test_30_benford_two_digit_floor_population_fires_at_5000() -> None:
    resp, payload = _assert_routing(
        "benford_two_digit_floor_population", BENFORD_TWO_DIGIT_FLOOR_ROWS, _GL, min_affinity=0.85
    )
    bf = _finding_map(payload)["acct_finding_benford_and_thresholds"]
    assert bf.severity == "warning"
    mv = bf.metric_value
    assert mv["sample_size"] == 5_400
    assert mv["first_two_digit_sample_size"] == 5_400
    # Both floors cleared: both digit tests are trigger-eligible at this n.
    assert mv["first_digit_trigger_eligible"] is True
    assert mv["first_two_digit_trigger_eligible"] is True
    assert mv["digit_tests_reliable"] is True
    assert mv["digit_floor_messages"] == []
    # First-digit MAD conforms (~0.0001 << 0.015): the first-digit test alone
    # would NOT fire; only the first-two-digit test exposes the d5 spike.
    assert mv["benford_mad"] < 0.015
    assert mv["first_two_digit_mad"] > 0.0022
    assert mv["suspicion_triggers"] == ["first_two_digit_mad>0.0022", "sub_threshold_split"]
    # Both-digit DISAGREEMENT surfaced (first digit conforms, first two do not).
    assert mv["digit_tests_agree"] is False
    assert mv["digit_test_disagreement"] is not None
    assert "first-digit MAD conforms" in mv["digit_test_disagreement"]
    # Ranked spike table: top spike bin 15 with the exact repeated amounts.
    top_spike = mv["first_two_digit_top_spikes"][0]
    assert top_spike["first_two_digits"] == 15
    assert top_spike["exact_amounts"][0]["amount"] == 1500.00
    assert top_spike["exact_amounts"][0]["count"] == 163
    # Near-limit cluster pre-note: the 45xx amounts just under $5,000 are a
    # policy artefact of the approval limit, not an anomaly.
    assert mv["sub_threshold_split_count"] == 770  # 524 x $4,5xx + 246 x $9,5xx
    note = mv["threshold_cluster_note"]
    assert note is not None
    assert "policy artefact" in note
    assert "approval limit" in note
    assert mv["near_limit_examples"]
    assert all(4500.0 <= e["amount"] < 5000.0 for e in mv["near_limit_examples"])
    # Repeated-amount concentration -> recurring/system population flag with a
    # manual-vs-system stratification hint.
    assert mv["recurring_population_flag"] is True
    assert "stratify manual vs system" in (mv["stratification_hint"] or "")
    # Indicator wording only: never a verdict, never rerun after removing spikes.
    assert "not a verdict" in bf.interpretation
    assert "Do not rerun the digit tests after removing spike transactions." in bf.interpretation
    # Voucher numbering stays contiguous on the 5,400-row population.
    gates = _gate_map(payload)
    assert gates["voucher_sequence_gap"].passed is True


# ---------------------------------------------------------------------------
# 31) Benford first-digit firing path between the two floors (1,700 <= n < 5,000)
# ---------------------------------------------------------------------------
def test_31_benford_first_digit_floor_population_fires_at_1700() -> None:
    resp, payload = _assert_routing(
        "benford_first_digit_floor_population", BENFORD_FIRST_DIGIT_FLOOR_ROWS, _GL, min_affinity=0.85
    )
    bf = _finding_map(payload)["acct_finding_benford_and_thresholds"]
    assert bf.severity == "warning"
    mv = bf.metric_value
    assert mv["sample_size"] == 1_800
    assert mv["benford_mad"] > 0.15
    # n=1,800 clears the 1,700 first-digit floor but NOT the 5,000
    # first-two-digit floor: first-digit trigger fires, first-two-digit MAD is
    # report-only with an explicit floor message.
    assert mv["first_digit_trigger_eligible"] is True
    assert mv["first_two_digit_trigger_eligible"] is False
    assert mv["suspicion_triggers"] == ["first_digit_mad>0.015"]
    assert len(mv["digit_floor_messages"]) == 1
    assert "first-two-digit" in mv["digit_floor_messages"][0]
    assert "5,000" in mv["digit_floor_messages"][0]
    assert "Nigrini" in mv["digit_floor_messages"][0]
    # Both tests still computed; both nonconforming -> they agree.
    assert mv["first_two_digit_mad"] > 0.0022
    assert mv["digit_tests_agree"] is True
    assert mv["digit_test_disagreement"] is None
    # The n-floor bases are reported with the floors (ISACA vs Nigrini JoA 2022).
    assert mv["first_digit_min_n"] == 1_700
    assert "ISACA" in mv["first_digit_min_n_basis"]
    assert mv["first_two_digit_min_n"] == 5_000
    assert "Nigrini" in mv["first_two_digit_min_n_basis"]
    # 0.0022 is reported as an ISACA simulation value, not a Nigrini band.
    assert "ISACA" in mv["mad_critical_value_basis"]
    assert "not a Nigrini band" in mv["mad_critical_value_basis"]
    # Chi-square is enormous at n=1,800 (100% leading 9s) yet report-only.
    assert mv["benford_chi_square"] > 15_000
    assert mv["benford_chi_square_p"] == 0.0
    assert mv["chi_square_role"] == "reported_only_never_trigger"


# ---------------------------------------------------------------------------
# 32) Benford applicability refusal on an ID/date/rate-only schema
# ---------------------------------------------------------------------------
def test_32_benford_id_only_schema_refused() -> None:
    profile = profile_tabular_data("benford_id_only_schema", BENFORD_ID_ONLY_SCHEMA_ROWS)
    findings = AccountingHarness().compute_real_data_findings(
        profile, sample_rows=BENFORD_ID_ONLY_SCHEMA_ROWS
    )
    bf = {f.finding_id: f for f in findings}["acct_finding_benford_and_thresholds"]
    assert bf.severity == "info"
    mv = bf.metric_value
    assert mv["applicability"] == "refused"
    # No digit statistics may be emitted for a refused population.
    assert "benford_mad" not in mv
    assert "first_two_digit_mad" not in mv
    refused = mv["columns_refused"]
    assert "account_number" in refused and "id_or_code" in refused["account_number"]
    assert "fx_rate" in refused and "rate" in refused["fx_rate"]
    assert "fiscal_year" in refused and "date_or_period" in refused["fiscal_year"]
    assert "REFUSED" in bf.interpretation
    assert "legitimately fail Benford" in bf.interpretation
    assert "do not follow Benford" in mv["refusal_reason"]


# ---------------------------------------------------------------------------
# 33) P1.8 wording contract: Benford outputs never contain a "fraud" verdict
# ---------------------------------------------------------------------------
def test_33_benford_outputs_never_say_fraud() -> None:
    """Grep test: every Benford finding the harness can produce — tested,
    floor-suppressed, or refused — must be free of the word "fraud" and carry
    indicator wording plus the no-rerun rule (tested populations only)."""
    harness = AccountingHarness()
    populations = [
        ("benford_two_digit_floor_population", BENFORD_TWO_DIGIT_FLOOR_ROWS),
        ("benford_first_digit_floor_population", BENFORD_FIRST_DIGIT_FLOOR_ROWS),
        ("benford_first_two_digit_population", BENFORD_FIRST_TWO_DIGIT_POPULATION_ROWS),
        ("benford_forensic_journal_entries", BENFORD_FORENSIC_JOURNAL_ENTRIES_ROWS),
        ("expense_report_audit", EXPENSE_REPORT_AUDIT_ROWS),
        ("benford_id_only_schema", BENFORD_ID_ONLY_SCHEMA_ROWS),
    ]
    saw_tested = False
    saw_refused = False
    for name, rows in populations:
        profile = profile_tabular_data(name, rows)
        for finding in harness.compute_real_data_findings(profile, sample_rows=rows):
            if finding.finding_id != "acct_finding_benford_and_thresholds":
                continue
            serialized = json.dumps(finding.model_dump(), default=str).lower()
            assert "fraud" not in serialized, name
            if finding.metric_value.get("applicability") == "refused":
                saw_refused = True
                continue
            saw_tested = True
            assert "not a verdict" in serialized, name
            assert "do not rerun the digit tests after removing spike transactions" in serialized, name
    assert saw_tested and saw_refused
