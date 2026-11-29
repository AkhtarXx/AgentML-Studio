"""State-of-the-Art (SOTA) 30-Dataset Benchmark Suite for Accounting & Healthcare Harnesses.

Exports:
- `ACCOUNTING_SOTA_DATASETS`: 15 distinct real-world Accounting, Forensic Audit & Corporate Finance datasets.
- `HEALTHCARE_SOTA_DATASETS`: 15 distinct real-world Healthcare, Clinical Outcomes, ICU Telemetry & Claims datasets.
"""

from __future__ import annotations

from typing import Any

import pytest

from libs.harness_core.models import IndustryType
from libs.harness_core.profiler import profile_tabular_data
from services.accounting_harness.harness import AccountingHarness
from services.accounting_harness.playbooks import ACCOUNTING_SUB_DOMAINS
from services.healthcare_harness.harness import HealthcareHarness
from services.healthcare_harness.playbooks import HEALTHCARE_SUB_DOMAINS
from services.orchestrator_service.orchestrator import (
    HarnessOrchestrator,
    OrchestrationRequest,
)


def _make_dataset(
    dataset_name: str,
    industry: IndustryType,
    expected_sub_domain: str,
    description: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "name": dataset_name,
        "industry": industry,
        "expected_industry": industry,
        "sub_domain": expected_sub_domain,
        "expected_sub_domain": expected_sub_domain,
        "description": description,
        "rows": rows,
        "sample_rows": rows,
    }


ACCOUNTING_SOTA_DATASETS: list[dict[str, Any]] = [
    # 1) SAP FI BKPF/BSEG GL
    _make_dataset(
        dataset_name="acct_01_sap_fi_bkpf_bseg_gl",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="SAP FI BKPF/BSEG General Ledger Document Postings",
        rows=[
            {
                "BUKRS": "1000",
                "BELNR": "1900002001",
                "GJAHR": 2026,
                "BLDAT": "20260301",
                "BUDAT": "20260322",
                "USNAM": "SAP_USER01",
                "HKONT": "0000101000",
                "SHKZG": "S",
                "DMBTR": "$24,500.00",
                "WRBTR": "$24,500.00",
                "WAERS": "USD",
            },
            {
                "BUKRS": "1000",
                "BELNR": "1900002001",
                "GJAHR": 2026,
                "BLDAT": "20260301",
                "BUDAT": "20260322",
                "USNAM": "SAP_USER01",
                "HKONT": "0000400000",
                "SHKZG": "H",
                "DMBTR": "$24,500.00",
                "WRBTR": "$24,500.00",
                "WAERS": "USD",
            },
            {
                "BUKRS": "1000",
                "BELNR": "1900002002",
                "GJAHR": 2026,
                "BLDAT": "20260310",
                "BUDAT": "20260312",
                "USNAM": "SAP_USER02",
                "HKONT": "0000610000",
                "SHKZG": "S",
                "DMBTR": "$4,950.00",
                "WRBTR": "$4,950.00",
                "WAERS": "USD",
            },
        ],
    ),
    # 2) Oracle EBS General Ledger
    _make_dataset(
        dataset_name="acct_02_oracle_ebs_general_ledger",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="Oracle E-Business Suite GL_JE_HEADERS and GL_JE_LINES Audit Extract",
        rows=[
            {
                "JE_HEADER_ID": "ORA-JE-501",
                "JE_LINE_NUM": 1,
                "LEDGER_ID": 2021,
                "PERIOD_NAME": "MAR-26",
                "CODE_COMBINATION_ID": "01-100-1010-0000",
                "ENTERED_DR": 18200.00,
                "ENTERED_CR": 0.00,
                "CREATED_BY": "U_ANALYST",
                "APPROVED_BY": "U_ANALYST",
            },
            {
                "JE_HEADER_ID": "ORA-JE-501",
                "JE_LINE_NUM": 2,
                "LEDGER_ID": 2021,
                "PERIOD_NAME": "MAR-26",
                "CODE_COMBINATION_ID": "01-100-2020-0000",
                "ENTERED_DR": 0.00,
                "ENTERED_CR": 18200.00,
                "CREATED_BY": "U_ANALYST",
                "APPROVED_BY": "U_CONTROLLER",
            },
            {
                "JE_HEADER_ID": "ORA-JE-502",
                "JE_LINE_NUM": 1,
                "LEDGER_ID": 2021,
                "PERIOD_NAME": "MAR-26",
                "CODE_COMBINATION_ID": "01-200-6300-0000",
                "ENTERED_DR": 9800.00,
                "ENTERED_CR": 9800.00,
                "CREATED_BY": "U_CLERK",
                "APPROVED_BY": "U_CONTROLLER",
            },
        ],
    ),
    # 3) NetSuite Multi-Subsidiary Journal
    _make_dataset(
        dataset_name="acct_03_netsuite_multisubsidiary_journal",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="NetSuite Multi-Subsidiary FX Journal Lines",
        rows=[
            {
                "tranid": "NS-JE-801",
                "trandate": "2026-03-21",
                "postingperiod": "FY26-Q1-M3",
                "subsidiary": "US-Parent",
                "gl_account_no": "1100-AR",
                "debit_amount": 32000.00,
                "credit_amount": 0.00,
                "currency": "USD",
                "exchange_rate": 1.00,
            },
            {
                "tranid": "NS-JE-801",
                "trandate": "2026-03-21",
                "postingperiod": "FY26-Q1-M3",
                "subsidiary": "EU-GmbH",
                "gl_account_no": "4100-REV",
                "debit_amount": 0.00,
                "credit_amount": 32000.00,
                "currency": "EUR",
                "exchange_rate": 1.08,
            },
        ],
    ),
    # 4) QuickBooks SMB Ledger
    _make_dataset(
        dataset_name="acct_04_quickbooks_smb_ledger",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="QuickBooks Online SMB General Ledger Transaction Detail",
        rows=[
            {
                "TxnID": "QB-9901",
                "TxnType": "JournalEntry",
                "TxnDate": "2026-03-29",
                "RefNumber": "ADJ-301",
                "AccountRef": "6200-OfficeExpense",
                "DebitAmt": 4900.00,
                "CreditAmt": 0.00,
                "RunningBalance": 14900.00,
            },
            {
                "TxnID": "QB-9901",
                "TxnType": "JournalEntry",
                "TxnDate": "2026-03-29",
                "RefNumber": "ADJ-301",
                "AccountRef": "1000-Checking",
                "DebitAmt": 0.00,
                "CreditAmt": 4900.00,
                "RunningBalance": 85100.00,
            },
        ],
    ),
    # 5) AP Three-Way Match & Duplicate Invoices
    _make_dataset(
        dataset_name="acct_05_ap_three_way_match_duplicate_invoices",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="accounts_receivable_payable_and_reconciliation",
        description="Accounts Payable Three-Way Match (PO vs GRN vs Invoice) & Duplicate Audit",
        rows=[
            {
                "voucher_id": "VCH-501",
                "po_number": "PO-1001",
                "grn_number": "GRN-2001",
                "invoice_number": "INV-7701",
                "vendor_id": "VEND-88",
                "invoice_date": "2026-03-04",
                "po_amount": 14500.00,
                "grn_amount": 14500.00,
                "invoice_amount": 14500.00,
            },
            {
                "voucher_id": "VCH-502",
                "po_number": "PO-1001",
                "grn_number": "GRN-2001",
                "invoice_number": "INV-7701A",
                "vendor_id": "VEND-88",
                "invoice_date": "2026-03-05",
                "po_amount": 14500.00,
                "grn_amount": 14500.00,
                "invoice_amount": 14500.00,
            },
            {
                "voucher_id": "VCH-503",
                "po_number": "PO-1002",
                "grn_number": "GRN-2002",
                "invoice_number": "INV-7702",
                "vendor_id": "VEND-99",
                "invoice_date": "2026-03-08",
                "po_amount": 6000.00,
                "grn_amount": 6000.00,
                "invoice_amount": 7200.00,
            },
        ],
    ),
    # 6) AR Aging & CECL Bad Debt Provision
    _make_dataset(
        dataset_name="acct_06_ar_aging_and_cecl_bad_debt",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="accounts_receivable_payable_and_reconciliation",
        description="Accounts Receivable Aging Stratification & IFRS 9 / ASC 326 CECL Provision Matrix",
        rows=[
            {
                "customer_id": "CUST-401",
                "invoice_id": "AR-INV-101",
                "invoice_date": "2025-11-10",
                "due_date": "2025-12-10",
                "open_ar_balance": 45000.00,
                "aging_0_30": 0.00,
                "aging_31_60": 0.00,
                "aging_61_90": 15000.00,
                "aging_90_plus": 30000.00,
                "bad_debt_reserve": 12000.00,
            },
            {
                "customer_id": "CUST-402",
                "invoice_id": "AR-INV-102",
                "invoice_date": "2026-02-20",
                "due_date": "2026-03-22",
                "open_ar_balance": 22000.00,
                "aging_0_30": 22000.00,
                "aging_31_60": 0.00,
                "aging_61_90": 0.00,
                "aging_90_plus": 0.00,
                "bad_debt_reserve": 220.00,
            },
        ],
    ),
    # 7) Corporate Travel & Expense (T&E) Forensic Audit
    _make_dataset(
        dataset_name="acct_07_corporate_travel_expense_forensic_audit",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="Corporate T&E Split-Receipt & Self-Approval Forensic Audit",
        rows=[
            {
                "expense_report_id": "EXP-7001",
                "employee_id": "EMP-44",
                "approver_id": "EMP-44",
                "merchant_name": "Grand Hotel",
                "expense_date": "2026-02-01",
                "posting_date": "2026-03-14",
                "debit_expense_amt": 4980.00,
                "approval_threshold": 5000.00,
                "receipt_attached": 0,
            },
            {
                "expense_report_id": "EXP-7002",
                "employee_id": "EMP-45",
                "approver_id": "MGR-12",
                "merchant_name": "Delta Air",
                "expense_date": "2026-03-10",
                "posting_date": "2026-03-12",
                "debit_expense_amt": 840.00,
                "approval_threshold": 5000.00,
                "receipt_attached": 1,
            },
        ],
    ),
    # 8) Trial Balance & Intercompany Consolidation
    _make_dataset(
        dataset_name="acct_08_trial_balance_intercompany_consolidation",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="financial_statements_and_working_capital",
        description="Multi-Entity Trial Balance Tie-Out & Intercompany Elimination Schedule",
        rows=[
            {
                "entity_code": "ENT-US01",
                "gl_account": "1010-CASH",
                "coa_category": "Asset",
                "opening_balance": 500000.00,
                "period_debit": 140000.00,
                "period_credit": 90000.00,
                "ending_balance": 550000.00,
                "intercompany_flag": 0,
            },
            {
                "entity_code": "ENT-US01",
                "gl_account": "2100-IC-PAYABLE",
                "coa_category": "Liability",
                "opening_balance": 200000.00,
                "period_debit": 90000.00,
                "period_credit": 140000.00,
                "ending_balance": 250000.00,
                "intercompany_flag": 1,
            },
        ],
    ),
    # 9) Bank-to-Book Cash Reconciliation
    _make_dataset(
        dataset_name="acct_09_bank_to_book_cash_reconciliation",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="accounts_receivable_payable_and_reconciliation",
        description="Treasury Bank-to-Book Cash Reconciliation & Cut-Off Kiting Audit",
        rows=[
            {
                "recon_line_id": "REC-901",
                "gl_cash_account": "1010-MAIN-CASH",
                "bank_stmt_date": "2026-02-15",
                "gl_posting_date": "2026-03-15",
                "bank_stmt_amount": 250000.00,
                "gl_book_amount": 242000.00,
                "deposit_in_transit": 12000.00,
                "outstanding_check": 20000.00,
                "reconciling_variance": 0.00,
            },
            {
                "recon_line_id": "REC-902",
                "gl_cash_account": "1012-PAYROLL-CASH",
                "bank_stmt_date": "2026-03-31",
                "gl_posting_date": "2026-03-31",
                "bank_stmt_amount": 95000.00,
                "gl_book_amount": 100000.00,
                "deposit_in_transit": 0.00,
                "outstanding_check": 0.00,
                "reconciling_variance": -5000.00,
            },
        ],
    ),
    # 10) Fixed Asset Register & Depreciation
    _make_dataset(
        dataset_name="acct_10_fixed_asset_register_depreciation",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="Fixed Asset Sub-Ledger Capitalization & Accumulated Depreciation Schedule",
        rows=[
            {
                "asset_id": "FA-1001",
                "gl_asset_account": "1510-MACHINERY",
                "acquisition_date": "2025-01-15",
                "historical_cost_debit": 120000.00,
                "accumulated_depreciation_credit": 24000.00,
                "useful_life_months": 60,
                "monthly_depreciation_expense": 2000.00,
                "net_book_value": 96000.00,
            },
            {
                "asset_id": "FA-1002",
                "gl_asset_account": "1520-SERVERS",
                "acquisition_date": "2025-07-01",
                "historical_cost_debit": 60000.00,
                "accumulated_depreciation_credit": 15000.00,
                "useful_life_months": 36,
                "monthly_depreciation_expense": 1666.67,
                "net_book_value": 45000.00,
            },
        ],
    ),
    # 11) Beneish M-Score & SEC Accrual Quality
    _make_dataset(
        dataset_name="acct_11_beneish_m_score_sec_accrual_quality",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="financial_statements_and_working_capital",
        description="SEC 10-K Beneish M-Score 8-Variable Earnings Manipulation & TATA Panel",
        rows=[
            {
                "company_cik": "0001045810",
                "fiscal_period": "2025-FY",
                "dsri": 1.42,
                "gmi": 1.18,
                "aqi": 1.25,
                "sgi": 1.38,
                "depi": 1.04,
                "sgai": 0.98,
                "lvgi": 1.15,
                "tata": 0.085,
                "net_income": 18500000.00,
                "operating_cash_flow": 9200000.00,
                "beneish_m_score": -1.32,
            },
            {
                "company_cik": "0000789019",
                "fiscal_period": "2025-FY",
                "dsri": 1.01,
                "gmi": 1.00,
                "aqi": 0.99,
                "sgi": 1.12,
                "depi": 1.00,
                "sgai": 0.95,
                "lvgi": 0.98,
                "tata": -0.021,
                "net_income": 42000000.00,
                "operating_cash_flow": 48500000.00,
                "beneish_m_score": -2.48,
            },
        ],
    ),
    # 12) ASC 606 Revenue Recognition & Deferred Rollforward
    _make_dataset(
        dataset_name="acct_12_asc606_revenue_recognition_deferred_rollforward",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="ASC 606 / IFRS 15 Multi-Element Contract Revenue & Deferred Liability Schedule",
        rows=[
            {
                "contract_id": "ASC606-301",
                "gl_revenue_account": "4010-SAAS-REV",
                "invoice_date": "2026-01-01",
                "posting_date": "2026-03-31",
                "billed_deferred_revenue_cr": 90000.00,
                "recognized_revenue_cr": 30000.00,
                "contract_asset_dr": 120000.00,
                "ssp_allocation": 1.00,
            },
            {
                "contract_id": "ASC606-302",
                "gl_revenue_account": "4020-SERVICES-REV",
                "invoice_date": "2026-02-15",
                "posting_date": "2026-03-31",
                "billed_deferred_revenue_cr": 40000.00,
                "recognized_revenue_cr": 20000.00,
                "contract_asset_dr": 60000.00,
                "ssp_allocation": 0.85,
            },
        ],
    ),
    # 13) Payroll Clearing GL & Ghost Employee Audit
    _make_dataset(
        dataset_name="acct_13_payroll_clearing_gl_ghost_employee_audit",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="Payroll Clearing GL Tie-Out & SoD Ghost Employee Disbursement Audit",
        rows=[
            {
                "payroll_voucher_id": "PR-VCH-01",
                "employee_no": "EMP-9001",
                "gl_payroll_account": "6010-SALARIES",
                "posting_date": "2026-03-28",
                "gross_pay_debit": 12000.00,
                "tax_withholding_credit": 3600.00,
                "net_pay_credit": 8400.00,
                "created_by": "PR_ADMIN",
                "approved_by": "PR_ADMIN",
            },
            {
                "payroll_voucher_id": "PR-VCH-02",
                "employee_no": "EMP-9002",
                "gl_payroll_account": "6010-SALARIES",
                "posting_date": "2026-03-27",
                "gross_pay_debit": 10000.00,
                "tax_withholding_credit": 3000.00,
                "net_pay_credit": 7000.00,
                "created_by": "PR_CLERK",
                "approved_by": "HR_DIRECTOR",
            },
        ],
    ),
    # 14) Intercompany Transfer Pricing Ledger
    _make_dataset(
        dataset_name="acct_14_intercompany_transfer_pricing_ledger",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="Cross-Border Intercompany Transfer Pricing & FX Mirror Ledger",
        rows=[
            {
                "ic_voucher_id": "IC-2026-01",
                "sender_entity": "US-CORP",
                "receiver_entity": "IE-LTD",
                "gl_ic_account": "1350-IC-CLEARING",
                "transaction_currency": "EUR",
                "fx_rate": 1.08,
                "sender_debit_usd": 250000.00,
                "receiver_credit_usd": 250000.00,
                "markup_pct": 8.5,
            },
            {
                "ic_voucher_id": "IC-2026-02",
                "sender_entity": "US-CORP",
                "receiver_entity": "SG-PTE",
                "gl_ic_account": "1350-IC-CLEARING",
                "transaction_currency": "SGD",
                "fx_rate": 0.74,
                "sender_debit_usd": 180000.00,
                "receiver_credit_usd": 175000.00,
                "markup_pct": 12.0,
            },
        ],
    ),
    # 15) Procurement P-Card Benford Audit Ledger
    _make_dataset(
        dataset_name="acct_15_procurement_pcard_benford_audit_ledger",
        industry=IndustryType.ACCOUNTING,
        expected_sub_domain="general_ledger_and_journal_audit",
        description="Corporate Procurement Card (P-Card) Split-Limit & Benford Forensic Ledger",
        rows=[
            {
                "pcard_voucher_id": "PC-801",
                "gl_cost_center": "CC-410-MKT",
                "vendor_id": "VEND-PC-01",
                "effective_date": "2026-03-01",
                "posting_date": "2026-03-21",
                "debit_amount": 4950.00,
                "credit_amount": 4950.00,
                "created_by": "BUYER_01",
                "approved_by": "BUYER_01",
            },
            {
                "pcard_voucher_id": "PC-802",
                "gl_cost_center": "CC-410-MKT",
                "vendor_id": "VEND-PC-01",
                "effective_date": "2026-03-02",
                "posting_date": "2026-03-22",
                "debit_amount": 4950.00,
                "credit_amount": 4950.00,
                "created_by": "BUYER_01",
                "approved_by": "PROC_MGR",
            },
        ],
    ),
]


HEALTHCARE_SOTA_DATASETS: list[dict[str, Any]] = [
    # 16) PhysioNet ICU Early Sepsis
    _make_dataset(
        dataset_name="hc_01_physionet_icu_early_sepsis",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="icu_telemetry_and_sepsis_deterioration",
        description="PhysioNet / Computing in Cardiology ICU Bedside Early Sepsis Telemetry",
        rows=[
            {
                "patient_id": "ICU-PAT-01",
                "ICULOS": 14,
                "HR": 128,
                "O2Sat": 90,
                "Temp": 38.9,
                "SBP": 86,
                "MAP": 61,
                "DBP": 49,
                "Resp": 26,
                "Lactate": 3.8,
                "WBC": 17.4,
                "Creatinine": 1.9,
                "SepsisLabel": 1,
            },
            {
                "patient_id": "ICU-PAT-01",
                "ICULOS": 15,
                "HR": 84,
                "O2Sat": 98,
                "Temp": 37.1,
                "SBP": 120,
                "MAP": 88,
                "DBP": 72,
                "Resp": 16,
                "Lactate": None,
                "WBC": 9.1,
                "Creatinine": 0.9,
                "SepsisLabel": 0,
            },
        ],
    ),
    # 17) MIMIC-IV 30-Day Hospital Readmission
    _make_dataset(
        dataset_name="hc_02_mimic_iv_30d_hospital_readmission",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="clinical_outcomes_and_readmission",
        description="MIMIC-IV Inpatient Cohort 30-Day Readmission & LACE/Charlson Comorbidity",
        rows=[
            {
                "subject_id": 100101,
                "hadm_id": 200201,
                "admittime": "2026-01-05",
                "dischtime": "2026-01-14",
                "charlson_comorbidity_index": 5,
                "lace_score": 13,
                "los_days": 9,
                "ed_visits_6m": 3,
                "readmission_30d": 1,
            },
            {
                "subject_id": 100101,
                "hadm_id": 200299,
                "admittime": "2026-01-28",
                "dischtime": "2026-02-02",
                "charlson_comorbidity_index": 5,
                "lace_score": 14,
                "los_days": 5,
                "ed_visits_6m": 4,
                "readmission_30d": 1,
            },
        ],
    ),
    # 18) eICU APACHE-IV & SOFA Critical Care
    _make_dataset(
        dataset_name="hc_03_eicu_apache_iv_sofa_critical_care",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="icu_telemetry_and_sepsis_deterioration",
        description="eICU Collaborative Research Database APACHE-IV & SOFA Mortality Cohort",
        rows=[
            {
                "patientunitstayid": 3001,
                "subject_id": 5001,
                "apache_iv_score": 88,
                "sofa_score": 9,
                "gcs_score": 10,
                "HR": 116,
                "SBP": 92,
                "DBP": 56,
                "O2Sat": 91,
                "hospital_expire_flag": 1,
            },
            {
                "patientunitstayid": 3002,
                "subject_id": 5002,
                "apache_iv_score": 41,
                "sofa_score": 2,
                "gcs_score": 15,
                "HR": 76,
                "SBP": 124,
                "DBP": 78,
                "O2Sat": 98,
                "hospital_expire_flag": 0,
            },
        ],
    ),
    # 19) CMS Medicare Part B Provider Upcoding
    _make_dataset(
        dataset_name="hc_04_cms_medicare_part_b_provider_upcoding",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="medical_claims_and_billing_integrity",
        description="CMS Medicare Part B Carrier Claims E&M CPT Upcoding & Allowed>Billed Audit",
        rows=[
            {
                "claim_id": "CMS-B-101",
                "patient_id": "BEN-801",
                "npi": "1093847561",
                "hcpcs_code": "99215",
                "cpt_code": "99215",
                "billed_amount": 420.00,
                "allowed_amount": 510.00,
                "paid_amount": 510.00,
                "upcoding_flag": 1,
            },
            {
                "claim_id": "CMS-B-102",
                "patient_id": "BEN-802",
                "npi": "1093847561",
                "hcpcs_code": "99291",
                "cpt_code": "99291",
                "billed_amount": 950.00,
                "allowed_amount": 380.00,
                "paid_amount": 304.00,
                "upcoding_flag": 0,
            },
        ],
    ),
    # 20) Inpatient MS-DRG Severity & Claims Audit
    _make_dataset(
        dataset_name="hc_05_inpatient_ms_drg_severity_claims_audit",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="medical_claims_and_billing_integrity",
        description="Inpatient Prospective Payment System (IPPS) MS-DRG Complication Creep Claims",
        rows=[
            {
                "claim_id": "IPPS-201",
                "patient_id": "BEN-901",
                "attending_npi": "1887766554",
                "drg_code": "871",
                "icd10_principal_dx": "A41.9",
                "los_days": 8,
                "billed_amount": 68000.00,
                "allowed_amount": 18500.00,
                "paid_amount": 16200.00,
            },
            {
                "claim_id": "IPPS-202",
                "patient_id": "BEN-901",
                "attending_npi": "1887766554",
                "drg_code": "291",
                "icd10_principal_dx": "I50.23",
                "los_days": 6,
                "billed_amount": 44000.00,
                "allowed_amount": 12400.00,
                "paid_amount": 11000.00,
            },
        ],
    ),
    # 21) Oncology Kaplan-Meier & Cox Clinical Trial
    _make_dataset(
        dataset_name="hc_06_oncology_kaplan_meier_cox_clinical_trial",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="clinical_outcomes_and_readmission",
        description="Phase III Oncology Survival Trial with Right-Censoring & Lab Biomarkers",
        rows=[
            {
                "patient_id": "ONC-101",
                "encounter_id": "VISIT-1",
                "treatment_arm": "Immunotherapy_PD1",
                "ecog_status": 2,
                "tumor_stage": "IV",
                "survival_months": 14.5,
                "event_death_flag": 1,
                "censored_flag": 0,
                "Lactate": 2.4,
                "WBC": 13.2,
            },
            {
                "patient_id": "ONC-102",
                "encounter_id": "VISIT-2",
                "treatment_arm": "Standard_Chemo",
                "ecog_status": 1,
                "tumor_stage": "III",
                "survival_months": 28.0,
                "event_death_flag": 0,
                "censored_flag": 1,
                "Lactate": None,
                "WBC": 6.8,
            },
        ],
    ),
    # 22) Pharmacy PBM Opioid MME Claims
    _make_dataset(
        dataset_name="hc_07_pharmacy_pbm_opioid_mme_claims",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="medical_claims_and_billing_integrity",
        description="Pharmacy Benefit Manager (PBM) NDC Claims & Morphine Milligram Equivalent (MME) Audit",
        rows=[
            {
                "rx_claim_id": "RX-7001",
                "patient_id": "PAT-RX-01",
                "prescriber_npi": "1445566778",
                "ndc_code": "00406-0523-01",
                "days_supply": 30,
                "daily_mme_dose": 120.0,
                "billed_amount": 310.00,
                "allowed_amount": 180.00,
                "paid_amount": 150.00,
            },
            {
                "rx_claim_id": "RX-7002",
                "patient_id": "PAT-RX-01",
                "prescriber_npi": "1445566778",
                "ndc_code": "00406-0523-01",
                "days_supply": 30,
                "daily_mme_dose": 95.0,
                "billed_amount": 260.00,
                "allowed_amount": 160.00,
                "paid_amount": 130.00,
            },
        ],
    ),
    # 23) Emergency Department (ED) Triage & Acuity
    _make_dataset(
        dataset_name="hc_08_emergency_department_triage_acuity",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="icu_telemetry_and_sepsis_deterioration",
        description="Emergency Department ESI Triage Level, Vital Signs & Door-to-Doctor Flow",
        rows=[
            {
                "encounter_id": "ED-401",
                "patient_id": "PAT-ED-01",
                "esi_triage_level": 1,
                "door_to_doc_min": 8.0,
                "HR": 132,
                "SBP": 88,
                "DBP": 52,
                "Resp": 28,
                "O2Sat": 89,
                "Temp": 39.1,
                "lwbs_outcome": 0,
            },
            {
                "encounter_id": "ED-402",
                "patient_id": "PAT-ED-02",
                "esi_triage_level": 4,
                "door_to_doc_min": 75.0,
                "HR": 78,
                "SBP": 122,
                "DBP": 76,
                "Resp": 16,
                "O2Sat": 99,
                "Temp": 36.8,
                "lwbs_outcome": 1,
            },
        ],
    ),
    # 24) Chronic Kidney Disease (CKD) Longitudinal EHR
    _make_dataset(
        dataset_name="hc_09_chronic_kidney_disease_longitudinal_ehr",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="icu_telemetry_and_sepsis_deterioration",
        description="Nephrology CKD eGFR Trajectory, Creatinine/UACR Panels & ESRD Progression",
        rows=[
            {
                "patient_id": "CKD-301",
                "encounter_id": "NEPH-01",
                "egfr_value": 24.5,
                "Creatinine": 2.9,
                "uacr_mg_g": 420.0,
                "hba1c_pct": 8.4,
                "SBP": 148,
                "DBP": 92,
                "esrd_outcome": 1,
            },
            {
                "patient_id": "CKD-301",
                "encounter_id": "NEPH-02",
                "egfr_value": 19.0,
                "Creatinine": 3.5,
                "uacr_mg_g": 580.0,
                "hba1c_pct": 8.7,
                "SBP": 154,
                "DBP": 96,
                "esrd_outcome": 1,
            },
        ],
    ),
    # 25) NSQIP Surgical Site Infection Perioperative
    _make_dataset(
        dataset_name="hc_10_nsqip_surgical_site_infection_perioperative",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="icu_telemetry_and_sepsis_deterioration",
        description="ACS NSQIP Perioperative Vital Instability, ASA Class & 30-Day SSI Outcome",
        rows=[
            {
                "case_id": "SURG-501",
                "patient_id": "PAT-SURG-01",
                "cpt_code": "44140",
                "icd10_code": "K57.32",
                "asa_class": 4,
                "operative_duration_min": 245.0,
                "HR": 114,
                "SBP": 94,
                "WBC": 16.2,
                "Lactate": 2.9,
                "ssi_30d_outcome": 1,
            },
            {
                "case_id": "SURG-502",
                "patient_id": "PAT-SURG-02",
                "cpt_code": "47562",
                "icd10_code": "K80.20",
                "asa_class": 2,
                "operative_duration_min": 68.0,
                "HR": 74,
                "SBP": 120,
                "WBC": 7.4,
                "Lactate": None,
                "ssi_30d_outcome": 0,
            },
        ],
    ),
    # 26) Behavioral Health PHQ-9 & Crisis Readmission
    _make_dataset(
        dataset_name="hc_11_behavioral_health_phq9_crisis_readmission",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="clinical_outcomes_and_readmission",
        description="Inpatient Psychiatric PHQ-9 / GAD-7 Severity & 30-Day Crisis Readmission",
        rows=[
            {
                "encounter_id": "PSY-101",
                "patient_id": "PAT-PSY-01",
                "icd10_dx": "F33.2",
                "intake_phq9_score": 23,
                "followup_phq9_score": 18,
                "gad7_score": 17,
                "los_days": 11,
                "readmission_30d": 1,
            },
            {
                "encounter_id": "PSY-102",
                "patient_id": "PAT-PSY-01",
                "icd10_dx": "F33.2",
                "intake_phq9_score": 21,
                "followup_phq9_score": 12,
                "gad7_score": 11,
                "los_days": 7,
                "readmission_30d": 0,
            },
        ],
    ),
    # 27) Radiology AI Critical Finding & Turnaround
    _make_dataset(
        dataset_name="hc_12_radiology_ai_critical_finding_turnaround",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="medical_claims_and_billing_integrity",
        description="Radiology PACS/RIS Critical Stroke/PE AI Triage & CPT Procedure Turnaround",
        rows=[
            {
                "accession_id": "RAD-901",
                "patient_id": "PAT-RAD-01",
                "encounter_id": "ED-901",
                "cpt_code": "71275",
                "modality_ct_mri": "CT_Angio_Chest",
                "ai_critical_prob": 0.94,
                "read_turnaround_min": 12.5,
                "critical_outcome_flag": 1,
            },
            {
                "accession_id": "RAD-902",
                "patient_id": "PAT-RAD-01",
                "encounter_id": "ED-902",
                "cpt_code": "70450",
                "modality_ct_mri": "CT_Head",
                "ai_critical_prob": 0.08,
                "read_turnaround_min": 42.0,
                "critical_outcome_flag": 0,
            },
        ],
    ),
    # 28) NICU Neonatal Sepsis & Vital Surveillance
    _make_dataset(
        dataset_name="hc_13_nicu_neonatal_sepsis_vital_surveillance",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="icu_telemetry_and_sepsis_deterioration",
        description="NICU Premature Infant Vital Sign Surveillance & Late-Onset Sepsis",
        rows=[
            {
                "patient_id": "NICU-01",
                "icustay_id": "NICU-STAY-1",
                "gestational_age_weeks": 28.5,
                "birth_weight_g": 1120,
                "HR": 178,
                "O2Sat": 88,
                "Temp": 38.4,
                "Resp": 64,
                "WBC": 21.0,
                "Lactate": 3.5,
                "SepsisLabel": 1,
            },
            {
                "patient_id": "NICU-02",
                "icustay_id": "NICU-STAY-2",
                "gestational_age_weeks": 35.0,
                "birth_weight_g": 2450,
                "HR": 142,
                "O2Sat": 97,
                "Temp": 36.9,
                "Resp": 42,
                "WBC": 10.5,
                "Lactate": None,
                "SepsisLabel": 0,
            },
        ],
    ),
    # 29) Skilled Nursing (SNF) OASIS 30-Day Readmission
    _make_dataset(
        dataset_name="hc_14_skilled_nursing_snf_oasis_readmission",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="clinical_outcomes_and_readmission",
        description="Post-Acute Skilled Nursing Facility (SNF) LACE/ADL Fall Risk & Hospital Readmission",
        rows=[
            {
                "episode_id": "SNF-301",
                "patient_id": "PAT-SNF-01",
                "hadm_id": "HADM-701",
                "charlson_index": 6,
                "lace_score": 14,
                "adl_score": 18,
                "fall_risk_score": 16,
                "los_days": 21,
                "readmission_30d": 1,
            },
            {
                "episode_id": "SNF-302",
                "patient_id": "PAT-SNF-01",
                "hadm_id": "HADM-702",
                "charlson_index": 6,
                "lace_score": 12,
                "adl_score": 14,
                "fall_risk_score": 12,
                "los_days": 14,
                "readmission_30d": 0,
            },
        ],
    ),
    # 30) Clinical Lab Hemolysis & Critical Troponin
    _make_dataset(
        dataset_name="hc_15_clinical_lab_hemolysis_critical_troponin",
        industry=IndustryType.HEALTHCARE,
        expected_sub_domain="icu_telemetry_and_sepsis_deterioration",
        description="Core Clinical Lab Troponin/Lactate Critical Value & Specimen Hemolysis Audit",
        rows=[
            {
                "specimen_id": "SPEC-101",
                "patient_id": "PAT-LAB-01",
                "encounter_id": "ENC-LAB-01",
                "Troponin": 1.85,
                "Lactate": 4.1,
                "Creatinine": 2.4,
                "WBC": 15.8,
                "potassium_mmol": 6.4,
                "hemolysis_index": 320.0,
                "critical_outcome": 1,
            },
            {
                "specimen_id": "SPEC-102",
                "patient_id": "PAT-LAB-02",
                "encounter_id": "ENC-LAB-02",
                "Troponin": None,
                "Lactate": 1.1,
                "Creatinine": 0.9,
                "WBC": 7.2,
                "potassium_mmol": 4.1,
                "hemolysis_index": 15.0,
                "critical_outcome": 0,
            },
        ],
    ),
]


def test_accounting_15_sota_datasets_catalog_completeness() -> None:
    """Ensure exactly 15 distinct Accounting SOTA datasets are exported."""
    assert len(ACCOUNTING_SOTA_DATASETS) == 15
    names = [d["dataset_name"] for d in ACCOUNTING_SOTA_DATASETS]
    assert len(set(names)) == 15


def test_healthcare_15_sota_datasets_catalog_completeness() -> None:
    """Ensure exactly 15 distinct Healthcare SOTA datasets are exported."""
    assert len(HEALTHCARE_SOTA_DATASETS) == 15
    names = [d["dataset_name"] for d in HEALTHCARE_SOTA_DATASETS]
    assert len(set(names)) == 15


@pytest.mark.parametrize(
    "dataset_spec",
    ACCOUNTING_SOTA_DATASETS,
    ids=[d["dataset_name"] for d in ACCOUNTING_SOTA_DATASETS],
)
def test_accounting_15_sota_datasets_end_to_end(dataset_spec: dict[str, Any]) -> None:
    """Verify 100% routing accuracy, field guidance, quality gates, and >=2 quantitative findings across all 15 Accounting datasets."""
    harness = AccountingHarness()
    orchestrator = HarnessOrchestrator()

    rows = dataset_spec["rows"]
    profile = profile_tabular_data(dataset_spec["dataset_name"], rows)
    assert harness.detect_affinity(profile) >= 0.65

    domain_findings = harness.compute_real_data_findings(profile, sample_rows=rows)
    assert len(domain_findings) >= 2

    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=dataset_spec["dataset_name"], rows=rows)
    )
    assert resp.routing_decision.primary_industry == IndustryType.ACCOUNTING
    assert resp.primary_harness.industry == IndustryType.ACCOUNTING
    assert resp.primary_harness.sub_domain in ACCOUNTING_SUB_DOMAINS
    assert len(resp.primary_harness.real_data_findings) >= 2
    assert len(resp.primary_harness.analysis_angles) == 6
    assert len(resp.primary_harness.quality_gates) >= 6


@pytest.mark.parametrize(
    "dataset_spec",
    HEALTHCARE_SOTA_DATASETS,
    ids=[d["dataset_name"] for d in HEALTHCARE_SOTA_DATASETS],
)
def test_healthcare_15_sota_datasets_end_to_end(dataset_spec: dict[str, Any]) -> None:
    """Verify 100% routing accuracy, field guidance, quality gates, and >=2 quantitative findings across all 15 Healthcare datasets."""
    harness = HealthcareHarness()
    orchestrator = HarnessOrchestrator()

    rows = dataset_spec["rows"]
    profile = profile_tabular_data(dataset_spec["dataset_name"], rows)
    assert harness.detect_affinity(profile) >= 0.65

    domain_findings = harness.compute_real_data_findings(profile, sample_rows=rows)
    assert len(domain_findings) >= 2

    resp = orchestrator.orchestrate(
        OrchestrationRequest(dataset_name=dataset_spec["dataset_name"], rows=rows)
    )
    assert resp.routing_decision.primary_industry == IndustryType.HEALTHCARE
    assert resp.primary_harness.industry == IndustryType.HEALTHCARE
    assert resp.primary_harness.sub_domain in HEALTHCARE_SUB_DOMAINS
    assert len(resp.primary_harness.real_data_findings) >= 2
    assert len(resp.primary_harness.analysis_angles) == 6
    assert len(resp.primary_harness.quality_gates) >= 6
