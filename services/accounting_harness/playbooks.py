"""Deep domain playbooks for Accounting, Forensic Audit, and Corporate Finance data analysis.

Covers three core accounting & finance sub-domains:
1. general_ledger_and_journal_audit
2. accounts_receivable_payable_and_reconciliation
3. financial_statements_and_working_capital
"""

from __future__ import annotations

import math
from typing import Any

# Exact Benford's Law first-digit expected probabilities: P(d) = log10(1 + 1/d) for d in 1..9
BENFORD_FIRST_DIGIT_PROBS: dict[int, float] = {
    d: round(math.log10(1.0 + 1.0 / d), 6) for d in range(1, 10)
}

# Exact Benford's Law first-two-digit expected probabilities: P(d) = log10(1 + 1/d) for d in 10..99
# (Nigrini first-two-digit MAD nonconformity critical value: > 0.0022)
BENFORD_FIRST_TWO_DIGIT_PROBS: dict[int, float] = {
    d: round(math.log10(1.0 + 1.0 / d), 6) for d in range(10, 100)
}

ACCOUNTING_SUB_DOMAINS: tuple[str, ...] = (
    "general_ledger_and_journal_audit",
    "accounts_receivable_payable_and_reconciliation",
    "financial_statements_and_working_capital",
)

SUB_DOMAIN_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "general_ledger_and_journal_audit": {
        "sub_domain": "general_ledger_and_journal_audit",
        "title": "General Ledger (GL) & Forensic Journal Entry (JE) Audit",
        "standards_and_frameworks": [
            "PCAOB AS 2401 / AICPA AU-C 240 (Consideration of Fraud in a Financial Statement Audit)",
            "ISA 240 & AICPA Audit Data Standard (ADS) for General Ledger",
            "SOX Section 404 Internal Controls over Financial Reporting (ICFR)",
            "Nigrini Benford's Law Forensic Digital Analysis",
        ],
        "core_invariants": [
            "Global Double-Entry Invariant: Sum(Debits) == Sum(Credits) across the entire dataset within floating-point rounding tolerance (<= 0.01).",
            "Voucher-Level Balance Invariant: Every distinct Journal Entry / Voucher ID (je_id / voucher_id) must net to zero: Sum(Debit - Credit) == 0 per document.",
            "Chart of Accounts (CoA) Roll-up Invariant: Sub-ledger postings must map to a valid, active GL Account code with a consistent normal balance side (Debit for Assets/Expenses, Credit for Liabilities/Equity/Revenue).",
            "Period Cut-Off Invariant: Posting Date fiscal period must match Effective/Document Date fiscal period unless explicitly flagged as a prior-period or reversing accrual adjustment.",
        ],
        "forensic_tests": [
            {
                "test_id": "je_benford_first_digit",
                "name": "Benford's Law First-Digit & First-Two-Digit Conformity Test",
                "formula": "P(d) = log10(1 + 1/d), MAD = sum(|actual_p(d) - expected_p(d)|) / k (k=9 first-digit, k=90 first-two-digit)",
                "thresholds": {
                    "close_conformity_mad": 0.006,
                    "acceptable_conformity_mad": 0.012,
                    "marginally_acceptable_mad": 0.015,
                    "non_conformity_mad": "> 0.015",
                    "first_two_digit_nonconformity_mad": "> 0.0022",
                    "minimum_reliable_sample": "n >= 100 (digit tests are report-only below; chi-square is reported-only at all n)",
                },
                "expected_distribution": BENFORD_FIRST_DIGIT_PROBS,
                "risk_signal": "Excess leading 4s/9s (threshold dodging) or round-number clustering indicates fabricated or split manual entries.",
            },
            {
                "test_id": "je_rare_accounts_and_rare_users",
                "name": "ISA 240 ¶A44 Rare-Account & Rare-User Posting Test + Composite JE Risk Score",
                "formula": "posting_frequency(gl_account) or posting_frequency(created_by) in the low tail of the population, PLUS additive per-voucher risk score: sod=35, rare_account=25, rare_user=20, weekend=20, backdated=20, round_amount=15",
                "risk_signal": "Fraudulent journal entries characteristically post to seldom-used accounts by individuals who do not normally make journal entries (ISA 240 ¶A44(a)-(b)); rank the top-10 composite-score vouchers for substantive testing.",
            },
            {
                "test_id": "je_sod_and_user_override",
                "name": "Segregation of Duties (SoD) & Executive Override Test",
                "formula": "created_by == approved_by OR user_role in ('CFO', 'Controller', 'IT_Admin')",
                "risk_signal": "Single actor both initiating and approving a manual journal entry bypasses SOX 404 preventative controls.",
            },
            {
                "test_id": "je_off_hours_and_backdating",
                "name": "Weekend, Holiday, Off-Hours & Backdated Posting Audit",
                "formula": "weekday(posting_date) in (Saturday, Sunday) OR (posting_date - effective_date).days > 15",
                "risk_signal": "Manual adjustments posted late at night, on weekends, or backdated across fiscal period boundaries to manage earnings.",
            },
            {
                "test_id": "je_round_numbers_and_split_thresholds",
                "name": "Round-Number & Approval-Threshold Split Detection",
                "formula": "amount % 1000 == 0 OR amount in [0.90 * limit, 0.999 * limit] grouped by (created_by, gl_account, date_window)",
                "risk_signal": "Multiple postings just under authorization limits (e.g., $4,950 under a $5,000 limit) or pure round-dollar plug entries.",
            },
        ],
        "key_kpis": [
            "Net Debit-Credit Imbalance ($ and % of Total Volume)",
            "Unbalanced Voucher Count",
            "Benford First-Digit Mean Absolute Deviation (MAD) & Chi-Square Statistic",
            "Manual vs Automated JE Ratio (% count and % dollar volume)",
            "Segregation of Duties (SoD) Violation Rate",
            "Post-Close / Backdated Entry Lag (Days between Effective Date and Posting Date)",
            "Round-Dollar & Below-Threshold Split Entry Concentration",
        ],
        "workflow_steps": [
            "Validate schema completeness: confirm presence of Voucher/JE ID, GL Account, Debit/Credit or signed Amount, Currency, Posting Date, Effective Date, and User/Approver IDs.",
            "Normalize multi-currency transactions to functional/reporting currency using transaction-date FX rates before any monetary aggregation.",
            "Execute Double-Entry Completeness Tie-Out: verify global Sum(Debits) == Sum(Credits) and check per-voucher balance integrity.",
            "Run Forensic Journal Entry Profiling: test line-item magnitudes against Benford's Law (first-digit MAD & Chi-Square), isolate round-number plugs, and detect split transactions below approval thresholds.",
            "Audit Internal Controls & Timing: flag Segregation of Duties (created_by == approved_by) violations, weekend/off-hours manual postings, and backdated period-end cut-off lags.",
            "Rank high-risk journal entries by composite forensic score for audit sampling and substantive voucher testing.",
        ],
    },
    "accounts_receivable_payable_and_reconciliation": {
        "sub_domain": "accounts_receivable_payable_and_reconciliation",
        "title": "Accounts Receivable (AR), Accounts Payable (AP) & Sub-Ledger Reconciliation",
        "standards_and_frameworks": [
            "IFRS 9 / ASC 326 (Current Expected Credit Losses - CECL Provision Matrix)",
            "ASC 606 / IFRS 15 (Revenue Recognition & Contract Receivables)",
            "ACFE (Association of Certified Fraud Examiners) Billing & Disbursement Fraud Taxonomy",
            "COSO Three-Way Match & Procure-to-Pay (P2P) Control Framework",
        ],
        "core_invariants": [
            "Sub-Ledger to GL Control Invariant: Sum(Open AR/AP Invoice Balances) must reconcile exactly to the Trial Balance AR/AP Control Account balance.",
            "Three-Way Match Invariant: Approved Vendor Invoice amount and quantity must not exceed Purchase Order (PO) authorization and Goods Receipt (GR) quantity beyond contract tolerance.",
            "Invoice Uniqueness Invariant: Each (vendor_id, invoice_number) pair must represent a single economic obligation; reversals and credit memos must preserve net balance parity.",
            "Aging Bucket Partition Invariant: Every open receivable/payable item must fall into exactly one mutually exclusive aging bucket (Current, 1-30, 31-60, 61-90, 90+ days past due).",
        ],
        "forensic_tests": [
            {
                "test_id": "ap_duplicate_invoice_fuzzy",
                "name": "Exact & Fuzzy Duplicate Vendor Invoice Detection",
                "formula": "Same (vendor_id, abs(amount)) within |invoice_date_1 - invoice_date_2| <= 7 days OR normalized Levenshtein(invoice_no_1, invoice_no_2) <= 1 (e.g., INV-1001 vs INV-1001A or O/0 swap)",
                "risk_signal": "Double disbursement due to OCR misreads, resubmitted invoices, or shell-vendor billing fraud.",
            },
            {
                "test_id": "ar_ap_aging_and_cecl",
                "name": "AR/AP Aging Stratification & Bad-Debt Roll-Rate Audit",
                "formula": "Buckets: [0-30, 31-60, 61-90, 90+ days]; DSO = (Ending AR / Credit Sales) * Period_Days; DPO = (Ending AP / COGS) * Period_Days",
                "risk_signal": "Deteriorating 61-90 and 90+ day AR buckets without proportional bad-debt allowance increases signals overstated net receivables.",
            },
            {
                "test_id": "p2p_three_way_match_variance",
                "name": "Three-Way Match (PO vs GR vs Invoice) Exception Audit",
                "formula": "|invoice_unit_price - po_unit_price| / po_unit_price > tolerance OR billed_qty > received_qty",
                "risk_signal": "Unapproved price creep, phantom goods billing, or bypassed receiving controls.",
            },
            {
                "test_id": "bank_to_book_reconciliation",
                "name": "Bank-to-Book Cash Reconciliation & Cut-Off Kiting Check",
                "formula": "Book_Balance + Deposits_in_Transit - Outstanding_Checks == Bank_Statement_Balance",
                "risk_signal": "Stale reconciling items (> 30 days) or unrecorded inter-bank transfers around period-end indicative of cash kiting.",
            },
        ],
        "key_kpis": [
            "Aging Bucket Distribution (% and $ in Current, 0-30, 31-60, 61-90, 90+ Days)",
            "Days Sales Outstanding (DSO) & Collection Effectiveness Index (CEI)",
            "Days Payable Outstanding (DPO) & Early Payment Discount Capture Rate",
            "Duplicate Invoice Exposure ($ and Suspected Pair Count)",
            "Three-Way Match Exception Rate (% of Invoices with PO/GR Variance)",
            "Unreconciled Bank-to-Book Variance ($ and Age of Clearing Items)",
        ],
        "workflow_steps": [
            "Reconcile AR/AP sub-ledger total open balances against General Ledger control accounts and verify currency normalization.",
            "Stratify open items into standard aging buckets (Current, 0-30, 31-60, 61-90, 90+ days) based on Due Date and Document Date.",
            "Compute working capital velocity metrics: Days Sales Outstanding (DSO), Days Payable Outstanding (DPO), and customer/vendor concentration (Top 10 share).",
            "Run Duplicate Invoice & Disbursement Forensics: check exact and fuzzy matches on (vendor_id, abs(amount), invoice_date window, normalized invoice_number).",
            "Audit Three-Way Match (PO vs Goods Receipt vs Invoice) and Bank-to-Book clearing items for stale or unmatched exceptions.",
            "Evaluate bad-debt allowance adequacy (IFRS 9 / ASC 326 CECL) against historical roll rates in 60+ and 90+ day buckets.",
        ],
    },
    "financial_statements_and_working_capital": {
        "sub_domain": "financial_statements_and_working_capital",
        "title": "Financial Statement Tie-Out, Working Capital & Earnings Quality Analysis",
        "standards_and_frameworks": [
            "US GAAP (ASC 205-230) & IFRS (IAS 1 / IAS 7 Statement of Cash Flows)",
            "Beneish M-Score Earnings Manipulation Forensic Model",
            "Altman Z-Score & Corporate Liquidity / Covenant Compliance Analytics",
            "FP&A Gross-to-Net Margin Bridge & Cash Conversion Cycle (CCC) Framework",
        ],
        "core_invariants": [
            "Fundamental Accounting Equation: Total Assets == Total Liabilities + Stockholders' Equity across all reporting periods.",
            "Trial Balance Tie-Out: Sum(Ending Trial Balance Debits) == Sum(Ending Trial Balance Credits), and Net Income flows cleanly into Retained Earnings.",
            "Cash Flow Articulation Invariant: Operating Cash Flow (CFO) + Investing Cash Flow (CFI) + Financing Cash Flow (CFF) + FX Effect == Change in Cash & Equivalents on Balance Sheet.",
            "Sign Convention Consistency Invariant: Credits (Revenue/Liabilities/Equity) and Debits (Expenses/Assets) must follow a uniform representation before computing margin bridges.",
        ],
        "forensic_tests": [
            {
                "test_id": "beneish_m_score_accrual_quality",
                "name": "Beneish M-Score & Total Accruals to Total Assets (TATA) Audit",
                "formula": "TATA = (Net_Income - Operating_Cash_Flow) / Total_Assets; DSRI = (AR_t / Sales_t) / (AR_{t-1} / Sales_{t-1}); M-Score > -1.78 threshold",
                "risk_signal": "Net Income significantly exceeding Operating Cash Flow alongside rising DSRI (Days Sales in Receivables Index) signals aggressive revenue recognition or channel stuffing.",
            },
            {
                "test_id": "working_capital_ccc_bridge",
                "name": "Cash Conversion Cycle (CCC) & Liquidity Stress Test",
                "formula": "CCC = DSO + DIO - DPO; Net_Working_Capital = (Current_Assets - Cash) - (Current_Liabilities - Short_Term_Debt)",
                "risk_signal": "Expanding CCC driven by inventory build-up (DIO spike) or uncollected receivables (DSO spike) traps operating cash despite positive EBITDA.",
            },
            {
                "test_id": "margin_waterfall_and_ebitda_bridge",
                "name": "Gross / Operating / EBITDA Margin Waterfall & One-Off Add-Back Audit",
                "formula": "Gross_Margin = (Revenue - COGS) / Revenue; Operating_Margin = EBIT / Revenue; Adjusted_EBITDA_Gap = (Adj_EBITDA - GAAP_EBITDA) / GAAP_EBITDA",
                "risk_signal": "Recurring operating expenses misclassified as 'non-recurring restructuring/one-off adjustments' to inflate Adjusted EBITDA.",
            },
        ],
        "key_kpis": [
            "Trial Balance & Balance Sheet Equation Discrepancy ($ Assets - [Liabilities + Equity])",
            "Gross Margin %, Operating (EBIT) Margin %, EBITDA Margin %, Net Profit Margin %",
            "Cash Conversion Cycle (CCC = DSO + DIO - DPO in Days)",
            "Total Accruals to Total Assets (TATA) & Cash Realization Ratio (CFO / Net Income)",
            "Beneish M-Score Component Indices (DSRI, GMI, AQI, SGI, TATA)",
            "Current Ratio, Quick (Acid-Test) Ratio & Net Debt / EBITDA Leverage",
        ],
        "workflow_steps": [
            "Verify Trial Balance and Balance Sheet equation integrity (Assets == Liabilities + Equity) and standardize Debit/Credit sign conventions.",
            "Articulate the 3-statement link: reconcile Net Income to Retained Earnings and verify Cash Flow Statement change in cash against Balance Sheet cash.",
            "Build the P&L Profitability Bridge: decompose Revenue -> Gross Profit -> EBIT -> EBITDA -> Net Income across periods and cost centers.",
            "Analyze Working Capital & Liquidity: compute DSO, DIO, DPO, Cash Conversion Cycle (CCC), Current Ratio, and Quick Ratio.",
            "Perform Earnings Quality & Accrual Forensics: calculate Total Accruals to Total Assets (TATA), Operating Cash Flow to Net Income conversion, and Beneish M-Score indices.",
            "Highlight structural margin shifts, non-GAAP adjustment anomalies, and working capital cash traps for executive review.",
        ],
    },
}


def get_sub_domain_playbook(sub_domain: str) -> dict[str, Any]:
    """Return the playbook dictionary for a specific accounting sub-domain."""
    if sub_domain in SUB_DOMAIN_PLAYBOOKS:
        return SUB_DOMAIN_PLAYBOOKS[sub_domain]
    return SUB_DOMAIN_PLAYBOOKS["general_ledger_and_journal_audit"]


def get_all_playbooks() -> dict[str, dict[str, Any]]:
    """Return all accounting, forensic audit, and corporate finance playbooks."""
    return dict(SUB_DOMAIN_PLAYBOOKS)
