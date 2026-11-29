# Competition Notebooks & Industry Domain Playbooks Blueprint

> **Purpose**: Authoritative domain engineering and exploratory data analysis (EDA) reference for the **Multi-Industry AI Agent Data Analysis Harness**. This document distills winning methodologies from Kaggle / DrivenData Grandmaster solutions and institutional quantitative playbooks (Basel III/IV, IFRS 9, PCAOB/ISA Forensic Audit, and Econometric Time-Series Forecasting) into deterministic rules for `services/banking_harness`, `services/accounting_harness`, and `services/timeseries_harness`.

---

## Executive Summary: Why Generic AI Data Agents Fail Without Domain Harnesses

Generic LLM data analysis pipelines treat every tabular dataset as an i.i.d. (independent and identically distributed) matrix: they run `df.describe()`, compute Pearson correlations, impute nulls with column means, and apply random $K$-Fold cross-validation. Across regulated and sequential industries, this default behavior introduces catastrophic errors:

| Industry Domain | Generic AI Agent Failure Mode | Grandmaster & Institutional Playbook Standard |
| :--- | :--- | :--- |
| **Banking & Financial Services** | Includes post-default recovery columns (`recovery_amount`, `charge_off_date`) as predictors (target leakage); applies random $K$-Fold across multi-statement customer histories; optimizes ROC-AUC on 0.1% fraud datasets; mean-imputes bureau nulls that actually encode "Thin-File / No Credit History". | Enforces strict post-event column quarantine; groups customer panels via `GroupKFold` + Out-of-Time (OOT) splits; evaluates Weight of Evidence ($\text{WoE}$), Information Value ($\text{IV}$), and Population Stability Index ($\text{PSI}$); engineers velocity/after-pay ratios and synthetic client `UID` graphs; aligns metrics to $\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$ and PR-AUC / $\text{Recall}@k\%$. |
| **Accounting, Audit & Corporate Finance** | Treats General Ledger (GL) debits and credits as unconstrained floats without checking double-entry balance invariants ($\sum \text{DR} = \sum \text{CR}$); aggregates multi-currency rows without FX normalization; ignores `created_by == approved_by` Segregation of Duties (SoD) violations; misses fuzzy duplicate vendor invoices. | Enforces zero-tolerance Trial Balance & voucher-level double-entry tie-outs first; runs Benford's Law first/second-digit conformity ($\chi^2$ & Mean Absolute Deviation); flags weekend/holiday/off-hours and backdated postings (`posting_date - document_date`); executes Levenshtein/Jaro-Winkler fuzzy duplicate invoice detection; audits AR/AP aging, Cash Conversion Cycle ($\text{CCC}$), and Beneish M-Score accrual quality. |
| **Time-Series & Forecasting** | Shuffles timestamps in random $K$-Fold (severe lookahead leakage); uses unlagged concurrent exogenous variables not known at forecast origin $t_0$; divides by zero using MAPE on intermittent/zero-inflated retail demand; fits regressions on non-stationary random walks without testing unit roots. | Enforces strict chronological order and $(entity\_id, timestamp)$ uniqueness; diagnoses stationarity via joint **ADF + KPSS** decision matrices; separates known-in-advance covariates from historical observed covariates (lagged by $\ge H$); applies multi-seasonal STL & Fourier decomposition; optimizes LightGBM with Tweedie objective (`tweedie_variance_power=1.1`) and scale-free metrics ($\text{MASE}, \text{RMSSE}, \text{WAPE}$); reconciles hierarchies via Minimum Trace ($\text{MinT}$). |

---

## Domain 1: Banking & Financial Services Playbook

### 1.1 Sub-Domain Taxonomy & Benchmarks
1. **`credit_risk_and_default`**: Consumer & corporate credit scoring, card default, mortgage/installment underwriting, Basel III / IFRS 9 Expected Credit Loss ($\text{ECL}$) modeling.
   - *Reference Competitions*: **American Express - Default Prediction** (Kaggle, 2022), **Home Credit Default Risk** (Kaggle, 2018), **Give Me Some Credit**.
2. **`transaction_fraud_and_aml`**: Card-not-present (CNP) payment fraud, account takeover (ATO), Anti-Money Laundering (AML) structuring/smurfing detection.
   - *Reference Competitions*: **IEEE-CIS Fraud Detection** (Kaggle, 2019), **PaySim Mobile Money Fraud**.
3. **`loan_portfolio_and_deposits`**: Net Interest Margin ($\text{NIM}$) optimization, Non-Performing Loan ($\text{NPL}$) vintage roll-rate migration matrices, prepayment/early-redemption and deposit churn modeling.

---

### 1.2 What is Critical (Mandatory Fields, Mathematical Invariants & Checks)

| Field Category | Canonical Column Patterns | Criticality | Domain Invariant & Handling Mandate |
| :--- | :--- | :--- | :--- |
| **Customer / Entity Identifier** | `customer_id`, `client_id`, `sk_id_curr`, `borrower_id`, `uid` | `MANDATORY` | **Entity Grouping Key Only**: Must be used to group sequential statements, construct longitudinal velocity aggregations, and enforce `GroupKFold` so a customer never spans train and validation splits. **Never** feed raw integer/hash IDs directly into tree/linear splits. |
| **Delinquency & Past-Due Markers** | `dpd`, `days_past_due`, `delinquency_*`, `mora`, `num_late_payments` | `MANDATORY` | Core behavioral predictor for $\text{PD}$ and roll-rate matrices. Must check non-negativity ($\text{DPD} \ge 0$), monotonicity against default rates, and structural milestones ($30+, 60+, 90+$ DPD triggers IFRS 9 Stage 2 / Stage 3 default definition). |
| **Utilization, Balance & Limit** | `utilization`, `balance`, `credit_limit`, `principal`, `ead`, `drawn_amount`, `installment` | `MANDATORY` | Enforce positive credit limits ($\text{limit} > 0$) and compute dynamic utilization ratios ($\frac{\text{balance}}{\text{limit}}$) and "after-pay" ratios ($\frac{\text{balance} - \text{payment}}{\text{limit}}$). Track utilization spikes (>100% over-limit fees) as acute liquidity distress signals. |
| **Credit Bureau & External Scores** | `fico`, `credit_score`, `ext_source_*`, `bureau_score`, `dti`, `debt_to_income` | `MANDATORY` | **Missingness is Informative**: Do NOT blind-impute bureau nulls with mean/median. Separate `NULL` into an explicit `"Missing / Thin-File"` bin during $\text{WoE}$ transformation or preserve `NaN` alongside an `is_missing` binary flag. Validate domain bounds (e.g., FICO $\in [300, 850]$). |
| **Observation / Statement Timestamp** | `statement_date`, `transaction_dt`, `application_date`, `vintage_month` | `MANDATORY` | Establishes the causal cutoff $t_0$, drives Out-of-Time ($\text{OOT}$) validation splits, cohort vintage bucketing, and Population Stability Index ($\text{PSI}$) drift monitoring across time blocks. |
| **Risk Target & Loss Components** | `target`, `is_default`, `is_fraud`, `pd`, `lgd`, `ead`, `stage` | `MANDATORY` | Verify binary prevalence (typical credit default: $1\%\text{--}8\%$; payment fraud: $0.05\%\text{--}1.5\%$). Under Basel/IFRS 9, verify $\text{PD} \in [0, 1]$, $\text{LGD} \in [0, 1]$, and $\text{Expected Loss (EL)} = \text{PD} \times \text{LGD} \times \text{EAD}$. |

---

### 1.3 What to Ignore / Noise / Leakage Traps

1. **Post-Default & Post-Event Target Leakage Columns (`BLOCKER` Gate)**:
   - *Patterns*: `charge_off_date`, `charge_off_amount`, `recovery_amount`, `collection_fee`, `debt_settlement_flag`, `write_off_status`, `legal_workout_cost`, `chargeback_resolution_code`, `fraud_investigation_notes`.
   - *Why it fails*: These fields are populated *after* the default or fraud event occurs. Leaving them in the feature matrix produces fake $\text{ROC-AUC} > 0.999$ in cross-validation and complete collapse at origination/inference time.
   - *Rule*: Quarantine immediately for historical $\text{LGD}$ workout modeling only; hard-drop from $\text{PD}$ and real-time fraud classifiers.
2. **High-Cardinality Raw Surrogate Keys & Unmasked PII (`IGNORE_OR_DROP`)**:
   - *Patterns*: `transaction_id`, `uuid`, `row_hash`, `ssn`, `national_id`, `raw_account_number`, `full_name`, `phone_number`.
   - *Why it fails*: GBDTs memorize high-cardinality surrogate integers (especially sequentially assigned IDs that correlate with time), causing severe overfitting and violating fair-lending / GDPR / ECOA compliance.
3. **Time-Inconsistent & High-PSI Drift Features (`IGNORE_OR_DROP`)**:
   - *Patterns*: Raw unnormalized cumulative counters (e.g., raw `id_31` browser build version strings in IEEE-CIS Fraud that exist only in early months, or monotonic system sequence numbers).
   - *Why it fails*: In the IEEE-CIS 1st place solution, ~5% of features achieved training $\text{AUC} \approx 0.60$ on Month 1 but inverted to $\text{AUC} \approx 0.40$ on Month 6 due to software/population shifts. Any feature with $\text{PSI} \ge 0.25$ or Adversarial Validation contribution $> 0.70$ between train and OOT test must be transformed into relative time-deltas or dropped.

---

### 1.4 Exact Analysis Angles (Business Questions, Statistical Methodology & KPIs)

#### Angle 1: Feature Predictive Power via Weight of Evidence ($\text{WoE}$), Information Value ($\text{IV}$) & Monotonic Binning
- **Business Question**: Which borrower or behavioral attributes robustly separate Goods from Bads with monotonic, regulator-auditable log-odds relationships, and which attributes are suspiciously predictive due to target leakage?
- **Statistical Methodology**:
  - Discretize continuous variables into 5–10 quantile or decision-tree optimal bins plus a dedicated `MISSING` bin.
  - Compute regularized Weight of Evidence (adding Laplace smoothing $\epsilon = 0.5$ to avoid division by zero):
    $$\text{WoE}_i = \ln\left(\frac{\%\text{Goods}_i}{\%\text{Bads}_i}\right), \quad \text{IV} = \sum_{i=1}^{B} \left(\%\text{Goods}_i - \%\text{Bads}_i\right) \times \text{WoE}_i$$
  - Check **Monotonicity**: Verify that $\text{WoE}_i$ increases or decreases monotonically across ordered numerical bins (coarse-classing adjacent bins if reversals occur).
- **Key Metrics & Thresholds**:
  - $\text{IV} < 0.02$: Unpredictive noise (drop).
  - $0.02 \le \text{IV} < 0.10$: Weak predictor.
  - $0.10 \le \text{IV} < 0.30$: Medium-to-strong predictor.
  - $0.30 \le \text{IV} \le 0.50$: Strong predictor.
  - $\text{IV} > 0.50$: **Suspiciously high — mandatory target leakage audit!**

#### Angle 2: Population Stability Index ($\text{PSI}$) & Out-of-Time ($\text{OOT}$) Concept Drift Audit
- **Business Question**: Has the borrower population, macroeconomic environment, or feature distribution shifted between early training cohorts and recent out-of-time cohorts?
- **Statistical Methodology**:
  - Partition the dataset chronologically into Reference/Baseline ($E$, e.g., first 70% timeline) and Actual/Target ($A$, most recent 30% timeline).
  - Calculate $\text{PSI}$ across fixed baseline decile bins:
    $$\text{PSI} = \sum_{i=1}^{B} \left(\%\text{Actual}_i - \%\text{Expected}_i\right) \times \ln\left(\frac{\%\text{Actual}_i}{\%\text{Expected}_i}\right)$$
  - Train a single-feature LightGBM stump on the first temporal block and evaluate $\text{AUC}$ on the last temporal block (IEEE-CIS **Time Consistency Test**).
- **Key Metrics & Thresholds**:
  - $\text{PSI} < 0.10$: Stable population (green light).
  - $0.10 \le \text{PSI} < 0.25$: Moderate shift (amber alert; investigate feature drift).
  - $\text{PSI} \ge 0.25$: Severe population drift (red blocker; recalibrate scorecard or drop unstable feature).

#### Angle 3: Customer Velocity, Trajectory & "After-Pay" Behavioral Aggregation
- **Business Question**: How rapidly is a borrower's credit utilization, repayment ratio, or transaction frequency accelerating prior to default or fraud?
- **Statistical Methodology**:
  - Condense multi-row customer histories (e.g., 13 monthly statements in Amex or prior installment tables in Home Credit) into customer-level profiles using:
    1. **Level Stats**: `mean`, `std`, `min`, `max`, `first`, `last`, `skew` per customer.
    2. **Trajectory Deltas & Ratios**: `last - mean`, `last / (mean + eps)`, `last - first`, and sequential statement velocity $\Delta_t = x_t - x_{t-1}$ and acceleration $\Delta^2_t = \Delta_t - \Delta_{t-1}$.
    3. **After-Pay & Payment-to-Balance Ratios** (Amex 1st Place Core Signal): $\text{Balance}_t - \text{Payment}_t$ and $\frac{\text{Payment}_t}{\text{Balance}_{t-1} + \epsilon}$, plus streak counters of consecutive minimum-only payments.
- **Key Metrics**: Normalized Gini Coefficient ($G = 2\times\text{AUC} - 1$), Top-4% Default Capture Rate ($\text{Recall}@4\%$), Amex Competition Metric $M = 0.5 \times (G + \text{Recall}@4\%)$.

#### Angle 4: Synthetic Client `UID` Graph Reconstruction & Transaction Velocity (Fraud / AML)
- **Business Question**: Which seemingly isolated transactions actually belong to the same underlying physical cardholder or fraud ring, and do they exhibit abnormal burst velocity or structuring?
- **Statistical Methodology**:
  - Reconstruct deterministic/probabilistic client identifiers (`UID`) by chaining quasi-identifiers:
    $$\text{UID} = \text{card1} \oplus \text{addr1} \oplus \text{email\_domain} \oplus \lfloor \text{TransactionDay} - D_1 \rfloor$$
    where $D_1$ is days-since-card-opened (the exact trick used by *FraudSquad* in IEEE-CIS 1st Place).
  - Compute group aggregations over `UID`: transaction count per hour/24h, `TransactionAmt - mean(TransactionAmt by UID)`, time elapsed since previous transaction ($\Delta t$), and distinct merchant/device count per `UID`.
  - Screen for **AML Structuring**: Flag clusters of cash deposits/wires falling inside $[0.85 \times \tau, 0.999 \times \tau]$ where $\tau = \$10,000$ is the statutory CTR reporting threshold.
- **Key Metrics**: Precision-Recall AUC ($\text{PR-AUC}$ / Average Precision), Recall at Fixed False Positive Rate ($\text{TPR}@1\%\text{FPR}$), Value Detection Rate ($\text{VDR}$ — percentage of total fraud dollar volume captured).

#### Angle 5: Portfolio Delinquency Vintage Cohorts & Roll-Rate Migration Matrix
- **Business Question**: How do origination cohorts ("vintages") perform over Months-on-Book ($\text{MOB}$), and what is the Markov transition probability of accounts rolling from Current $\rightarrow$ 1–29 DPD $\rightarrow$ 30–59 DPD $\rightarrow$ 60–89 DPD $\rightarrow$ 90+ DPD (Default)?
- **Statistical Methodology**:
  - Construct a transition matrix $P_{i \to j}$ across consecutive statement cycles to identify the "point of no return" bucket where cure rates drop below 15%.
  - Align delinquency transition probabilities with IFRS 9 staging: Stage 1 (12-month $\text{ECL}$), Stage 2 (Significant Increase in Credit Risk — $\text{SICR}$, lifetime $\text{ECL}$), and Stage 3 (Credit-Impaired / $90+$ DPD).
- **Key Metrics**: Non-Performing Loan ($\text{NPL}$) Ratio, Roll-Rate % ($30\to60, 60\to90$), Cure Rate %, Vintage Cumulative Net Charge-Off ($\text{NCO}$) % at $\text{MOB } 12$.

#### Angle 6: Decile Lift, Kolmogorov-Smirnov ($\text{KS}$) Separation & Expected Loss ($\text{EL}$) Calibration
- **Business Question**: Does the model concentrate actual defaults into the highest risk deciles, and are predicted probabilities calibrated to true observed default rates ($\text{PD}$) for capital allocation?
- **Statistical Methodology**:
  - Sort out-of-time predictions into 10 equal-sized risk deciles. Compute cumulative % of Bads vs cumulative % of Goods.
  - Compute **Kolmogorov-Smirnov ($\text{KS}$) Statistic**:
    $$\text{KS} = \max_{d \in \{1..10\}} \left| \text{Cum\%Bads}(d) - \text{Cum\%Goods}(d) \right|$$
  - Evaluate calibration via Hosmer-Lemeshow goodness-of-fit and Brier Score; combine calibrated $\text{PD}$ with downturn $\text{LGD}$ and dynamic $\text{EAD}$ ($\text{Drawn} + \text{CCF} \times \text{Undrawn}$) to compute portfolio $\text{Expected Loss}$.
- **Key Metrics**: $\text{KS}$ Statistic (Target: $> 35\%$ for retail credit), Top-Decile Lift (Target: $> 3.5\times$), Brier Score, Expected Loss ($\text{EL} = \sum \text{PD}_i \times \text{LGD}_i \times \text{EAD}_i$).

---

### 1.5 Winning Competition Techniques & Anti-Patterns

| Benchmark / Competition | Winning Grandmaster Technique | When to Apply | Anti-Pattern to Avoid |
| :--- | :--- | :--- | :--- |
| **Amex Default Prediction (1st Place & Top Gold Solutions)** | **Integer/Parquet Uniform Noise Denoising & After-Pay Ratios**: Reverse-engineer artificial $\mathcal{U}(0, 0.01)$ anonymization noise via `floor(x * 100)` integer quantization; compute `last - mean`, `last / mean`, and `balance - payment` trajectory features across all 13 statements; use Normalized Gini ($G$) rather than volatile $\text{Recall}@4\%$ ($D$) for early stopping. | Panel credit card or installment datasets with multiple historical monthly statements per borrower. | Using only the latest snapshot row (throws away 80% of behavioral trajectory signal) or selecting features based on noisy top-4% threshold fluctuations. |
| **Home Credit Default Risk (1st Place — Team Home Aloan)** | **Multi-Table Horizon-Sliced Aggregations & Domain Ratios**: Aggregate `bureau.csv`, `installments_payments.csv`, and `POS_CASH_balance.csv` separately over recent time windows (last 3, 6, 12, 24 months) and by active vs closed credit status; compute `days_actual_payment - days_instalment_due` (payment tardiness velocity) and `annuity / credit_amount` (implied loan duration). | Relational credit underwriting datasets joining application forms with historical bureau and repayment tables. | Joining one-to-many child tables with a naive global `GROUP BY sk_id_curr MEAN()` that mixes 10-year-old closed loans with active delinquent loans. |
| **IEEE-CIS Fraud Detection (1st Place — Chris Deotte & Konstantin Yakovlev)** | **D-Column Anchor Normalization, `UID` Aggregation & Post-Processing Smoothing**: Convert rolling time-offset columns $D_n$ into static calendar anchor dates via $D_n\text{\_anchor} = D_n - \text{TransactionDay}$; build composite `UID`s; drop time-inconsistent features failing single-feature Month-1 $\to$ Month-6 AUC checks; post-process by blending transaction predictions with `mean(pred by UID)`. | Event-level transaction fraud and AML monitoring streams where multiple transactions originate from recurring cards/devices. | Treating transactions as independent rows, applying random $K$-Fold across time, or encoding raw $D_1$ offsets that grow monotonically with time. |

---

## Domain 2: Accounting, Audit & Corporate Finance Playbook

### 2.1 Sub-Domain Taxonomy & Benchmarks
1. **`general_ledger_and_journal_audit`**: General Ledger (GL) completeness tie-outs, forensic Journal Entry (JE) testing under ISA 240 / PCAOB AS 2401, Benford's Law digit analysis, Segregation of Duties (SoD) controls.
2. **`accounts_receivable_payable_and_reconciliation`**: Accounts Payable (AP) duplicate invoice recovery audits, three-way match (PO–GRN–Invoice) exceptions, Accounts Receivable (AR) aging survival cohorts, bank-to-book reconciliation.
3. **`financial_statements_and_working_capital`**: Trial Balance & Accounting Equation ($\text{Assets} = \text{Liabilities} + \text{Equity}$) verification, Working Capital & Cash Conversion Cycle ($\text{CCC}$) bridges, accrual quality and Beneish M-Score earnings manipulation detection.

---

### 2.2 What is Critical (Mandatory Fields, Mathematical Invariants & Checks)

| Field Category | Canonical Column Patterns | Criticality | Domain Invariant & Handling Mandate |
| :--- | :--- | :--- | :--- |
| **Debit & Credit Monetary Columns** | `debit`, `credit`, `debit_amount`, `credit_amount`, `net_amount`, `functional_amount`, `dr_cr_indicator` | `MANDATORY` | **The Double-Entry Invariant**: Across the entire ledger and within every individual `journal_entry_id` / `voucher_id`, $\left|\sum \text{Debit} - \sum \text{Credit}\right| \le \epsilon$ (where $\epsilon = 0.01$ rounding tolerance). Never use floating-point types without cent-level rounding (`Decimal` or 2-decimal precision). |
| **Journal Entry / Voucher Header ID** | `journal_entry_id`, `je_id`, `voucher_id`, `document_number`, `batch_id` | `MANDATORY` | Groups individual line items into atomic accounting transactions. Mandatory for checking per-voucher balance, line-item split patterns, and suspicious contra-account pairings (e.g., Debit Expense / Credit Cash bypassing AP). |
| **GL Account Code & Chart of Accounts (CoA)** | `gl_account`, `account_code`, `account_type`, `coa_category`, `cost_center` | `MANDATORY` | Classifies postings into **Assets (1xxx), Liabilities (2xxx), Equity (3xxx), Revenue (4xxx), Expenses (5xxx–9xxx)**. Enforces normal balance sign conventions (Assets/Expenses carry normal Debit balances; Liabilities/Equity/Revenue carry normal Credit balances). |
| **Dual Audit Timestamps (Effective vs Entry)** | `posting_date`, `effective_date`, `document_date`, `entry_timestamp`, `created_at`, `fiscal_period` | `MANDATORY` | **Both dates are mandatory for forensic cut-off auditing**: `effective_date` / `posting_date` defines the financial reporting period, while `entry_timestamp` / `created_at` records when the user physically committed the entry. Large deltas ($\text{entry\_timestamp} - \text{posting\_date} > 15\text{ days}$) expose backdated period-end manipulation. |
| **User & Approver Identity (SoD)** | `created_by`, `posted_by`, `user_id`, `approved_by`, `reviewer_id`, `source_module` | `MANDATORY` | Required for **Segregation of Duties (SoD)** verification (`created_by != approved_by`), manual vs automated sub-ledger (`source_module == 'MANUAL'`) segmentation, and off-hours user behavioral profiling. |
| **Currency & FX Normalization** | `currency`, `currency_code`, `fx_rate`, `local_amount`, `reporting_amount` | `MANDATORY` | **Never sum monetary amounts across mixed ISO currency codes** (`USD`, `EUR`, `JPY`, `GBP`) without first converting to functional/reporting currency via `reporting_amount = local_amount * fx_rate`. |
| **Sub-Ledger Counterparty & Invoice Keys** | `vendor_id`, `customer_id`, `invoice_number`, `po_number`, `due_date`, `payment_date` | `MANDATORY` (for AR/AP) | Required for 3-way matching, duplicate invoice fuzzy scoring, and AR/AP aging bucket classification ($0\text{--}30, 31\text{--}60, 61\text{--}90, 90+\text{ days}$). |

---

### 2.3 What to Ignore / Noise / Leakage Traps

1. **Internal ERP UI Layout & Print Spool Metadata (`IGNORE_OR_DROP`)**:
   - *Patterns*: `ui_grid_row_color`, `print_spool_id`, `report_export_timestamp`, `page_break_flag`, `erp_screen_code`, `session_token`.
   - *Why it fails*: Artifacts of the ERP export utility (SAP/Oracle/NetSuite) that carry zero accounting substance and pollute clustering/anomaly models.
2. **Auto-Generated Sequential Row Surrogates That Obscure Voucher Grouping (`IGNORE_OR_DROP`)**:
   - *Patterns*: `csv_row_index`, `unnamed_0`, `export_line_seq`.
   - *Why it fails*: Confuses line-item IDs with voucher header IDs (`journal_entry_id`). Auditing must be grouped at the voucher header level to evaluate balanced double-entry semantics.
3. **Unnormalized Free-Text Whitespace & Case Variations (`PREPROCESS_BEFORE_MATCH`)**:
   - *Patterns*: Raw `invoice_number` (`"INV-001024 "` vs `"001024-A"`), raw `vendor_name` (`"ACME Corp."` vs `"Acme Corporation"`).
   - *Why it fails*: Exact string joins miss 70%+ of real-world duplicate payments caused by OCR ingestion variance or deliberate fraud alterations.

---

### 2.4 Exact Analysis Angles (Business Questions, Statistical Methodology & KPIs)

#### Angle 1: Double-Entry Ledger Completeness, Trial Balance Tie-Out & Accounting Equation Audit
- **Business Question**: Is the General Ledger mathematically complete and balanced at both the aggregate Trial Balance level and the individual Journal Entry level, and does $\text{Assets} = \text{Liabilities} + \text{Equity}$ hold?
- **Statistical & Domain Methodology**:
  1. **Global Balance Check**: Verify $\sum_{i} \text{Debit}_i - \sum_{i} \text{Credit}_i = 0.00$.
  2. **Voucher-Level Integrity Check**: Group by `journal_entry_id` and flag any one-sided or out-of-balance voucher where $\left|\sum \text{Debit}_{je} - \sum \text{Credit}_{je}\right| > 0.01$.
  3. **Roll-Forward Completeness**: Verify $\text{Opening Balance} + \sum \text{Debits} - \sum \text{Credits} = \text{Closing Balance}$ for every GL account, and check for numerical sequence gaps in `journal_entry_id`.
- **Key Metrics**: Out-of-Balance Voucher Count (Target: $0$), Trial Balance Variance ($0.00$), Missing Voucher Sequence Gap Count.

#### Angle 2: Forensic Journal Entry Testing — Benford's Law, Round Numbers & Approval Threshold Splitting
- **Business Question**: Do manual journal entries or vendor invoices exhibit unnatural digit distributions indicative of fabricated numbers or split transactions designed to bypass supervisory approval limits?
- **Statistical & Domain Methodology**:
  - **Benford's Law First-Digit & First-Two-Digits Test**: For organic financial magnitudes spanning multiple orders of magnitude ($N \ge 100$, excluding fixed-price minimums/maximums), the theoretical probability of leading digit $d \in \{1..9\}$ is:
    $$P(D_1 = d) = \log_{10}\left(1 + \frac{1}{d}\right) \implies P(1)=30.10\%, P(2)=17.61\%, \dots, P(9)=4.58\%$$
  - Compute **Mean Absolute Deviation ($\text{MAD}$)** and Pearson $\chi^2$ statistic across digits:
    $$\text{MAD} = \frac{1}{K} \sum_{d=1}^{K} \left| \text{ActualProp}_d - \text{BenfordProp}_d \right|$$
    Following Nigrini's forensic accounting standard (preferring $\text{MAD}$ over $\chi^2$ at large $N$ where $\chi^2$ suffers from excess power):
    - First-Digit $\text{MAD} \le 0.006$: Close conformity; $0.006\text{--}0.012$: Acceptable; $0.012\text{--}0.015$: Marginally acceptable; $> 0.015$: **Non-conformity (Forensic Flag)**.
  - **Approval Threshold Structuring**: Detect spikes in first-two digits just below standard authorization cutoffs (e.g., entries clustering at $\$4,900\text{--}\$4,999$ below a $\$5,000$ manager limit, or $\$9,800\text{--}\$9,999$ below a $\$10,000$ VP limit) and multiple same-day split vouchers by the same user/vendor whose sum exceeds the threshold.
  - **Round-Dollar & `.99` Anomaly Filter**: Flag manual adjustments divisible by $\$1,000.00$ or $\$10,000.00$.
- **Key Metrics**: First-Digit Benford $\text{MAD}$, $\chi^2$ p-value, Sub-Threshold Split Cluster Count, Round-Sum Manual JE Ratio.

#### Angle 3: Segregation of Duties ($\text{SoD}$), Off-Hours & Backdated Cut-Off Audit
- **Business Question**: Are journal entries being created and approved by the same individual, posted during unauthorized weekend/late-night windows, or backdated across fiscal period closes?
- **Statistical & Domain Methodology**:
  - **SoD Conflict Check**: Flag every record where `created_by == approved_by` or where `approved_by IS NULL` on manual entries above materiality threshold.
  - **Temporal Cut-Off & Backdating Delta**: Compute $\Delta_{\text{post}} = \text{entry\_timestamp} - \text{effective\_date}$. Flag entries posted $> 5$ business days after period close back into the prior quarter/month (classic revenue pull-forward or expense deferral).
  - **Off-Hours Profiling**: Flag manual entries committed on Saturdays/Sundays, statutory holidays, or between `22:00` and `05:00` local time, and rank users by composite forensic risk score.
- **Key Metrics**: SoD Violation Count & Dollar Exposure, Backdated Period-End Adjustment Volume, Weekend/Off-Hours Manual Entry %.

#### Angle 4: AP Duplicate Invoice Recovery & Multi-Field Fuzzy Matching
- **Business Question**: Which Accounts Payable invoices represent duplicate or near-duplicate disbursements disguised by OCR typos, altered invoice suffixes (`1024` vs `1024-A`), or duplicate vendor master records?
- **Statistical & Domain Methodology**:
  - Normalize `invoice_number` (uppercase, strip leading zeros, punctuation, and prefixes like `INV-`).
  - Run a **5-Pattern Duplicate Taxonomy** within a $\pm 60$-day sliding window:
    1. *Exact Match*: Same `vendor_id` + Same `invoice_number` + Same `abs(amount)`.
    2. *Fuzzy Invoice Match (OCR / Re-submission)*: Same `vendor_id` + Same `abs(amount)` + Jaro-Winkler / Levenshtein similarity $\ge 0.85$ on normalized `invoice_number` (catches `I`/`1`, `O`/`0`, and `-A`/`-R` suffixes).
    3. *Cross-Vendor Master Duplicate*: Different `vendor_id` (or fuzzy vendor name similarity $\ge 0.88$ / shared bank IBAN) + Same `invoice_number` + Same `abs(amount)`.
    4. *Transposed Amount Match*: Same `vendor_id` + Same `invoice_number` + Same `invoice_date` + transposed digit amount.
    5. *Credit Memo Reversal Pairing*: Exclude valid `( +Amount, -Amount )` credit memo cancellation pairs so recovery auditors are not flooded with false positives.
- **Key Metrics**: Confirmed Duplicate Exposure ($), Recovery Rate (% of total AP spend; benchmark $0.05\%\text{--}0.20\%$), Vendor Master Duplication Rate.

#### Angle 5: AR/AP Aging Survival Cohorts & Working Capital / Cash Conversion Cycle ($\text{CCC}$) Bridge
- **Business Question**: Where is operating cash trapped across receivables, payables, and inventory, and what is the bad-debt reserve requirement by aging bucket?
- **Statistical & Domain Methodology**:
  - Classify open AR and AP items by days past due ($\text{DPD} = \text{as\_of\_date} - \text{due\_date}$) into standard buckets: **Current ($\le 0$), $1\text{--}30$, $31\text{--}60$, $61\text{--}90$, and $90+$ days**.
  - Apply IFRS 9 Provision Matrix roll-rates to AR aging buckets to test Bad Debt Allowance adequacy.
  - Compute the **Cash Conversion Cycle ($\text{CCC}$)**:
    $$\text{DSO} = \left(\frac{\text{Ending AR}}{\text{Total Credit Sales}}\right)\times 365, \quad \text{DIO} = \left(\frac{\text{Ending Inventory}}{\text{COGS}}\right)\times 365, \quad \text{DPO} = \left(\frac{\text{Ending AP}}{\text{COGS}}\right)\times 365$$
    $$\text{CCC} = \text{DSO} + \text{DIO} - \text{DPO}$$
- **Key Metrics**: $\text{DSO}$, $\text{DPO}$, $\text{DIO}$, $\text{CCC}$ (days), % AR $> 90$ Days Past Due, Early-Payment Discount Capture Rate (e.g., *2/10 Net 30*).

#### Angle 6: Accrual-to-Cash Quality & Beneish M-Score Earnings Manipulation Audit
- **Business Question**: Are reported accounting profits supported by real operating cash flows, or are total accruals and period-end revenue adjustments inflating earnings?
- **Statistical & Domain Methodology**:
  - Compute the **Sloan Accrual Ratio**:
    $$\text{Accrual Ratio} = \frac{\text{Net Income} - \text{Operating Cash Flow (CFO)}}{\text{Average Total Assets}}$$
    Persistent values $> +10\%$ indicate aggressive accrual earnings management.
  - Evaluate the **8-Variable Beneish M-Score** (DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA):
    $$M = -4.84 + 0.920\cdot\text{DSRI} + 0.528\cdot\text{GMI} + 0.404\cdot\text{AQI} + 0.892\cdot\text{SGI} + 0.115\cdot\text{DEPI} - 0.172\cdot\text{SGAI} + 4.679\cdot\text{TATA} - 0.327\cdot\text{LVGI}$$
    An $M\text{-Score} > -1.78$ flags a high probability of earnings manipulation (e.g., channel stuffing via surging Days Sales in Receivables Index $\text{DSRI}$ or Total Accruals to Total Assets $\text{TATA}$).
- **Key Metrics**: Beneish $M$-Score (Threshold: $-1.78$), Sloan Accrual Ratio, Cash Realization Ratio ($\frac{\text{CFO}}{\text{Net Income}}$), Hockey-Stick Quarter-End Revenue Concentration (% of Q revenue booked in final 3 days).

---

### 2.5 Winning Forensic Audit & Financial Analytics Techniques & Anti-Patterns

| Forensic / Audit Benchmark | Best-Practice Technique | When to Apply | Anti-Pattern to Avoid |
| :--- | :--- | :--- | :--- |
| **Nigrini Benford's Law Forensic Framework** | **Scale-Invariant MAD + First-Two-Digits ($10\text{--}99$) Spike Profiling**: Use Mean Absolute Deviation ($\text{MAD} > 0.015$ for first digit; $> 0.0022$ for first-two digits) rather than raw $\chi^2$ on large GL tables ($N > 50,000$), and inspect first-two-digit spikes at $49, 98, 99$ to catch threshold splitting. | Auditing manual journal entries, T&E expense claims, and AP vendor invoices. | Applying Benford's Law to constrained or assigned numbers (account codes, invoice IDs, hourly wage rates, or small samples $N < 100$). |
| **AP Recovery Audit Multi-Field Fuzzy Engine** | **Credit-Reversal Exclusion + Weighted Jaro-Winkler Fuzzy Scoring**: First pair and remove $(+X, -X)$ credit-memo reversals, then score candidate pairs on normalized invoice string similarity ($40\text{ pts}$), exact/transposed amount ($35\text{ pts}$), and vendor/IBAN link ($25\text{ pts}$). | Accounts Payable sub-ledger disbursements and pre-payment controls. | Running exact SQL `GROUP BY vendor_id, invoice_no, amount` (misses OCR suffix duplicates) or failing to strip credit memos (90% false positives). |
| **CAATs (Computer-Assisted Audit Techniques) Composite JE Scoring** | **Multi-Rule Additive Risk Matrix + Autoencoder Rare-Pairing Anomaly Score**: Combine deterministic flags (`SoD_violation * 35 + weekend_post * 20 + backdated_15d * 20 + round_10k * 15 + rare_dr_cr_pair * 25`) to rank the top $1\%$ of journal entries for substantive voucher inspection. | External & internal audit journal entry testing under ISA 240 / SOX 404. | Reviewing a single rule in isolation (e.g., flagging every round-number entry including routine monthly recurring rent/depreciation schedules). |

---

## Domain 3: Time-Series & Forecasting Playbook

### 3.1 Sub-Domain Taxonomy & Benchmarks
1. **`demand_and_hierarchical_forecasting`**: Multi-series retail/supply-chain panel forecasting (`store_id + item_id + date`), intermittent/zero-inflated demand, promotional & price elasticity, hierarchical reconciliation.
   - *Reference Competitions*: **M5 Forecasting - Accuracy & Uncertainty** (Kaggle, 2020), **Rossmann Store Sales** (Kaggle, 2015), **Corporación Favorita Grocery Sales**.
2. **`telemetry_iot_and_anomaly_detection`**: High-frequency sensor/server telemetry streams, change-point & regime-shift detection, seasonal baseline residual anomaly scoring.
   - *Reference Competitions*: **ASHRAE - Great Energy Predictor III**, **NAB (Numenta Anomaly Benchmark)**.
3. **`macro_and_financial_timeseries`**: Non-stationary financial asset/macro series, log-return differencing, volatility clustering ($\text{ARCH/GARCH}$), structural breaks, purged walk-forward cross-validation.
   - *Reference Competitions*: **G-Research Crypto Forecasting**, **Optiver Realized Volatility**, **Ubiquant Market Prediction**.

---

### 3.2 What is Critical (Mandatory Fields, Mathematical Invariants & Checks)

| Field Category | Canonical Column Patterns | Criticality | Domain Invariant & Handling Mandate |
| :--- | :--- | :--- | :--- |
| **Primary Timestamp / Date Index** | `timestamp`, `date`, `datetime`, `ds`, `period`, `time_idx` | `MANDATORY` | **Strict Chronological & Grid Invariant**: Must be parseable as a monotonic timestamp/date, sorted ascending, with zero duplicate timestamps per entity (`UNIQUE(entity_id, timestamp)`). Missing calendar gaps must be explicitly reindexed onto a regular grid before computing lag/rolling windows! |
| **Panel Entity / Hierarchy Keys** | `series_id`, `entity_id`, `store_id`, `item_id`, `dept_id`, `state_id`, `sensor_id`, `ticker` | `MANDATORY` (for panels) | Defines independent time series and aggregation hierarchy trees. All lag, differencing, and rolling calculations **must be grouped by `entity_id`** (`df.groupby('entity_id')['y'].shift(k)`) so values never bleed across adjacent entities. |
| **Target Value Series** | `y`, `target`, `sales`, `demand`, `value`, `close_price`, `meter_reading` | `MANDATORY` | Inspect for zero-inflation (% of zeros $> 30\%$), structural pre-launch leading zeros, variance scaling with level (heteroskedasticity requiring $\log(1+y)$ or Box-Cox), and unit-root non-stationarity. |
| **Known-in-Advance Future Covariates** | `is_holiday`, `day_of_week`, `snap_*`, `planned_promo`, `sell_price`, `event_type` | `RECOMMENDED` | Covariates whose values at $t+1 \dots t+H$ are deterministically known at forecast origin $t_0$. Safe to include concurrently at target timestamp $t+h$, plus lead/lag countdown windows (`days_until_next_holiday`, `days_since_last_holiday`). |
| **Historical Observed Exogenous Covariates** | `observed_temperature`, `foot_traffic`, `customers`, `volume`, `macro_index` | `RECOMMENDED` | **Causality Mandate**: Observed covariates are NOT known in the future ($t_0 + 1 \dots t_0 + H$). For direct forecasting at horizon $H$, any observed covariate **must be lagged by at least $H$ steps** ($x_{t - H}$) or forecasted separately first! |

---

### 3.3 What to Ignore / Noise / Leakage Traps

1. **Unlagged Concurrent Observed Exogenous Variables (`BLOCKER` Lookahead Leakage)**:
   - *Patterns*: Using concurrent `customers` (Rossmann Store Sales), `observed_weather_temp`, or `intraday_volume` at time $t+h$ when predicting $y_{t+h}$ from origin $t_0$.
   - *Why it fails*: At production inference time $t_0$, future foot traffic or realized weather at $t_0+14$ does not exist. Including unlagged observed covariates creates massive lookahead leakage.
2. **Centered Rolling Windows & Global Scaling (`BLOCKER` Lookahead Leakage)**:
   - *Patterns*: `rolling(7, center=True).mean()`, full-dataset `StandardScaler().fit_transform(df)`, global target encoding across all dates, or spline interpolation across validation split boundaries.
   - *Why it fails*: Peeks into future observations ($t+1 \dots t+k$) to normalize or smooth time $t$. All scalers, target encoders, and rolling windows must be strictly causal (`center=False`, computed on $\le t_0$).
3. **Pre-Launch / Closed-Store Structural Zero Streaks (`NOISE_TRAP`)**:
   - *Patterns*: Months of consecutive `0` sales before a SKU's actual release date (M5 Forecasting) or days when `Open == 0` (Rossmann Store Sales).
   - *Why it fails*: Corrupts rolling means, distorts stationarity tests, and biases GBDT leaf averages downward. Rule: Filter out leading zeros prior to the first positive sale date per SKU, and mask `Open == 0` days during training while hard-setting closed-store forecasts to $0$.

---

### 3.4 Exact Analysis Angles (Business Questions, Statistical Methodology & KPIs)

#### Angle 1: Temporal Grid Regularity, Sampling Frequency & Gap Imputation Audit
- **Business Question**: Is the time series sampled on a uniform chronological grid without duplicate `(entity_id, timestamp)` records, implicit missing timestamps, or timezone/DST discontinuities?
- **Statistical Methodology**:
  - Sort by `(entity_id, timestamp)` and compute $\Delta t_i = t_i - t_{i-1}$.
  - Check if $\text{mode}(\Delta t)$ covers $100\%$ of transitions. If implicit gaps ($\Delta t > \text{mode}(\Delta t)$) exist, reindex onto a complete grid before any `.shift(k)` call (otherwise `.shift(7)` shifts by 7 rows rather than 7 calendar days!).
  - Distinguish **structural zeros** (store closed / SKU out-of-stock) from **sensor dropout nulls** (impute causally via forward-fill or seasonal Kalman filter, never backward-fill across split boundaries).
- **Key Metrics**: Grid Completeness %, Duplicate Timestamp Count (Target: $0$), Implicit Gap Ratio %, Leading-Zero Pre-Launch Share %.

#### Angle 2: Joint Stationarity Diagnostics (ADF + KPSS Decision Matrix) & Variance Transformation
- **Business Question**: Is the series stationary in mean and variance, trend-stationary, or difference-stationary (unit root), and what transformation stabilizes it?
- **Statistical Methodology**:
  - Run **Augmented Dickey-Fuller (ADF)** ($H_0$: Unit Root / Non-Stationary) and **KPSS** ($H_0$: Stationary) jointly:
    1. *ADF rejects $H_0$ ($p < 0.05$) & KPSS fails to reject $H_0$ ($p \ge 0.05$)* $\implies$ **Strictly Stationary**.
    2. *ADF fails to reject $H_0$ & KPSS rejects $H_0$* $\implies$ **Unit-Root Non-Stationary** $\implies$ Apply first differencing ($\Delta y_t = y_t - y_{t-1}$) or seasonal differencing ($\Delta_s y_t = y_t - y_{t-s}$).
    3. *ADF rejects $H_0$ & KPSS rejects $H_0$* $\implies$ **Trend-Stationary** $\implies$ Detrend via deterministic time trend or rolling baseline.
    4. *Both fail to reject $H_0$* $\implies$ **Heteroskedastic / Structural Break Regime** $\implies$ Run Chow/CUSUM break tests and apply Box-Cox / $\log(1+y)$ variance stabilization.
- **Key Metrics**: ADF Test Statistic & $p$-value, KPSS Test Statistic & $p$-value, Optimal Differencing Order $(d, D)$, Box-Cox $\lambda$.

#### Angle 3: Multi-Seasonal STL Decomposition & Fourier Spectral Periodicity
- **Business Question**: How much of the series variance is driven by long-term trend versus weekly, monthly, or annual seasonal cycles, and what remains in the unexplained residual?
- **Statistical Methodology**:
  - Apply **STL (Seasonal and Trend decomposition using Loess)** or **MSTL** (for multiple seasonalities: hourly $24$, weekly $7$, yearly $365.25$):
    $$y_t = T_t + \sum_{m} S_{t}^{(m)} + R_t$$
  - Compute **Strength of Trend ($F_T$)** and **Strength of Seasonality ($F_S$)**:
    $$F_T = \max\left(0, 1 - \frac{\text{Var}(R_t)}{\text{Var}(T_t + R_t)}\right), \quad F_S = \max\left(0, 1 - \frac{\text{Var}(R_t)}{\text{Var}(S_t + R_t)}\right)$$
  - Extract dominant frequencies via Fast Fourier Transform (FFT) periodogram and encode smooth seasonality using Fourier pairs $\sin\left(\frac{2\pi k t}{P}\right), \cos\left(\frac{2\pi k t}{P}\right)$.
- **Key Metrics**: Trend Strength $F_T \in [0,1]$, Seasonal Strength $F_S \in [0,1]$, Dominant Spectral Periods $P_k$, Residual White-Noise Ljung-Box $p$-value.

#### Angle 4: Autocorrelation (ACF/PACF) & Horizon-Safe Lag / Rolling Momentum Feature Engineering
- **Business Question**: Which historical lags carry significant predictive memory, and how do we construct leakage-free rolling statistics for a forecast horizon $H$?
- **Statistical Methodology**:
  - Inspect **ACF** (moving average memory) and **PACF** (direct autoregressive lags, e.g., $t-1, t-7, t-14, t-28, t-364$).
  - **Horizon-Safe Lag Shift Rule**: For direct multi-horizon forecasting at horizon $H$ (or recursive base anchor), shift the series by $\max(H, k)$ before applying rolling aggregations:
    - Grouped Rolling Mean & Volatility: `y.groupby(entity_id).shift(28).rolling(w).agg(['mean', 'std', 'min', 'max', 'skew'])` for $w \in \{7, 14, 28, 56, 180\}$.
    - **Momentum & Price Ratios (M5 1st Place Signal)**: $\frac{\text{rolling\_mean\_7}}{\text{rolling\_mean\_28} + \epsilon}$ (short-term demand acceleration) and $\frac{\text{sell\_price}_t}{\text{rolling\_max\_price}_{365}}$ (relative discount depth).
- **Key Metrics**: Significant PACF Lag Indices, Feature Permutation Importance Gain, Horizon Leakage Audit Pass/Fail.

#### Angle 5: Structural Breaks, Change-Point Detection & Outlier Winsorization
- **Business Question**: Did an external shock (policy shift, supply stockout, sensor recalibration, macro crash) permanently alter the data-generating process, and which historical regimes should be truncated or flagged?
- **Statistical Methodology**:
  - Run **CUSUM (Cumulative Sum of Recursive Residuals)**, **Pettitt**, or **PELT / Bai-Perron** change-point detection on the STL trend/residual components.
  - Truncate pre-break training history if the old regime is obsolete, or inject a binary regime indicator (`post_break_flag`) and re-weight recent observations exponentially.
  - Winsorize transient one-off promotional/sensor spikes outside $\pm 3.5 \times \text{MAD}$ on the STL remainder $R_t$ so single-day anomalies do not corrupt lag features for the next $28$ days.
- **Key Metrics**: Detected Change-Point Timestamps, Pre- vs Post-Break Mean/Variance Ratio, Winsorized Outlier Count.

#### Angle 6: Multi-Window Walk-Forward Backtesting, Scale-Free Metrics & Hierarchical Reconciliation ($\text{MinT}$)
- **Business Question**: How accurately does the model generalize across multiple sequential future horizons without lookahead leakage, and do bottom-level forecasts reconcile coherently across the enterprise hierarchy?
- **Statistical Methodology**:
  - **Validation Protocol**: Use expanding or sliding **Multi-Window Walk-Forward Cross-Validation** (or `PurgedGroupTimeSeriesSplit` with embargo gap $\ge H$) across 3–5 non-overlapping temporal blocks matching the exact test horizon $H$ (e.g., three 28-day backtest windows in M5). **Prohibit random $K$-Fold.**
  - **Metric Selection (Zero-Inflation Safe)**: When target series contain zeros ($y_t = 0$), **never use MAPE** ($\frac{|y - \hat{y}|}{|y|} \to \infty$). Use scale-free or weighted metrics:
    $$\text{MASE} = \frac{\frac{1}{H}\sum_{t=1}^{H} |y_t - \hat{y}_t|}{\frac{1}{T-s}\sum_{t=s+1}^{T} |y_t - y_{t-s}|}, \quad \text{RMSSE} = \sqrt{\frac{\frac{1}{H}\sum_{t=1}^{H} (y_t - \hat{y}_t)^2}{\frac{1}{T-s}\sum_{t=s+1}^{T} (y_t - y_{t-s})^2}}, \quad \text{WAPE} = \frac{\sum |y_t - \hat{y}_t|}{\sum |y_t|}$$
  - **Hierarchical Reconciliation**: When series form a hierarchy $\mathbf{y}_t = \mathbf{S}\mathbf{b}_t$ (e.g., National $\to$ State $\to$ Store $\to$ Dept $\to$ Item), reconcile incoherent base forecasts $\hat{\mathbf{y}}_h$ via **Minimum Trace ($\text{MinT} / \text{WLS}$)** projection:
    $$\tilde{\mathbf{y}}_h = \mathbf{S}(\mathbf{S}^T \mathbf{W}_h^{-1} \mathbf{S})^{-1} \mathbf{S}^T \mathbf{W}_h^{-1} \hat{\mathbf{y}}_h$$
- **Key Metrics**: $\text{MASE}$ ($< 1.0$ beats seasonal naive benchmark), $\text{RMSSE}$ / $\text{WRMSSE}$, $\text{WAPE}$, $\text{sMAPE}$, Hierarchy Coherency Discrepancy ($\|\mathbf{y}_{\text{top}} - \mathbf{S}\mathbf{y}_{\text{bottom}}\|_1 = 0$).

---

### 3.5 Winning Competition Techniques & Anti-Patterns

| Benchmark / Competition | Winning Grandmaster Technique | When to Apply | Anti-Pattern to Avoid |
| :--- | :--- | :--- | :--- |
| **M5 Forecasting Accuracy (1st Place — YeonJun In / YJ STU)** | **Tweedie Objective (`tweedie_variance_power=1.1`) + Direct/Recursive Partial-Pooling Ensemble (DRFAM)**: Train LightGBM with `objective='tweedie'` ($p=1.1$, compound Poisson-Gamma distribution tailored for zero-inflated intermittent retail counts); average predictions from **Direct** (non-recursive horizon-lagged) and **Recursive** (day-by-day roll-forward) models pooled across 3 granularities (`store`, `store_cat`, `store_dept`). | Multi-series retail, e-commerce, and spare-parts demand forecasting with intermittent zeros ($>20\%$ zeros). | Using standard L2/RMSE loss on zero-inflated counts, training 42,840 separate local ARIMA models instead of cross-learning via pooled GBDTs, or relying solely on recursive roll-forward (which accumulates error over 28 days) or magic multipliers that overfit the public split. |
| **Rossmann Store Sales (1st Place — Gert Jacobusse)** | **$\log(1+y)$ Target Transform + Multi-Horizon Time-Block Target Encoding + Closed-Store Masking**: Transform sales via $\log(y+1)$ to align with multiplicative percentage errors (RMSPE); compute out-of-fold store-level target encodings (`mean`, `std`, recent 3-month vs 12-month store trend) strictly on prior time blocks; drop `Open == 0` rows from training and hard-code closed store predictions to $0$. | Store/branch revenue, hospitality, and traffic forecasting with heavy promotional cycles and multiplicative error metrics. | Feeding the concurrent `Customers` column (present in train, absent in test) as a direct feature without forecasting it first, or leaving `Open == 0` days in training (which forces trees to waste capacity learning zero splits). |
| **Financial & Telemetry Time-Series (G-Research Crypto / ASHRAE Energy)** | **Purged & Embargoed Walk-Forward CV + Log-Return Stationarization + Bad-Zero Sensor Filtering**: Convert non-stationary prices $P_t$ to log-returns $r_t = \ln(P_t / P_{t-1})$ and cross-sectional market-neutral residuals; use `PurgedGroupTimeSeriesSplit` to purge overlapping label windows and embargo autocorrelated boundaries; in ASHRAE, detect and strip multi-day constant-zero electrical meter outages during training. | Financial asset returns, macro indicators, and IoT/building energy sensor streams. | Regressing raw non-stationary price levels (yields spurious $R^2 > 0.99$ by simply predicting $y_{t} \approx y_{t-1}$), or using standard $K$-Fold where overlapping forward return horizons leak across train and test folds. |

---

## Cross-Domain Synthesis: Mapping Playbooks to `libs/harness_core` Contracts

Every microservice in our architecture (`services/banking_harness`, `services/accounting_harness`, `services/timeseries_harness`) translates the research above directly into strongly typed Pydantic v2 models defined in `libs/harness_core/models.py`:

```mermaid
flowchart LR
    Raw["Raw Dataset + Sample Rows"] --> Profiler["libs.harness_core.profiler\nprofile_tabular_data()"]
    Profiler --> Router["services.router_service\nAffinity & Sub-Domain Classifier"]
    Router -->|Banking Affinity| BH["services.banking_harness\nCredit Risk / Fraud / Portfolio"]
    Router -->|Accounting Affinity| AH["services.accounting_harness\nGL Audit / AR-AP / Financial Statements"]
    Router -->|Time-Series Affinity| TH["services.timeseries_harness\nDemand / Telemetry / Macro-Financial"]
    BH --> Payload["AgentHarnessPayload\n- what_is_critical (FieldGuidance)\n- what_to_ignore (FieldGuidance)\n- quality_gates & gate_results\n- analysis_angles (6+ per domain)\n- competition_insights\n- system_prompt_directive"]
    AH --> Payload
    TH --> Payload
```

### Mandatory Quality Gate Enforcement Summary Across Services

| Service | Gate ID | Severity | Automated Check on `DatasetProfile` & `sample_rows` |
| :--- | :--- | :--- | :--- |
| **Banking Harness** | `BNK-GATE-01` | `blocker` | **Post-Event Target Leakage Trap**: Flags post-default/post-fraud columns (`charge_off_date`, `recovery_amount`, `collection_fee`, `write_off`). |
| **Banking Harness** | `BNK-GATE-02` | `blocker` | **Invalid Monetary / Principal / Limit Bounds**: Flags negative loan principals, credit limits $\le 0$, or utilization $< 0$. |
| **Banking Harness** | `BNK-GATE-03` | `warning` | **Interest Rate & Credit Score Out-of-Bounds**: Checks APR/interest rates outside $[0, 100\%]$ and FICO scores outside $[300, 850]$. |
| **Banking Harness** | `BNK-GATE-04` | `warning` | **Customer Entity Split & GroupKFold Enforcement**: Alerts when `customer_id` has multiple rows so `GroupKFold` + Out-of-Time validation is enforced. |
| **Accounting Harness** | `ACC-GATE-01` | `blocker` | **Double-Entry Balance Invariant**: Verifies $\left|\sum \text{Debit} - \sum \text{Credit}\right| \le 0.01$ across sample rows and voucher groups. |
| **Accounting Harness** | `ACC-GATE-02` | `blocker` | **Segregation of Duties (SoD) Violation**: Flags rows where `created_by == approved_by` or missing approver on manual entries. |
| **Accounting Harness** | `ACC-GATE-03` | `warning` | **Multi-Currency Aggregation Without FX Normalization**: Alerts if multiple currency codes exist without an explicit `fx_rate` or functional amount column. |
| **Accounting Harness** | `ACC-GATE-04` | `warning` | **Backdated / Weekend / Cut-Off Posting Anomaly**: Flags entries where `posting_date` lags `document_date` or falls on weekends/off-hours. |
| **Time-Series Harness** | `TS-GATE-01` | `blocker` | **Missing Primary Timestamp Index**: Blocks time-series modeling if no valid `datetime`/`date`/`timestamp` column is present. |
| **Time-Series Harness** | `TS-GATE-02` | `blocker` | **Duplicate `(entity_id, timestamp)` or Unsorted Chronology**: Flags duplicate timestamps per entity or out-of-order rows in `sample_rows`. |
| **Time-Series Harness** | `TS-GATE-03` | `blocker` | **Lookahead Leakage & Random K-Fold Prohibition**: Flags unlagged concurrent observed covariates and mandates walk-forward / purged splits. |
| **Time-Series Harness** | `TS-GATE-04` | `warning` | **Zero-Inflation / Intermittent Series MAPE Trap**: Detects zero targets ($y = 0$) in `sample_rows` and mandates Tweedie loss + $\text{MASE}/\text{RMSSE}/\text{WAPE}$ instead of $\text{MAPE}$. |
