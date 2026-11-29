# Additional Industry Playbooks Blueprint: E-Commerce, Healthcare, Supply Chain & HR Analytics

> **Purpose**: Phase 2 expansion blueprint for the **Multi-Industry AI Agent Data Analysis Harness**, extending domain coverage to 7 specialized industries by codifying winning Kaggle / DrivenData / PhysioNet / PHM competition solutions and regulatory/operational standards for **E-Commerce & Retail (`ecommerce`)**, **Healthcare & Clinical Claims (`healthcare`)**, **Supply Chain, Logistics & Manufacturing (`supply_chain`)**, and **HR, Workforce & People Analytics (`hr`)**.

---

## Executive Summary: Cross-Industry Failure Modes of Generic AI Agents

| Industry Domain | Generic AI Agent Failure Mode | Grandmaster & Institutional Playbook Standard |
| :--- | :--- | :--- |
| **E-Commerce, Retail & Customer Lifecycle (`ecommerce`)** | Includes returned/cancelled orders in Gross Merchandise Value ($\text{GMV}$) and Customer Lifetime Value ($\text{CLV}$); leaves post-checkout `refund_amount` or `return_reason` in purchase conversion models (target leakage); fails to filter automated bot/crawler sessions; evaluates A/B tests without checking Sample Ratio Mismatch ($\text{SRM}$). | Separates Gross vs Net Revenue; enforces post-checkout leakage quarantine; models repeat-purchase decay and $\text{BG/NBD} + \text{Gamma-Gamma CLV}$; runs Market Basket Lift/Conviction & Instacart user-item reorder velocity; enforces Pearson $\chi^2$ $\text{SRM}$ gate ($p < 0.001$) and $\text{CUPED}$ pre-experiment covariate variance reduction. |
| **Healthcare, Clinical & Medical Claims (`healthcare`)** | Processes unmasked HIPAA Protected Health Information ($\text{PHI}$: SSN, MRN, patient name); uses `discharge_disposition` or `death_date` to predict in-hospital mortality (100% target leakage); mean-imputes un-ordered ICU labs (destroying informative missingness); splits multi-encounter patients across train/test folds. | Enforces HIPAA Safe Harbor 18-identifier de-identification blocker; quarantines post-discharge/post-outcome columns; validates physiological vital sign bounds ($\text{HR}, \text{SBP} > \text{DBP}, \text{SpO}_2 \le 100\%$); engineers Shock Index ($\text{HR}/\text{SBP}$), $\text{SOFA}/\text{LACE}$ scores, and lab-order frequency masks; enforces patient-level `GroupKFold`; audits CMS claims for DRG upcoding and unbundling. |
| **Supply Chain, Logistics & Manufacturing (`supply_chain`)** | Treats zero sales during warehouse stockouts (`on_hand_inventory == 0`) as true zero customer demand (stockout censorship bias); fits linear regression on raw Remaining Useful Life ($\text{RUL}$) cycles early in asset life; misses station-path routing sequences on assembly lines; splits sensors from the same engine across folds. | Uncensors demand during stockout windows; caps target $\text{RUL}$ with a piecewise-linear threshold ($125$ cycles, NASA C-MAPSS standard) and normalizes sensor readings by operating regime; extracts Bosch assembly station-path transitions and timestamp deltas; computes $\text{ABC-XYZ}$ dynamic safety stock, $\text{OTIF}$, $\text{OEE}$, and Bullwhip Ratio ($\sigma^2_{\text{orders}} / \sigma^2_{\text{demand}}$). |
| **HR, Workforce & People Analytics (`hr`)** | Treats active employees' current tenure as completed tenure (ignoring right-censoring bias); leaves `termination_reason`, `exit_interview_score`, or `severance_amount` in attrition predictors (target leakage); feeds protected demographic attributes directly into scoring models without EEOC $4/5\text{ths}$ adverse impact checks; reports raw unadjusted gender/race pay averages. | Models attrition timelines via **Kaplan-Meier** and **Cox Proportional Hazards** with right-censoring on active employees; quarantines offboarding leakage columns; decomposes compensation gaps via **Mincer / Oaxaca-Blinder** log-salary regression and **Compa-Ratio**; audits hiring/promotion funnels via the **EEOC Four-Fifths ($80\%$)** rule; tracks **Bradford Factor** ($B = S^2 \times D$) and role stagnation ratios. |

---

## Domain 4: E-Commerce, Retail & Customer Lifecycle Playbook (`IndustryType.ECOMMERCE`)

### 4.1 Sub-Domain Taxonomy & Benchmarks
1. **`customer_retention_clv_and_rfm`**: Customer segmentation ($\text{RFM}$), probabilistic Customer Lifetime Value ($\text{BG/NBD} + \text{Gamma-Gamma}$), cohort retention decay, churn and repeat purchase propensity.
   - *Reference Competitions*: **H&M Personalized Fashion Recommendations** (Kaggle, 2022), **Elo Merchant Category Recommendation** (Kaggle, 2019), **Google Analytics Customer Revenue Prediction**.
2. **`merchandising_basket_and_conversion_funnel`**: Market Basket Analysis (Apriori / FP-Growth support, confidence, lift), user-item reorder modeling, clickstream conversion funnels (`view` $\to$ `add_to_cart` $\to$ `checkout` $\to$ `purchase`), logistics delivery-delay satisfaction cliffs.
   - *Reference Competitions*: **Instacart Market Basket Analysis** (Kaggle, 2017), **Olist Brazilian E-Commerce Dataset**, **Otto Group Multi-Objective Recommender**.
3. **`experimentation_ab_testing_and_promotions`**: Online controlled experiments (A/B/n testing), Sample Ratio Mismatch ($\text{SRM}$) diagnostics, $\text{CUPED}$ variance reduction, promotional discount elasticity & cannibalization.

---

### 4.2 What is Critical vs What to Ignore (`FieldGuidance`)

#### What is Critical (`MANDATORY` / `RECOMMENDED`)
- **Customer & Session Identifiers (`customer_id`, `user_id`, `visitor_id`, `session_id`)**: Mandatory grouping keys for longitudinal RFM aggregation, cohort retention matrices, and user-level `GroupKFold` splitting.
- **Order & Event Timestamps (`order_date`, `event_timestamp`, `first_purchase_date`, `delivery_timestamp`, `estimated_delivery_date`)**: Drives recency ($R$), inter-purchase time deltas ($\Delta t$), time-decay item popularity, and Olist delivery-delay calculation ($\text{actual\_delivery} - \text{estimated\_delivery}$).
- **Transaction Monetary & Quantity Fields (`unit_price`, `quantity`, `order_amount`, `gmv`, `discount_amount`, `net_revenue`)**: Must verify $\text{unit\_price} > 0$, $\text{quantity} > 0$, and reconcile $\text{Net Revenue} = \text{Gross GMV} - \text{Discounts} - \text{Returns/Cancellations}$.
- **Product & Merchandising Hierarchy (`item_id`, `article_id`, `sku`, `category_id`, `department`, `add_to_cart_order`)**: Essential for Market Basket co-occurrence, user-item reorder affinity (`user_id x item_id`), and catalog pareto concentration.
- **Funnel Stage & Order Status (`event_type`, `order_status`, `is_reordered`, `payment_status`)**: Distinguishes completed orders from cancelled, refunded, or abandoned carts.
- **Experiment Assignment & Pre-Experiment Baseline (`variant`, `treatment_group`, `pre_experiment_revenue`, `campaign_id`)**: Required for A/B test $\text{SRM}$ checks and $\text{CUPED}$ covariate adjustment.

#### What to Ignore / Noise / Leakage Traps (`IGNORE_OR_DROP`)
1. **Post-Checkout Return, Refund & Cancellation Leakage Columns (`BLOCKER` in Purchase/Conversion Models)**:
   - *Patterns*: `refund_amount`, `return_date`, `return_reason`, `cancellation_code`, `chargeback_flag`, `post_purchase_review_score`.
   - *Trap*: Populated only *after* an order is placed and fulfilled. Using them to predict checkout conversion or initial purchase probability leaks the outcome.
2. **Bot, Crawler & QA Test Traffic Sessions (`NOISE_TRAP`)**:
   - *Patterns*: Sessions with $> 500$ pageviews in $< 60$ seconds, headless browser user-agents, or internal QA test emails. Must be stripped prior to funnel conversion rate ($\text{CR}$) or A/B test evaluation.
3. **Ephemeral URL Tracking Tokens & Session Hashes (`IGNORE_OR_DROP`)**:
   - *Patterns*: `cart_token_uuid`, `csrf_token`, `raw_click_id`, `gclid_hash`, `page_render_ms`.

---

### 4.3 Exact Analysis Angles (6 Core Angles)

1. **RFM Segmentation & Probabilistic Customer Lifetime Value ($\text{BG/NBD} + \text{Gamma-Gamma}$)**:
   - Compute Recency ($t_{\text{now}} - t_{\text{last}}$), Frequency ($x = \text{repeat purchases}$), and Monetary value ($m = \text{mean order value}$).
   - Fit the **BG/NBD** model for expected future transactions $E[X(T) \mid x, t_x, T]$ and the **Gamma-Gamma** model for expected monetary value (verifying the independence assumption $\text{Corr}(x, m) \approx 0$).
   - *KPIs*: $\text{CLV}_{12\text{m}}$, $\text{CLV} : \text{CAC}$ Ratio (Target $\ge 3.0\times$), Repeat Purchase Rate %, $P(\text{Alive})$.
2. **Acquisition Cohort Retention Decay & Repeat-Purchase Survival Matrix**:
   - Group customers by acquisition month (`cohort_month`) and track active revenue/user retention at Month $+1, +2, \dots, +12$ to separate product-market fit decay from paid-acquisition volume masking.
   - *KPIs*: Month-1 / Month-3 / Month-12 Cohort Retention %, Net Dollar Retention ($\text{NDR}$ %).
3. **Market Basket Association Rules & User-Item Reorder Affinity (Instacart / H&M Playbook)**:
   - Compute item-pair Support, Confidence, **Lift** ($\frac{P(A \cap B)}{P(A)P(B)}$), and Conviction.
   - Engineer **User $\times$ Item Interaction Features**: `user_item_reorder_rate`, `orders_since_last_purchased_item`, `days_since_last_order / user_mean_interpurchase_days` (identifying when a consumable SKU is due for replenishment), and `mean_add_to_cart_position`.
   - *KPIs*: Mean Average Precision ($\text{MAP}@12$ — H&M metric), Mean $F_1$ Score (Instacart metric), Basket Lift $> 2.0$, Cross-Sell Attach Rate.
4. **Clickstream Conversion Funnel Drop-Off & Cart Abandonment Diagnostics**:
   - Trace session progression across `impression` $\to$ `product_view` $\to$ `add_to_cart` $\to$ `checkout_start` $\to$ `payment_success`, segmented by device (`mobile` vs `desktop`), payment method, and shipping fee shock.
   - *KPIs*: End-to-End Conversion Rate ($\text{CR}$ %), Cart Abandonment Rate %, Checkout Drop-Off %.
5. **Fulfillment Delivery Delay Cliff & Net Revenue Return/Refund Leakage Audit (Olist Playbook)**:
   - Reconcile Gross $\text{GMV}$ to Net Realized Revenue after returns/cancellations, and measure the non-linear customer review score & retention cliff when $\text{actual\_delivery\_date} > \text{estimated\_delivery\_date}$ (late deliveries drop CSAT/NPS by $> 50\%$).
   - *KPIs*: Return/Refund Rate % of GMV, On-Time Delivery %, Late-Delivery Churn Multiplier, Net vs Gross GMV Bridge.
6. **A/B Test Sample Ratio Mismatch ($\text{SRM}$) & $\text{CUPED}$ Variance-Reduced Experimentation**:
   - **Step 1 (Mandatory Gate)**: Run Pearson's $\chi^2 = \sum \frac{(O_i - E_i)^2}{E_i}$ on observed vs configured traffic split. If $p < 0.001$, halt analysis — **SRM detected** (tracking bug, bot skew, or redirect drop).
   - **Step 2 (CUPED)**: Adjust post-experiment metric $Y_i$ using pre-experiment baseline covariate $X_i$:
     $$Y_i^{\text{CUPED}} = Y_i - \theta(X_i - \bar{X}), \quad \theta = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$$
     reducing variance by $1 - \rho_{XY}^2$ ($20\%\text{--}50\%$ faster statistical power).
   - *KPIs*: SRM $\chi^2$ $p$-value ($\ge 0.01$ required), CUPED Adjusted Uplift %, Minimum Detectable Effect ($\text{MDE}$), Sequential $p$-value.

---

### 4.4 Automated Quality Gates (`services/ecommerce_harness`)

| Gate ID | Severity | Validation Logic & Remediation |
| :--- | :--- | :--- |
| `ECOM-GATE-01` | `blocker` | **Post-Purchase Refund / Return Target Leakage**: Flags `refund_amount`, `return_reason`, `return_date`, `cancellation_code` when predicting purchase/conversion targets. |
| `ECOM-GATE-02` | `blocker` | **Invalid Negative or Zero Price / Quantity**: Flags sample rows where `unit_price <= 0` or `quantity <= 0` outside explicit credit/return tables. |
| `ECOM-GATE-03` | `blocker` | **A/B Test Sample Ratio Mismatch (SRM)**: Runs $\chi^2$ goodness-of-fit on experiment `variant`/`group` counts against expected split; blocks if $p < 0.001$. |
| `ECOM-GATE-04` | `warning` | **Cancelled / Returned Order GMV Inflation**: Warns if `order_status` contains `cancelled`/`returned`/`refunded` rows mixed with completed orders without Net Revenue filtering. |
| `ECOM-GATE-05` | `warning` | **Bot / Crawler Session Velocity Anomaly**: Flags sessions with extreme event frequency or zero-duration multi-page bursts. |
| `ECOM-GATE-06` | `warning` | **Customer-Level Split Enforcement (`GroupKFold`)**: Alerts when multiple transactions share a `customer_id`, requiring temporal + user-grouped validation splits. |

---

### 4.5 Winning Competition Insights (`CompetitionInsight`)
- **H&M Personalized Fashion Recommendations (1st Place)**: *Exponential Time-Decay Repurchase + Age-Cohort Bestseller Retrieval*: Recent purchases within the last 7–14 days carry $5\times$ the weight of purchases 6 months ago ($w_t = e^{-\lambda \Delta t}$). Candidate generation must blend user repurchase history, item-to-item collaborative transitions, and age-bracket $\times$ last-7-days trending bestsellers, evaluated strictly on the final 7-day temporal window.
- **Instacart Market Basket Analysis (1st Place — Kazuki Onodera)**: *Inter-Order Streak Ratios & Dynamic Per-User F1 Threshold Optimization*: Compute how many consecutive orders a user has skipped an item they previously bought smoothly (`orders_since_last_bought / mean_order_interval`), plus hour-of-day and day-of-week item affinities. Instead of a fixed $0.50$ probability cutoff, optimize the exact expectation of the $F_1$ metric per user basket dynamically.
- **Microsoft ExP / Booking.com Experimentation Playbook**: *SRM Pre-Flight Gate + CUPED Pre-Experiment Covariate Adjustment*: Approximately $6\%\text{--}10\%$ of production A/B tests suffer from Sample Ratio Mismatch due to telemetry drops or client redirects; enforcing a $\chi^2$ SRM blocker ($p < 0.001$) prevents shipping broken treatments, while CUPED using 28-day pre-experiment revenue cuts required sample sizes by up to $50\%$.

---

## Domain 5: Healthcare, Clinical & Medical Claims Playbook (`IndustryType.HEALTHCARE`)

### 5.1 Sub-Domain Taxonomy & Benchmarks
1. **`clinical_outcomes_and_readmission`**: 30-day unplanned hospital readmission (`LACE` / `HOSPITAL` scores), Length of Stay ($\text{LOS}$), in-hospital mortality, **Charlson / Elixhauser** comorbidity adjustment, survival analysis (**Kaplan-Meier / Cox Proportional Hazards**).
   - *Reference Benchmarks*: **MIMIC-III / MIMIC-IV Clinical Database**, **Heritage Health Prize** (Kaggle), **WiDS Datathon ICU Mortality**.
2. **`icu_telemetry_and_sepsis_deterioration`**: High-frequency bedside vital signs & lab trajectories, early sepsis prediction, **SOFA (Sequential Organ Failure Assessment)**, **NEWS2**, Shock Index ($\text{HR}/\text{SBP}$), informative missingness of clinician lab orders.
   - *Reference Competitions*: **PhysioNet / Computing in Cardiology Challenge 2019 (Early Prediction of Sepsis from Clinical Data)**.
3. **`medical_claims_and_billing_integrity`**: Healthcare payer/provider claims auditing, **DRG Upcoding** (inflating Complication/Comorbidity `CC`/`MCC` tiers), **CPT/HCPCS Unbundling** (NCCI edits), phantom billing, and provider peer-group utilization $z$-scores.
   - *Reference Benchmarks*: **CMS Medicare Provider Utilization & Payment Data**, **Kaggle Healthcare Provider Fraud Detection Analysis**.

---

### 5.2 What is Critical vs What to Ignore (`FieldGuidance`)

#### What is Critical (`MANDATORY` / `RECOMMENDED`)
- **De-Identified Patient & Encounter Keys (`patient_id`, `subject_id`, `hadm_id`, `icustay_id`, `claim_id`)**: Mandatory hierarchy separating longitudinal patient identity (`subject_id`) from individual admissions (`hadm_id`). All cross-validation **must use `GroupKFold(groups=patient_id)`** so a chronically ill patient with 12 admissions never leaks across train and test folds!
- **Bedside Vital Signs (`heart_rate`, `sbp`, `systolic_bp`, `dbp`, `diastolic_bp`, `map`, `resp_rate`, `spo2`, `temperature`)**: Core inputs for $\text{NEWS2}$, $\text{qSOFA}$, and hemodynamic ratios (**Shock Index** $= \frac{\text{HR}}{\text{SBP}}$, **Pulse Pressure** $= \text{SBP} - \text{DBP}$, **Mean Arterial Pressure** $\text{MAP} \approx \frac{\text{SBP} + 2\cdot\text{DBP}}{3}$).
- **Clinical Laboratory Biomarkers (`lactate`, `creatinine`, `WBC`, `bilirubin`, `platelets`, `troponin`, `hemoglobin`, `glasgow_coma_scale`)**: **Informative Missingness Rule**: In EHR data, labs are ordered *because* a clinician suspects organ dysfunction (Missing Not At Random — $\text{MNAR}$). Always create explicit binary mask columns (`lactate_was_ordered`, `hours_since_last_lactate`) before causal forward-filling!
- **Diagnosis, Procedure & Severity Codes (`icd10_code`, `drg_code`, `cpt_code`, `charlson_index`, `sofa_score`, `admission_type`)**: Required for risk-adjusted comorbidity scoring and CMS claims peer benchmarking.
- **Clinical Timestamps & Horizons (`admit_time`, `chart_time`, `discharge_time`, `los_days`, `censoring_flag`)**: Establishes strict prediction horizons (e.g., first 24h of ICU admission to predict mortality, or at-discharge snapshot to predict 30-day readmission).

#### What to Ignore / Noise / Leakage Traps (`IGNORE_OR_DROP`)
1. **Unmasked HIPAA Safe Harbor 18 PHI Identifiers (`BLOCKER` Privacy Gate)**:
   - *Patterns*: `ssn`, `patient_name`, `full_name`, `street_address`, `phone_number`, `email`, `mrn_raw`, `exact_dob_over_89`.
   - *Mandate*: Must be tokenized, hashed, or stripped under 45 CFR §164.514(b) Safe Harbor before any LLM prompt or model ingestion.
2. **Post-Outcome & Discharge-Coding Target Leakage (`BLOCKER` Leakage Gate)**:
   - *Patterns*: `discharge_disposition` (e.g., `"Expired"`, `"Hospice"`), `death_date`, `autopsy_flag`, `final_drg_billed_post_discharge`, `total_hospital_charges_at_discharge`, `icu_los_total` (when predicting early 24-hour mortality).
   - *Trap*: ICD-10 discharge diagnoses and final DRG codes are assigned by medical coders *after* the patient is discharged or deceased. Using post-discharge codes in an early-warning admission model is severe lookahead leakage.

---

### 5.3 Exact Analysis Angles (6 Core Angles)

1. **Hemodynamic Trajectory, Shock Index ($\text{HR}/\text{SBP}$) & $\text{SOFA}/\text{NEWS2}$ Early Warning Scoring (PhysioNet Playbook)**:
   - Compute rolling 6-hour vital sign slopes, **Shock Index** ($\text{SI} = \frac{\text{HR}}{\text{SBP}}$; normal $0.5\text{--}0.7$, critical instability $> 0.9$), **Modified Shock Index** ($\frac{\text{HR}}{\text{MAP}}$), and incremental $\Delta\text{SOFA} \ge 2$ across respiratory, coagulation (platelets), hepatic (bilirubin), cardiovascular ($\text{MAP}$/vasopressors), CNS ($\text{GCS}$), and renal (creatinine) systems.
   - *KPIs*: PhysioNet Utility Score (rewards 6–12h early sepsis detection), $\text{AUROC}$, $\text{PR-AUC}$, Sensitivity at Fixed Specificity ($\text{Sens}@85\%\text{Spec}$).
2. **Informative Missingness (MNAR) & Diagnostic Sampling Frequency Profiling**:
   - Quantify the ordering cadence of high-acuity tests (`lactate`, `arterial_blood_gas`, `blood_culture`, `troponin`) per 6-hour shift. In ICU datasets, the *count of lab orders in the last 6 hours* is one of the strongest predictors of clinical deterioration because it captures bedside physician intuition.
   - *KPIs*: Lab Ordering Density (orders/hr), Missingness Odds Ratio against Mortality/Sepsis.
3. **30-Day Unplanned Readmission Risk ($\text{LACE}$ & $\text{HOSPITAL}$ Scores) & Comorbidity Stratification**:
   - Compute **LACE Index**: **L**ength of stay ($1\text{--}7\text{ pts}$), **A**cuity of admission (Emergency $= 3\text{ pts}$), **C**harlson Comorbidity Index ($0\text{--}5\text{ pts}$), and **E**mergency department visits in prior 6 months ($0\text{--}4\text{ pts}$; $\text{LACE} \ge 10$ flags high readmission risk), plus `days_since_previous_discharge`.
   - *KPIs*: 30-Day Unplanned Readmission Rate %, Observed-to-Expected ($\text{O/E}$) Readmission Ratio, Calibration Slope & Brier Score.
4. **Kaplan-Meier Survival Curves, Right-Censoring & Cox Proportional Hazards ($\text{HR}$)**:
   - Model time-to-event (mortality, disease recurrence, or readmission) accounting for **right-censored** patients (lost to follow-up or study end) via Cox PH:
     $$h(t \mid \mathbf{x}) = h_0(t) \exp(\boldsymbol{\beta}^T \mathbf{x})$$
     Verify the proportional hazards assumption via Schoenfeld residuals.
   - *KPIs*: Harrell's Concordance Index ($C\text{-index}$), Hazard Ratios ($\exp(\beta_j)$ with 95% CI), Log-Rank Test $p$-value.
5. **Medical Claims Fraud Audit — DRG Upcoding, CPT Unbundling & Provider Peer-Group $Z$-Scores**:
   - Compare each provider's ratio of highest-severity DRGs (with Major Complication/Comorbidity — `with MCC`) against specialty-adjusted peer benchmarks:
     $$Z_{\text{upcode}}(p) = \frac{\%\text{MCC}_p - \mu_{\text{specialty}}}{\sigma_{\text{specialty}}}$$
   - Audit for **CPT Unbundling** (billing separate component codes on the same `patient_id + service_date` instead of a single comprehensive bundled CPT code), impossible >24-hour daily provider service totals, and beneficiary-sharing rings.
   - *KPIs*: Provider Peer Upcoding $Z$-Score ($> +3.0$ flag), Unbundled Claim Exposure ($), Allowed-to-Billed Charge Ratio.
6. **Clinical Subpopulation Calibration & Algorithmic Fairness Audit**:
   - Audit model calibration (Expected Calibration Error — $\text{ECE}$) and False Negative Rates ($\text{FNR}$) across age, biological sex, race/ethnicity, and payer class (Medicaid/Medicare/Commercial) to prevent systematic under-triage (e.g., pulse oximetry $\text{SpO}_2$ occult hypoxemia bias or healthcare cost-proxy bias).
   - *KPIs*: Subgroup $\text{FNR}$ Parity Gap, Calibration-in-the-Large ($\text{O/E}$ by demographic group), Hosmer-Lemeshow $p$-value.

---

### 5.4 Automated Quality Gates (`services/healthcare_harness`)

| Gate ID | Severity | Validation Logic & Remediation |
| :--- | :--- | :--- |
| `HC-GATE-01` | `blocker` | **HIPAA / PHI Unmasked Identifier Blocker**: Flags raw `ssn`, `patient_name`, `mrn`, `phone`, `address`, or exact `dob` columns in schema/samples. |
| `HC-GATE-02` | `blocker` | **Discharge / Post-Outcome Target Leakage**: Flags `discharge_disposition`, `death_date`, `autopsy_flag`, or post-discharge billing totals when predicting clinical outcomes. |
| `HC-GATE-03` | `blocker` | **Physiological Vital Sign Impossibility**: Flags biologically impossible sample values (`heart_rate <= 0` or `> 300`, `spo2 > 100` or `< 20`, `sbp <= dbp`, `temperature_c < 25` or `> 45`). |
| `HC-GATE-04` | `warning` | **Patient-Level `GroupKFold` Enforcement**: Alerts when `patient_id`/`subject_id` has multiple admissions/rows so patient-grouped splits are enforced. |
| `HC-GATE-05` | `warning` | **Informative Missingness (MNAR) Lab Order Check**: Warns against naive mean imputation when clinical lab columns have high null ratios ($>25\%$), mandating `_is_ordered` indicator masks. |
| `HC-GATE-06` | `warning` | **Claims Upcoding / Billed vs Allowed Amount Anomaly**: Flags negative claim amounts or `allowed_amount > billed_amount` violations in medical claims tables. |

---

### 5.5 Winning Competition Insights (`CompetitionInsight`)
- **PhysioNet Sepsis Challenge 2019 (1st Place — Morrill et al. / Top Ensemble Solutions)**: *Clinician Suspicion Missingness Masks + Signature/Sliding-Window Hemodynamics*: Rather than imputing missing labs and discarding the mask, the number of lab draws in the past 6 hours, time-since-last-measurement (`dt_lactate`, `dt_wbc`), Shock Index ($\text{HR}/\text{SBP}$), and rolling max/min differences over 6h/12h windows drove the top utility scores.
- **MIMIC-IV Readmission & ICU Mortality Benchmarks**: *Strict Patient-Level GroupKFold + Admission-Time vs Discharge-Time Feature Firewall*: Randomly splitting `hadm_id` admissions leaks chronic patient baselines across folds (inflating AUC by $+0.04\text{--}0.08$). Further, ICD-10 diagnosis codes stored in `diagnoses_icd` are coded *at discharge* and must never be used as baseline features for 24-hour ICU mortality prediction (use admission vitals, labs, and *prior* encounter comorbidities only).
- **CMS Medicare Fraud Detection Playbooks**: *Provider Specialty Peer-Normalized Aggregations & Beneficiary Graph Features*: Normalize every provider's cost per beneficiary, procedure-to-visit ratio, and `MCC` upcoding share by their exact specialty and geographic CBSA peer group ($Z$-score), combined with patient-provider bipartite network degree features.

---

## Domain 6: Supply Chain, Logistics & Manufacturing Playbook (`IndustryType.SUPPLY_CHAIN`)

### 6.1 Sub-Domain Taxonomy & Benchmarks
1. **`inventory_optimization_and_replenishment`**: Multi-echelon inventory planning, **ABC-XYZ** value/volatility matrix, dynamic Safety Stock & Reorder Point ($\text{ROP}$), **Stockout Demand Censorship** correction, and **Bullwhip Ratio** diagnostics.
2. **`logistics_otif_and_supplier_lead_time`**: **OTIF (On-Time In-Full)** delivery performance, vendor lead-time variance ($\sigma_{LT}$), freight lane delay bottlenecks, and 3-way warehouse receipt variance.
3. **`manufacturing_quality_oee_and_predictive_maintenance`**: Assembly line defect detection, **Overall Equipment Effectiveness ($\text{OEE} = \text{Availability} \times \text{Performance} \times \text{Quality}$)**, and Remaining Useful Life ($\text{RUL}$) prognostic health management.
   - *Reference Competitions*: **Bosch Production Line Performance** (Kaggle, 2016), **NASA C-MAPSS Turbofan Engine Degradation Benchmark**.

---

### 6.2 What is Critical vs What to Ignore (`FieldGuidance`)

#### What is Critical (`MANDATORY` / `RECOMMENDED`)
- **SKU, Asset & Facility Identifiers (`sku_id`, `item_id`, `part_id`, `machine_id`, `unit_number`, `warehouse_id`, `supplier_id`, `station_id`)**: Defines the physical inventory unit (`sku_id x warehouse_id`) or run-to-failure industrial asset (`unit_number`). Machine/engine IDs **must be grouped via `GroupKFold(groups=machine_id)`** so sensor trajectories from the same physical unit never span train and validation splits.
- **Inventory Position & Stockout State (`on_hand_inventory`, `stockout_flag`, `in_transit_qty`, `backorder_qty`, `safety_stock`, `reorder_point`)**: **Demand Censorship Rule**: When `on_hand_inventory == 0` (or `stockout_flag == 1`), observed `sales_qty` is **right-censored** below true demand!
- **Procurement & Logistics Timestamps (`order_date`, `promised_delivery_date`, `actual_delivery_date`, `ship_date`, `lead_time_days`)**: Drives actual lead time ($LT = \text{actual\_delivery} - \text{order\_date}$), lead-time standard deviation ($\sigma_{LT}$), and $\text{OTIF}$ compliance.
- **Order vs Delivered Quantities & Unit of Measure (`ordered_qty`, `delivered_qty`, `demand_qty`, `uom`, `unit_cost`)**: Required for In-Full fill rate ($\frac{\text{delivered\_qty}}{\text{ordered\_qty}}$), Bullwhip variance ratio, and Unit-of-Measure ($\text{UoM}$: Each vs Case vs Pallet) consistency checks.
- **Manufacturing Telemetry, Cycle Counter & Operating Settings (`cycle`, `rul`, `sensor_*`, `op_setting_*`, `line_id`, `station_timestamp`, `scrap_qty`, `downtime_minutes`)**: Essential for NASA C-MAPSS operating-regime clustering, piecewise-linear $\text{RUL}$ target engineering, Bosch station-path sequence extraction, and $\text{OEE}$ calculation.

#### What to Ignore / Noise / Leakage Traps (`IGNORE_OR_DROP`)
1. **Post-Inspection / Post-Failure Scrap & Recall Columns (`BLOCKER` Target Leakage)**:
   - *Patterns*: `scrap_reason_code`, `post_failure_repair_cost`, `warranty_claim_id`, `recall_batch_flag`, `final_qc_rejection_notes`, `failure_timestamp` (when predicting in-line defect or pre-failure $\text{RUL}$).
2. **Unadjusted Stockout-Censored Sales Treated as Unconstrained Demand (`BIAS_TRAP`)**:
   - Feeding raw `sales_qty = 0` during a 14-day stockout into a replenishment algorithm causes a **death spiral**: the model concludes demand dropped to zero, lowers the Reorder Point ($\text{ROP}$), and triggers permanent stockouts.
3. **Zero-Variance Constant Sensors & Internal ERP Print Sequence Numbers (`IGNORE_OR_DROP`)**:
   - E.g., constant sensors `s_1, s_5, s_6, s_10, s_16, s_18, s_19` in NASA C-MAPSS FD001 or static WMS label print IDs.

---

### 6.3 Exact Analysis Angles (6 Core Angles)

1. **Stockout Demand Censorship Audit & True Unconstrained Demand Reconstruction**:
   - Identify all `(sku_id, warehouse_id, date)` rows where `on_hand_inventory == 0` or `stockout_flag == 1`.
   - Flag censored periods and impute unconstrained demand $\hat{D}_t$ using pre-stockout seasonal velocity, Poisson/Tobit censored regression, or out-of-stock duration scaling before computing forecast baselines or Safety Stock.
   - *KPIs*: Stockout Rate %, Lost Sales Opportunity ($), Censored vs Uncensored Demand Bias %.
2. **ABC-XYZ Segmentation & Stochastic Safety Stock / Reorder Point ($\text{ROP}$) Optimization**:
   - Classify SKUs by **ABC** (Annual Dollar Usage: $A = \text{top } 80\%\text{ value}, B = 15\%, C = 5\%$) and **XYZ** (Coefficient of Variation of Demand $CV = \frac{\sigma_D}{\mu_D}$: $X < 0.5, Y \in [0.5, 1.0], Z > 1.0$).
   - Compute dynamic **Safety Stock** and **Reorder Point ($\text{ROP}$)** under joint demand and supplier lead-time uncertainty:
     $$\text{Safety Stock (SS)} = Z_{\alpha} \times \sqrt{\overline{LT} \cdot \sigma_D^2 + \bar{D}^2 \cdot \sigma_{LT}^2}, \quad \text{ROP} = \bar{D} \cdot \overline{LT} + \text{SS}$$
   - *KPIs*: Cycle Service Level ($\alpha$ %), Fill Rate %, Inventory Turnover, Days Inventory Outstanding ($\text{DIO}$), Excess & Obsolete ($\text{E\&O}$) Inventory $.
3. **Supplier OTIF (On-Time In-Full) Reliability & Lead-Time Variance ($\sigma_{LT}$) Decomposition**:
   - Notice that in the Safety Stock formula above, $\sigma_{LT}^2$ is multiplied by $\bar{D}^2$ — meaning **supplier lead-time inconsistency ($\sigma_{LT}$) inflates required safety stock far more than mean lead time ($\overline{LT}$)**!
   - Score each supplier/lane on:
     $$\text{On-Time} = \mathbb{I}(\text{actual\_date} \le \text{promised\_date}), \quad \text{In-Full} = \mathbb{I}(\text{delivered\_qty} \ge \text{ordered\_qty}), \quad \text{OTIF} = \text{On-Time} \wedge \text{In-Full}$$
   - *KPIs*: Supplier $\text{OTIF}$ %, Lead-Time Standard Deviation $\sigma_{LT}$ (days), Vendor Fill Rate %.
4. **Bullwhip Effect Amplification Ratio Across Supply Chain Echelons**:
   - Quantify variance amplification from customer sell-through demand ($D$) to replenishment purchase orders ($O$):
     $$\text{Bullwhip Ratio (BWR)} = \frac{\text{Var}(O_t) / \mathbb{E}[O_t]}{\text{Var}(D_t) / \mathbb{E}[D_t]}$$
     A $\text{BWR} > 1.0$ diagnoses order batching, promotional forward-buying, or reactive forecast updating.
   - *KPIs*: Bullwhip Ratio ($\text{BWR}$), Order-to-Demand Volatility Multiplier.
5. **Assembly Line Station-Path Sequence & Cycle-Time Anomaly Detection (Bosch 1st Place Playbook)**:
   - Reconstruct each part's chronological routing signature across production stations (`L0_S0 -> L0_S1 -> L1_S24...`), compute `entry_timestamp`, `exit_timestamp`, `total_line_duration`, and station transition time deltas, and group contiguous parts entering the same station at identical timestamps (Faron's sequence features).
   - Compute **Overall Equipment Effectiveness**:
     $$\text{OEE} = \underbrace{\left(\frac{\text{Run Time}}{\text{Planned Production Time}}\right)}_{\text{Availability}} \times \underbrace{\left(\frac{\text{Ideal Cycle Time} \times \text{Total Count}}{\text{Run Time}}\right)}_{\text{Performance}} \times \underbrace{\left(\frac{\text{Good Count}}{\text{Total Count}}\right)}_{\text{Quality (FPY)}}$$
   - *KPIs*: Matthews Correlation Coefficient ($\text{MCC}$ — Bosch competition metric), First Pass Yield ($\text{FPY}$ %), $\text{OEE}$ % (World-class benchmark $\ge 85\%$), Scrap Rate %.
6. **Piecewise-Linear Remaining Useful Life ($\text{RUL}$) & Operating-Regime Normalized Degradation (NASA C-MAPSS Playbook)**:
   - Cluster operational settings (`op_setting_1..3`: altitude, Mach number, throttle resolver angle) into discrete operating regimes ($k=6$ in C-MAPSS FD002/FD004) and $Z$-normalize sensor readings *within each operating regime* ($z_{s,r} = \frac{x_s - \mu_{s,r}}{\sigma_{s,r}}$) so flight-condition changes are not confused with mechanical degradation.
   - Cap training target $\text{RUL}$ with a **piecewise-linear knee** at $R_{\max} = 125$ cycles ($\text{RUL}_{\text{target}} = \min(\text{RUL}, 125)$) because brand-new engines show flat healthy telemetry until degradation onset.
   - *KPIs*: $\text{RUL}$ Root Mean Squared Error ($\text{RMSE}$), NASA Asymmetric Scoring Function $S = \sum d_i$ (penalizes late over-predictions $\hat{y} > y$ exponentially more than early conservative warnings).

---

### 6.4 Automated Quality Gates (`services/supply_chain_harness`)

| Gate ID | Severity | Validation Logic & Remediation |
| :--- | :--- | :--- |
| `SC-GATE-01` | `blocker` | **Post-Failure / Post-Inspection Scrap Target Leakage**: Flags `scrap_reason`, `post_failure_repair_cost`, `warranty_claim`, or `failure_timestamp` in pre-failure predictive models. |
| `SC-GATE-02` | `blocker` | **Physical Impossibility — Negative Inventory or Negative Lead Time**: Flags rows where `on_hand_inventory < 0`, `lead_time_days < 0`, or `actual_delivery_date < order_date`. |
| `SC-GATE-03` | `warning` | **Stockout Demand Censorship Bias**: Detects rows where `on_hand_inventory == 0` (or `stockout_flag == 1`) alongside `sales/demand == 0`, mandating demand uncensoring before replenishment modeling. |
| `SC-GATE-04` | `warning` | **Unit-of-Measure (UoM) / Bill-of-Materials Scale Mismatch**: Warns when mixed units (`EACH`, `CASE`, `PALLET`, `KG`, `LB`) appear in `uom` without base-unit conversion. |
| `SC-GATE-05` | `warning` | **Bullwhip Order Variance Amplification**: Flags SKUs where replenishment order variance exceeds customer demand variance ($\text{Var}(\text{Order}) > 1.5 \times \text{Var}(\text{Demand})$). |
| `SC-GATE-06` | `warning` | **Asset / Engine Run-to-Failure `GroupKFold` Enforcement**: Alerts when multiple cycles share a `machine_id`/`unit_number`, prohibiting random row splits across degradation trajectories. |

---

### 6.5 Winning Competition Insights (`CompetitionInsight`)
- **Bosch Production Line Performance (1st Place & Faron's Magic Features)**: *Station-Path Binary Footprints & Chronological Part-Sequence Lead/Lag Deltas*: Parts manufactured consecutively in the same station batch share identical failure regimes. Ordering parts by `(start_station_timestamp, part_id)` and computing lead/lag timestamp diffs and contiguous duplicate-feature cluster sizes boosted Matthews Correlation Coefficient ($\text{MCC}$) more than 2,000 raw sensor splits.
- **NASA C-MAPSS Prognostics Benchmark (1st Place PHM Solutions)**: *Operating-Regime Conditional Z-Scoring + Piecewise-Linear RUL Cap at 125 Cycles*: Raw turbofan sensor readings fluctuate wildly across 6 flight operating conditions, masking subtle degradation trends. Normalizing each sensor by its operating-cluster mean/std and capping training RUL at $125\text{--}130$ cycles reduces test RMSE by $>25\%$ and avoids over-penalization on the asymmetric PHM late-prediction loss.
- **Retail & Distribution Inventory Replenishment Playbooks**: *Lead-Time Variance ($\sigma_{LT}$) Prioritization + Tobit/Poisson Stockout Uncensoring*: Cutting a vendor's lead-time standard deviation $\sigma_{LT}$ from $7$ days to $2$ days reduces required Safety Stock more than cutting mean lead time from $14$ days to $10$ days; always uncensor stockout days (`inventory == 0`) before fitting safety stock parameters.

---

## Domain 7: HR, Workforce & People Analytics Playbook (`IndustryType.HR`)

### 7.1 Sub-Domain Taxonomy & Benchmarks
1. **`attrition_retention_and_survival`**: Voluntary vs involuntary turnover modeling, **Right-Censored Kaplan-Meier & Cox Proportional Hazards** tenure survival, role stagnation & promotion velocity, flight-risk driver attribution.
   - *Reference Benchmarks*: **IBM HR Analytics Employee Attrition & Performance**, **Kaggle Employee Turnover Survival Benchmarks**.
2. **`compensation_pay_equity_and_rewards`**: **Compa-Ratio** & Range Penetration analysis, **Mincer Log-Wage Regression**, **Oaxaca-Blinder Pay Equity Decomposition** (explained job factors vs unexplained demographic gap), total rewards & merit calibration fairness.
3. **`talent_acquisition_and_workforce_productivity`**: Hiring & promotion funnel **EEOC Four-Fifths ($80\%$)** adverse impact testing, **Bradford Factor** ($B = S^2 \times D$) absenteeism disruption scoring, overtime burnout telemetry, manager span-of-control & 9-Box performance drift.

---

### 7.2 What is Critical vs What to Ignore (`FieldGuidance`)

#### What is Critical (`MANDATORY` / `RECOMMENDED`)
- **Employee & Organizational Hierarchy Keys (`employee_id`, `manager_id`, `department`, `job_family`, `job_level`, `grade`, `location`)**: Mandatory for controlling legitimate job-structural covariates in pay equity models, auditing manager-specific attrition clusters ("people leave managers, not companies"), and verifying span-of-control ratios.
- **Tenure, Progression & Survival Event Fields (`hire_date`, `tenure_years`, `years_in_current_role`, `years_since_last_promotion`, `attrition_flag`, `event_observed`, `voluntary_flag`)**: **Right-Censoring Rule**: `tenure_years` + `attrition_flag` form a survival pair $(T_i, \delta_i)$ where active employees ($\delta_i = 0$) are **right-censored** at the snapshot date. Furthermore, separate **voluntary quits** (regrettable flight risk) from **involuntary terminations / layoffs**.
- **Compensation & Pay Band Architecture (`base_salary`, `total_comp`, `pay_grade_midpoint`, `compa_ratio`, `last_raise_pct`, `stock_option_level`)**: Required for $\text{Compa-Ratio} = \frac{\text{Base Salary}}{\text{Pay Grade Midpoint}}$ (normal band: $0.80\text{--}1.20$) and log-salary Mincer regressions.
- **Workload, Absenteeism & Engagement Signals (`overtime_hours`, `overtime_flag`, `absence_spells_count`, `absence_total_days`, `engagement_score`, `performance_rating`, `commute_distance`)**: Drives the **Bradford Factor** ($B = S^2 \times D$) and burnout interaction features (`overtime_hours == High AND compa_ratio < 0.90`).
- **Protected Demographic Attributes (`gender`, `race_ethnicity`, `age_group`, `veteran_status`, `disability_status`)**: **Audit-Only Governance Rule**: Must be used **exclusively for fairness, EEOC $4/5\text{ths}$ Disparate Impact, and Oaxaca-Blinder pay equity auditing** — **never** as direct predictive inputs in automated hiring, promotion, or individual flight-risk scoring models!

#### What to Ignore / Noise / Leakage Traps (`IGNORE_OR_DROP`)
1. **Post-Termination / Offboarding Target Leakage (`BLOCKER` Leakage Gate)**:
   - *Patterns*: `termination_date`, `termination_reason`, `exit_interview_score`, `severance_amount`, `cobra_enrollment_flag`, `offboarding_status`, `rehire_eligibility_flag`.
   - *Trap*: Populated only *after* an employee resigns or is terminated. Including them in an attrition model yields fake $1.00$ accuracy and zero predictive utility for active employees.
2. **Direct Employee National IDs, Home Addresses & Unmasked PII (`BLOCKER` Privacy Gate)**:
   - *Patterns*: `ssn`, `national_id`, `tax_id`, `passport_number`, `home_street_address`, `personal_phone`, `bank_routing_number`.
3. **Static Administrative Constants (`IGNORE_OR_DROP`)**:
   - *Patterns*: `over_18 = 'Y'`, `standard_hours = 80`, `employee_count = 1` (classic constant columns in the IBM HR Attrition dataset that carry zero entropy).

---

### 7.3 Exact Analysis Angles (6 Core Angles)

1. **Right-Censored Tenure Survival Analysis (Kaplan-Meier & Cox Proportional Hazards)**:
   - Avoid comparing mean tenure of leavers vs stayers (which introduces severe **right-censoring bias** because active employees' future quit dates are unobserved).
   - Estimate the survival function $\hat{S}(t) = \prod_{t_i \le t}\left(1 - \frac{d_i}{n_i}\right)$ to locate critical turnover cliffs (e.g., 90-day onboarding cliff, 1-year cliff, and 2-year stock-vesting cliff), and fit **Cox Proportional Hazards** $h(t \mid \mathbf{x}) = h_0(t)\exp(\boldsymbol{\beta}^T \mathbf{x})$ using **Role Stagnation Ratio** ($\frac{\text{years\_in\_current\_role}}{\text{total\_tenure} + \epsilon}$) and **Promotion Lag** ($\text{years\_since\_last\_promotion}$).
   - *KPIs*: Median Survival Tenure, Hazard Ratios ($\text{HR} = e^{\beta}$), Concordance Index ($C\text{-index}$), Regrettable Voluntary Attrition Rate %.
2. **Mincer Log-Salary Regression & Oaxaca-Blinder Pay Equity Decomposition**:
   - Fit structural log-compensation regression controlling for legitimate business factors $\mathbf{X}$ (`job_level`, `job_family`, `location_tier`, `tenure`, `performance_rating`):
     $$\ln(\text{Salary}_i) = \beta_0 + \mathbf{X}_i^T \boldsymbol{\beta} + \gamma \cdot \text{ProtectedGroup}_i + \epsilon_i$$
   - Apply **Oaxaca-Blinder Decomposition** between reference group $A$ and comparison group $B$:
     $$\overline{\ln W}_A - \overline{\ln W}_B = \underbrace{(\bar{\mathbf{X}}_A - \bar{\mathbf{X}}_B)^T \hat{\boldsymbol{\beta}}_A}_{\text{Explained (Endowments: Level/Role/Tenure)}} + \underbrace{\bar{\mathbf{X}}_B^T (\hat{\boldsymbol{\beta}}_A - \hat{\boldsymbol{\beta}}_B) + (\hat{\beta}_{0A} - \hat{\beta}_{0B})}_{\text{Unexplained (Adjusted Pay Equity Gap)}}$$
   - Flag individual employees whose negative studentized residual falls below $-1.96\sigma$ for immediate pay-equity remediation adjustment.
   - *KPIs*: Unadjusted Raw Pay Gap %, **Adjusted Unexplained Pay Gap %** (Target: $< 1\%\text{--}2\%$ and statistically insignificant $p > 0.05$), Compa-Ratio ($\frac{\text{Salary}}{\text{Midpoint}}$).
3. **EEOC Four-Fifths ($80\%$) Disparate Impact & Talent Funnel Fairness Audit**:
   - Across every stage of hiring (Application $\to$ Screen $\to$ Onsite $\to$ Offer), promotion, and performance calibration, compute the selection rate $SR_g$ for each demographic group $g$ and compare against the highest-selected reference group $SR_{\max}$:
     $$\text{Disparate Impact Ratio (DIR)} = \frac{SR_{\text{protected}}}{SR_{\max}}$$
   - Under the **EEOC Uniform Guidelines on Employee Selection Procedures**, $\text{DIR} < 0.80$ ($4/5\text{ths}$) triggers an adverse impact warning, tested for statistical significance via Fisher's Exact Test / two-proportion $Z$-test ($|Z| > 1.96$).
   - *KPIs*: Disparate Impact Ratio ($\text{DIR} \ge 0.80$), Fisher's Exact $p$-value, Offer Acceptance Rate %.
4. **Bradford Factor Absenteeism ($B = S^2 \times D$) & Overtime Burnout Interaction Analysis**:
   - Distinguish chronic short-spell unplanned disruption from single long medical leaves using the **Bradford Factor**:
     $$B = S^2 \times D$$
     where $S$ is the count of separate absence instances (spells) and $D$ is total days absent over 52 weeks (typical HR review thresholds: $B \ge 51$ advisory, $B \ge 200$ intervention, $B \ge 500$ critical).
   - Cross-tabulate high Bradford scores and excessive overtime (`overtime_hours > 15% of base hours`) against under-market Compa-Ratio ($< 0.92$) to pinpoint acute burnout flight risk.
   - *KPIs*: Bradford Score $B$, Burnout Flight-Risk Cohort Share %, Unplanned Absenteeism Rate %.
5. **Manager Span-of-Control, Organizational Network & Manager-Clustered Attrition Audit**:
   - Group org-chart reporting lines (`employee_id -> manager_id`) to audit **Span of Control** (direct reports per manager: optimal $5\text{--}10$; $< 3$ indicates top-heavy micro-management layering; $> 15$ indicates under-supported supervision).
   - Compute manager-level empirical Bayes shrinkage attrition rates to distinguish toxic or overloaded managers from company-wide baseline turnover.
   - *KPIs*: Mean/Median Span of Control, Organizational Depth (Layers from CEO), Manager-Specific Attrition Excess $Z$-Score.
6. **Quality-of-Hire, 9-Box Performance Calibration Drift & Early 90-Day Turnover**:
   - Link recruiting source/interviewer scores to first-year performance ratings and 90-day onboarding survival, while auditing manager performance ratings for leniency/central-tendency compression across departments.
   - *KPIs*: 90-Day New-Hire Failure Rate %, Time-to-Fill (days), First-Year Quality-of-Hire Index.

---

### 7.4 Automated Quality Gates (`services/hr_harness`)

| Gate ID | Severity | Validation Logic & Remediation |
| :--- | :--- | :--- |
| `HR-GATE-01` | `blocker` | **Post-Termination / Offboarding Target Leakage**: Flags `termination_date`, `termination_reason`, `exit_interview_score`, `severance_amount`, or `offboarding_status` when modeling attrition. |
| `HR-GATE-02` | `blocker` | **Invalid Negative or Zero Compensation / Compa-Ratio**: Flags sample rows where `salary <= 0`, `compa_ratio <= 0`, or `tenure < 0`. |
| `HR-GATE-03` | `warning` | **Protected Demographic Attribute Direct Feature & EEOC 4/5ths Governance**: Flags `gender`, `race`, `ethnicity`, `age`, `disability`, or `religion` columns so they are restricted to fairness/pay-equity auditing (`DIR >= 0.80`) and excluded from direct employee scoring splits. |
| `HR-GATE-04` | `warning` | **Right-Censored Tenure Survival Bias**: Alerts when `tenure` and `attrition` coexist, warning against naive OLS/mean tenure comparisons without Kaplan-Meier / Cox right-censoring. |
| `HR-GATE-05` | `warning` | **Small-Cell Privacy & $k$-Anonymity ($k < 5$) Risk**: Warns when grouping survey or compensation slices produces cell counts $< 5$ employees that could re-identify individuals. |
| `HR-GATE-06` | `warning` | **Organizational Hierarchy Self-Loop / Span-of-Control Anomaly**: Flags rows where `employee_id == manager_id` or extreme span-of-control outliers. |

---

### 7.5 Winning Competition & People Analytics Insights (`CompetitionInsight`)
- **Employee Attrition & Survival Benchmarks**: *Cox Proportional Hazards with Role Stagnation Ratios vs Binary Classification*: Treating attrition as a static binary label ignores whether an employee quit after 3 months vs 8 years and biases estimates on active right-censored employees. Modeling hazard rates $h(t)$ with `stagnation_ratio = years_in_current_role / max(tenure_years, 0.5)`, `compa_ratio`, and `overtime x commute_distance` interaction terms captures both *who* is at risk and *when* the next turnover cliff occurs.
- **Institutional Pay Equity Audits (Oaxaca-Blinder & Mincer Standard)**: *Never Report Uncontrolled Raw Wage Averages Alone*: Unadjusted median pay gaps conflate representation across job levels (e.g., engineering vs administrative headcount) with equal-pay-for-equal-work compliance. Always report both the **Unadjusted Raw Gap** (representation/pipeline metric) and the **Oaxaca-Blinder Unexplained Residual Gap** controlling for Job Family, Level, Location, and Tenure, alongside individual $>1.96\sigma$ underpaid remediation lists.
- **Workforce Operations & Absenteeism Playbooks**: *Bradford Factor ($B = S^2 \times D$) + Zero-Variance Constant Pruning*: In HR datasets (such as the IBM HR Attrition benchmark), always drop constant administrative fields (`Over18`, `StandardHours`, `EmployeeCount`) first, and transform raw absence logs into the quadratic spell-weighted Bradford score ($S^2 \times D$) to separate acute disengagement streaks from legitimate medical leave.
