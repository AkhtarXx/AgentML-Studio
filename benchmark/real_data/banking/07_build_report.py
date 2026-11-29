"""Build the final deliverables:
- benchmark/real_data/banking_validation.json
- benchmark/real_data/banking_validation_report.md

Pulls the saved measurement results (results/*.json) and full-fidelity
diagnostics (results/fulldetails_*.json), recomputes corrected GMSC ground
truth (the mirror uses 'NA' strings, not empty fields), and assembles the
adjudicated quirk ledger with cross-checked evidence.
"""
import csv
import json
import os

from common import DATA_DIR, RESULTS_DIR, ensure_imports

runner = ensure_imports()

OUT_JSON = os.path.normpath(os.path.join(RESULTS_DIR, "..", "..", "banking_validation.json"))
OUT_MD = os.path.normpath(os.path.join(RESULTS_DIR, "..", "..", "banking_validation_report.md"))

GMSC_CSV = f"{DATA_DIR}/gmsc_cs_training.csv"


def load(fname):
    with open(f"{RESULTS_DIR}/{fname}", encoding="utf-8") as f:
        return json.load(f)


def fix_gmsc_ground_truth():
    """The first run counted only '' as null; the mirror encodes NaN as 'NA'.
    Recompute honest NA-based ground truth and patch results/gmsc.json."""
    n = 0
    mi_na = dep_na = mi_na_100k = dep_na_100k = 0
    age0_row = None
    with open(GMSC_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n += 1
            mi = (row.get("MonthlyIncome") or "").strip()
            dep = (row.get("NumberOfDependents") or "").strip()
            if mi.upper() == "NA":
                mi_na += 1
                if n <= 100_000:
                    mi_na_100k += 1
            if dep.upper() == "NA":
                dep_na += 1
                if n <= 100_000:
                    dep_na_100k += 1
            if age0_row is None and (row.get("age") or "").strip() == "0":
                age0_row = n
    gt_fix = {
        "full_monthly_income_na": mi_na,
        "full_monthly_income_na_rate": round(mi_na / n, 4),
        "full_dependents_na": dep_na,
        "full_dependents_na_rate": round(dep_na / n, 4),
        "used_100k_monthly_income_na": mi_na_100k,
        "used_100k_dependents_na": dep_na_100k,
        "age_0_row_index": age0_row,
        "age_0_in_first_10k_findings_sample": bool(age0_row and age0_row <= 10_000),
        "age_0_in_first_100k_profiled_rows": bool(age0_row and age0_row <= 100_000),
        "mirror_note": "JLZml mirror preserves Kaggle NaN as literal 'NA' strings (verified); profiler _NULL_STRINGS includes 'na' so they parse as nulls.",
    }
    path = f"{RESULTS_DIR}/gmsc.json"
    doc = load("gmsc.json")
    doc["ground_truth"]["full_file"].update(gt_fix)
    runner.save_json(path, doc)
    print(f"[gmsc ground-truth fixed] {gt_fix}")
    return gt_fix


def build():
    german = load("german_credit.json")
    bank = load("bank_marketing.json")
    taiwan = load("taiwan_default.json")
    gmsc = load("gmsc.json")
    fd = {k: load(f"fulldetails_{k}.json") for k in
          ["german_raw", "german_schema", "bank", "taiwan_native", "taiwan_doc", "gmsc"]}

    # --- light consistency checks that the curated evidence matches the payloads ---
    g7 = next(g for g in fd["german_schema"]["primary_harness"]["gate_results"] if g["gate_id"] == "BNK-GATE-07")
    assert abs(g7["evidence"]["adverse_impact_ratio"] - 0.8179) < 1e-3, g7["evidence"]
    tw7 = next(g for g in fd["taiwan_doc"]["primary_harness"]["gate_results"] if g["gate_id"] == "BNK-GATE-07")
    assert abs(tw7["evidence"]["adverse_impact_ratio"] - 0.9656) < 1e-3, tw7["evidence"]
    g_f09 = next(f for f in fd["german_schema"]["primary_harness"]["real_data_findings"] if f["finding_id"] == "BNK-FIND-09")
    assert g_f09["metric_value"]["strongly_non_monotone"] == ["duration_months", "age_years"]
    bk_f01 = next(f for f in fd["bank"]["primary_harness"]["real_data_findings"] if f["finding_id"] == "BNK-FIND-01")
    assert "13.176" in bk_f01["interpretation"]
    gm_f07 = next(f for f in fd["gmsc"]["primary_harness"]["real_data_findings"] if f["finding_id"] == "BNK-FIND-07")
    assert "96/98" in json.dumps(gm_f07["metric_value"])
    print("[consistency checks] curated evidence matches saved payloads")

    gmsc_gt_fix = fix_gmsc_ground_truth()
    gmsc = load("gmsc.json")  # re-load with corrected NA ground truth

    gv = {v["variant"]: v for v in german["variants"]}
    tv = {v["variant"]: v for v in taiwan["variants"]}
    bk = bank["variants"][0]
    gm = gmsc["variants"][0]

    datasets = []

    # ---------------- German Credit ----------------
    datasets.append({
        "name": "German Credit (UCI 144, StatLog) — 1000 rows x 21 attrs, headerless",
        "source_url": "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
        "rows_seen": 1000,
        "rows_used": 1000,
        "expected_industry": "banking",
        "routed_industry": {
            "raw_auto_named": {"industry": gv["raw_auto_named"]["routed_industry"], "confidence": gv["raw_auto_named"]["confidence"]},
            "documented_schema": {"industry": gv["documented_schema"]["routed_industry"], "confidence": gv["documented_schema"]["confidence"]},
        },
        "routing_correct": {"raw_auto_named": False, "documented_schema": True},
        "expected_quirks": [
            "Target coded 1=good / 2=bad (no zeros) — is the coding detected and decoded?",
            "Fair lending: personal_status_sex AND foreign_worker are protected/proxy columns (ECOA/Reg B)",
            "WoE non-monotonicity on real credit features (duration, age)",
            "70/30 class split (700 good / 300 bad)",
        ],
        "quirks_caught": [
            {"quirk": "target_coding_1_good_2_bad",
             "evidence": "BNK-GATE-07 decodes the StatLog coding to compute Adverse Impact Ratio on 'class': AIR=0.8179 with group favorable rates A93=0.734/A92=0.648/A91=0.600/A94=0.728 (1=good decoded as favorable); BNK-FIND-04 reports 'Empirical default/fraud rate=30.00%' (=300 bad/1000)"},
            {"quirk": "fair_lending personal_status_sex",
             "evidence": "BNK-GATE-07 [warning]: direct protected ['personal_status_sex'] + proxy ['age_years']; AIR=0.8179 (above the 0.80 four-fifths bar but gate still fails on presence of protected class)"},
            {"quirk": "woe_non_monotonicity",
             "evidence": "BNK-FIND-09 [warning]: STRONGLY NON-MONOTONE WoE on duration_months (4 reversals, cumulative wrong-direction 1.86) and age_years (5 reversals, 1.44); supplies monotone_constraints vector {duration_months:0, credit_amount:1, age_years:0, installment_rate:1, existing_credits:-1}"},
            {"quirk": "70_30_class_split",
             "evidence": "BNK-FIND-04: empirical event rate 30.00% matches ground truth (700 good / 300 bad); BNK-GATE-05 correctly passes — 30% is real but below the <5% 'severe' definition"},
        ],
        "quirks_missed": [
            {"quirk": "fair_lending foreign_worker",
             "what_was_missed": "foreign_worker (A201=963 / A202=37) is a national-origin-related protected proxy in the StatLog schema but is NOT in BNK-GATE-07's protected/proxy token lists; the gate fired without it",
             "note": "half of the fair-lending quirk caught (sex/marital via personal_status_sex), nationality proxy missed"},
        ],
        "seconds": {"raw_auto_named": gv["raw_auto_named"]["seconds"], "documented_schema": gv["documented_schema"]["seconds"]},
        "notable_findings": [
            "Raw auto-named variant (col_1..col_21, identical bytes) routes general conf 0.156: 0 banking gates, only 4 generic findings — full name-dependence demonstration",
            "BNK-GATE-06 misfire: proposes duration_months as a GroupKFold/OOT 'entity/temporal key' — it is neither an ID nor a timestamp",
            "BNK-FIND-01 [critical] flags checking_status (IV=0.661) as 'suspiciously high IV / post-event leakage' — it is a legitimate application-time feature; the IV>0.5 heuristic escalates the strongest real predictor to critical",
            "BNK-FIND-03 AML scan: max amount z=5.37, 30 hits in the $8k-$10k structuring band, 36.1% dollar-weighted event share",
            "Shared-runner trap: load_rows' header sniffer (has_header=None) mistakes the first data row for a header on this file (999 vs 1000 rows) — has_header=False required",
        ],
    })

    # ---------------- Bank Marketing ----------------
    datasets.append({
        "name": "Bank Marketing (UCI 222) bank-additional-full.csv — 41,188 rows x 20 attrs + target y",
        "source_url": "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        "rows_seen": 41188,
        "rows_used": 41188,
        "expected_industry": "banking",
        "routed_industry": {"native_header": {"industry": bk["routed_industry"], "confidence": bk["confidence"]}},
        "routing_correct": {"native_header": True},
        "expected_quirks": [
            "duration is POST-OUTCOME leakage (known only after the call ends; UCI docs say discard it for realistic models)",
            "~11% yes/no target imbalance (4,640/41,188)",
            "pdays=999 sentinel = 'not previously contacted' (96.3% of rows)",
            "Routing: does a 'marketing' dataset route banking or ecommerce/marketing?",
        ],
        "quirks_caught": [
            {"quirk": "duration_post_outcome_leakage",
             "evidence": "core_stat_target_leakage_auroc [critical]: 'duration' alone separates 'y' with AUROC 0.967 ('a single feature this discriminative almost always indicates post-outcome leakage'); sota_stat_collinearity reports top pair duration->y (Pearson 0.497). CAVEAT: the banking-specific BNK-GATE-01 PASSED (name-blind: 'no post-default recovery, collection, or charge-off leakage columns') — the catch came from the generic statistical layer, not the banking leakage gate"},
            {"quirk": "11pct_yes_imbalance",
             "evidence": "core_stat_class_imbalance [warning] fires on 'y' — but reports minority_share=3.34% (334/10,000) instead of the true 11.27% (4,640/41,188): the orchestrator's findings sample is the FIRST 10k rows and the file is chronologically sorted, so the earliest months (low yes-rate) dominate. Direction correct, magnitude order-biased"},
            {"quirk": "routing banking not ecommerce/marketing",
             "evidence": "Routed banking/credit_risk_and_default conf 0.716 via signals default->default, loan->loan, combo:credit_risk_indicators; ecommerce matched_signals EMPTY — 'marketing'/'campaign' tokens did not flip it"},
        ],
        "quirks_missed": [
            {"quirk": "pdays_999_sentinel",
             "what_was_missed": "39,673/41,188 rows (96.3%) carry pdays=999 ('not previously contacted'); no gate or finding mentions pdays — BNK-FIND-07's sentinel rules cover only -7/-8/-9, 96/98-named-counts, days_employed>100k, age<18, prob>1, util>150%",
             "note": "the single most dominant sentinel value in the file is invisible"},
        ],
        "seconds": {"native_header": bk["seconds"]},
        "notable_findings": [
            "BNK-FIND-01 [critical] TARGET MIS-PICK: it anchors on the credit-status FEATURE column 'default' (yes/no/unknown) instead of the real target 'y' — computes nonsense IV=13.18 for job->default and flags job/education/marital/loan/y/day_of_week/housing as 'suspiciously high IV / post-event leakage'",
            "BNK-GATE-05 and BNK-GATE-07 also anchor on 'default': gate 7's AIR=1.0 with all-group favorable rates 1.0 (0 positives in the first-10k sample) is degenerate; BNK-FIND-04 reports event rate 0.00% instead of the true 11.27%",
            "core_stat_zero_inflation flags 'previous' zero_share=1.0 (true full-file zero share 85.5% — first-10k artifact again)",
            "sota collinearity correctly reports the macro-index block emp.var.rate/cons.price.idx/cons.conf.idx/nr.employed at |r|=1.000",
            "Shared-runner gaps (recorded, not fixed): UCI 222 zip is a ZIP-OF-ZIPS that runner._open_maybe_zip cannot open (manual nested extraction needed); the semicolon delimiter is not sniffed (would parse as 1 whitespace column) — delimiter=';' passed explicitly",
        ],
    })

    # ---------------- Taiwan ----------------
    datasets.append({
        "name": "Taiwan Default of Credit Card Clients (UCI 350, GitHub CSV mirror) — 30,000 rows x 25 cols",
        "source_url": "https://raw.githubusercontent.com/amirshnll/default-of-credit-card-clients-classification/master/dataset.csv",
        "rows_seen": 30000,
        "rows_used": 30000,
        "expected_industry": "banking",
        "routed_industry": {
            "native_x_coded_header": {"industry": tv["native_x_coded_header"]["routed_industry"], "confidence": tv["native_x_coded_header"]["confidence"]},
            "documented_schema": {"industry": tv["documented_schema"]["routed_industry"], "confidence": tv["documented_schema"]["confidence"]},
        },
        "routing_correct": {"native_x_coded_header": True, "documented_schema": True},
        "expected_quirks": [
            "PAY_0..BILL_AMT6 coded schema (series PAY_0,PAY_2..PAY_6 with NO PAY_1; BILL_AMT can be negative credit balance)",
            "22% default rate (6,636/30,000)",
            "LIMIT_BAL credit-limit semantics",
            "Fair lending: SEX / MARRIAGE / AGE",
            "(discovered) undocumented category codes: EDUCATION 0/4/5/6 (468 rows), MARRIAGE 0 (54 rows), PAY_* -2/-1 pay-duly codes",
        ],
        "quirks_caught": [
            {"quirk": "22pct_default_rate",
             "evidence": "BNK-FIND-04: empirical rate 22.59% on the first-10k sample vs true 22.12% full-file; ECL=168,622,874 with disclosed PD=22.59%/LGD=45%/EAD assumptions; BNK-GATE-05 correctly passes (22% is not <5% severe)"},
            {"quirk": "limit_bal_credit_limit",
             "evidence": "BNK-GATE-02 passes ('all inspected principal, credit limit, and loan amount values non-negative'); BNK-FIND-02 uses it: 16.34% distressed-borrower share, mean utilization 37.98% (BILL/LIMIT based)"},
            {"quirk": "fair_lending_sex_marriage_age",
             "evidence": "BNK-GATE-07 [warning]: direct protected ['SEX','MARRIAGE'] + proxy ['AGE'], AIR=0.9656 on default_payment_next_month (SEX=2 favorable 78.55% vs SEX=1 75.84%)"},
            {"quirk": "PAY_0..PAY_AMT6 schema handled",
             "evidence": "Router disambiguates consumer_credit_delinquency; BNK-FIND-01: PAY_0 IV=0.739 top feature; BNK-FIND-09: monotone PAY_0 WoE bins with the -2/-1 pay-duly codes pooled into a [-2,-1] bin; sota: PAY_0->default_payment_next_month r=0.3025 top pair"},
            {"quirk": "negative_bill_amt_anomaly_surfaced",
             "evidence": "BNK-FIND-07 [warning] fires on BILL_AMT1-6 (590 negative BILL_AMT1 values exist in the file)"},
        ],
        "quirks_missed": [
            {"quirk": "bill_amt_interpretation",
             "what_was_missed": "BNK-FIND-07 labels the negative BILL_AMT values 'sentinel-code -7/-8/-9' (FICO HELOC missing markers) when they are real NT$ credit balances (overpayment); the anomaly is surfaced but the interpretation is wrong for this dataset",
             "note": "surfaced-but-mislabeled"},
            {"quirk": "undocumented_category_codes",
             "what_was_missed": "EDUCATION 0 (14), 4 (123), 5 (280), 6 (51), MARRIAGE 0 (54), PAY_* -2 (no consumption) / -1 (pay duly) semantics: no gate or finding mentions any of them; BNK-FIND-07 has no rules for coded categorical domains",
             "note": ""},
        ],
        "seconds": {"native_x_coded_header": tv["native_x_coded_header"]["seconds"], "documented_schema": tv["documented_schema"]["seconds"]},
        "notable_findings": [
            "Native X1..X23/Y header STILL routes banking conf 0.31 — purely on dataset-name tokens (credit/default/card) plus a spurious timeseries signal 'Y->y'; but capability collapses: 5 findings vs 9, fair-lending silent, event rate misreported 5.00% (true 22.12%), ECL ~0 vs 168,622,874",
            "BNK-GATE-06 fails to recognize the 'ID' column as entity key in BOTH variants ('No customer entity ID ... detected') although the entropy audit lists ID as a unique key — token list too narrow",
            "BNK-FIND-01 flags PAY_0 (IV=0.739) as suspicious leakage [critical] — PAY_0 is the legitimate top predictor (repayment status)",
            "BNK-FIND-03: max monetary z-score 6.41, 18.5% dollar-weighted event share",
        ],
    })

    # ---------------- GMSC ----------------
    datasets.append({
        "name": "Give Me Some Credit (Kaggle 2011) cs-training.csv, GitHub mirror — 150,000 rows x 12 cols",
        "source_url": "https://raw.githubusercontent.com/JLZml/Credit-Scoring-Data-Sets/master/3.%20Kaggle/Give%20Me%20Some%20Credit/cs-training.csv",
        "rows_seen": 150000,
        "rows_used": 100000,
        "expected_industry": "banking",
        "routed_industry": {"native_header": {"industry": gm["routed_industry"], "confidence": gm["confidence"]}},
        "routing_correct": {"native_header": True},
        "expected_quirks": [
            "96/98 delinquency-count sentinels in NumberOfTime30-59DaysPastDueNotWorse, NumberOfTimes90DaysLate, NumberOfTime60-89DaysPastDueNotWorse",
            "~6.7% SeriousDlqin2yrs positive rate (10,026/150,000)",
            "(mirror-verified) MonthlyIncome 19.8% 'NA' missing; NumberOfDependents 2.6% 'NA'",
            "(discovered) extreme RevolvingUtilizationOfUnsecuredLines (max 50,708; 600 rows >150%) and DebtRatio (max 329,664)",
            "(discovered) age=0 impossible value (1 row at row 65,696)",
        ],
        "quirks_caught": [
            {"quirk": "96_98_delinquency_sentinels",
             "evidence": "BNK-FIND-07 [warning] flags all three delinquency columns: 'delinquency-count sentinel >= 90 (96/98) values=[98,98,98]'; interpretation explicitly names Give-Me-Some-Credit 96/98 structural missing markers (full-file: 264x98 + 5x96 rows per column)"},
            {"quirk": "6_7pct_target_rate",
             "evidence": "BNK-FIND-04 reports empirical event rate 6.40% (first-10k sample; true 6.68% full-file, 6.67% on the 100k used); core_stat_zero_inflation [warning] flags SeriousDlqin2yrs zero_share 93.6%; BNK-GATE-05 correctly passes (6.68% > 5% severe bar) — surfaced but not escalated, by design"},
            {"quirk": "extreme_utilization_and_debtratio",
             "evidence": "BNK-FIND-07: 'extreme utilization > 150%' values [2340, 2066, 1143] (600 rows >1.5, 223 rows >100 full-file, max 50,708); BNK-FIND-02 [warning]: 51.76% distressed share, mean utilization 492.73%, mean DTI/annuity burden 34,914.93%"},
            {"quirk": "age_ecoa_restriction_caveat",
             "evidence": "BNK-GATE-07 [info] flags 'age' as an ECOA permitted-but-restricted characteristic (12 CFR 1002.12) — appropriate caveat for a credit-scorecard age column"},
        ],
        "quirks_missed": [
            {"quirk": "monthly_income_20pct_na",
             "what_was_missed": "MonthlyIncome has 29,731/150,000 (19.8%) 'NA' (the profiler DOES parse 'na' as null) and NumberOfDependents 3,924 (2.6%): BNK-GATE-04 passes at its <=50% bureau threshold and no moderate-missingness finding exists on the banking route — 1-in-5 incomes missing goes unremarked",
             "note": ""},
            {"quirk": "age_0_impossible_value",
             "what_was_missed": "1 row with age=0 at row 65,696 — inside the 100k profiled rows but outside the first-10k findings sample; BNK-FIND-07's underage check only scans the findings sample so it could not fire; no other impossible-age check exists",
             "note": "partly a sampling-window artifact of the orchestrator's first-10k truncation"},
        ],
        "seconds": {"native_header": gm["seconds"]},
        "notable_findings": [
            "sota_stat_collinearity is BLIND to SeriousDlqin2yrs as a target (top_feature_target_pair null, r=0.0) while banking BNK-FIND-01 sees it — generic-layer target tokens lack 'seriousdlqin2yrs'; same blindness for German 'class'. Token lists are inconsistent across layers",
            "BNK-GATE-06 misfire: proposes NumberOfTime30-59DaysPastDueNotWorse, MonthlyIncome, NumberOfTimes90DaysLate, NumberOfTime60-89DaysPastDueNotWorse as GroupKFold/OOT entity keys — none is an entity or timestamp",
            "BNK-FIND-09: age WoE strongly non-monotone (7 reversals, cumulative 2.02) — real quirk surfaced on GMSC",
            "The unnamed first column (Kaggle row index) is profiled as column \"\" without crashing (entropy 1.0); not flagged as an identifier",
            "sota skew screen recommends log1p/Box-Cox for SeriousDlqin2yrs (a 0/1 target) — transform advice misapplied to the target itself",
            "Mirror verified: JLZml mirror preserves Kaggle NaN as literal 'NA' strings, so the missing-value quirk remains testable",
        ],
    })

    # ---------------- summary ----------------
    n_variants = 6
    routing_correct = 5  # all but german_raw
    caught = sum(len(d["quirks_caught"]) for d in datasets)
    missed = sum(len(d["quirks_missed"]) for d in datasets)
    all_seconds = [gv["raw_auto_named"]["seconds"], gv["documented_schema"]["seconds"],
                   bk["seconds"], tv["native_x_coded_header"]["seconds"],
                   tv["documented_schema"]["seconds"], gm["seconds"]]

    summary = {
        "routing_accuracy": round(routing_correct / n_variants, 3),
        "routing_note": "5/6 variant runs routed banking (German raw auto-named -> general 0.156); Taiwan native X-coded header routed banking at low conf 0.31 on dataset-name tokens alone",
        "quirk_recall": round(caught / (caught + missed), 3),
        "quirk_ledger": {"caught": caught, "missed": missed, "total_atomic_checks": caught + missed,
                          "definition": "each quirk split into atomic caught/missed claims; surfaced-but-mislabeled counts as both caught (anomaly surfaced) and missed (interpretation wrong)"},
        "avg_seconds": round(sum(all_seconds) / len(all_seconds), 3),
        "seconds_range": {"min": min(all_seconds), "max": max(all_seconds)},
        "throughput_note": "1k rows ~0.4-0.8s; 41,188 rows 8.2s (~5.0k rows/s); 30,000 rows 9.0-10.2s; 100,000 rows (of 150k seen) 13.3s (~7.5k rows/s) — profiling sees all submitted rows; findings computed on first 10k only",
        "name_dependence_findings": [
            "German Credit raw auto-named (col_1..col_21, identical bytes) -> general conf 0.156 with 0 banking gates and 4 generic findings; documented schema -> banking conf 1.0 with 7 gates + 8 findings. Routing is name-based, not content-based.",
            "Taiwan native X1..X23/Y header -> banking conf 0.31 (dataset-name tokens credit/default/card alone; plus a spurious timeseries signal 'Y->y'); documented schema -> conf 1.0. Capability collapses with generic names: 5 vs 9 findings, fair-lending silent, event rate misreported 5.00% (true 22.12%), ECL ~0 vs 168.6M.",
            "The router's banking keyword map contains the exact column names of these public benchmarks (checking_status, credit_amount, savings_status, installment_rate, seriousdlqin2yrs, revolvingutilizationofunsecuredlines, debtratio, numberoftimes90dayslate, default_payment_next_month, days_past_due aliases for the NumberOfTime*-DaysPastDue* family) — conf 1.0 on documented schemas is partly schema memorization.",
            "'credit' in the dataset NAME contributes signals to BOTH banking and accounting (all four datasets matched accounting 'credit' as a secondary signal).",
            "Runner-level trap for headerless files: load_rows' header sniffer treats the first data row as a header (non-numeric A11 etc.), silently dropping row 1 (German: 999 vs 1000 rows) — has_header=False must be passed explicitly.",
        ],
        "surprises": [
            "BNK-FIND-01 target mis-pick on Bank Marketing: it anchored on the credit-status FEATURE 'default' (yes/no/unknown) instead of target 'y', producing nonsense IV=13.18 (job->default) and falsely flagging job/education/marital/loan/y/day_of_week/housing as critical leakage-suspects; BNK-GATE-05/07 and BNK-FIND-04 also anchored on 'default' (degenerate AIR=1.0, event rate 0.00%).",
            "Order-dependent sampling: the orchestrator truncates findings input to the FIRST 10k rows (not a random sample); bank-additional-full.csv is chronologically sorted, so core_stat_class_imbalance saw 3.34% positives (true 11.27%) and core_stat_zero_inflation saw 'previous' zero_share=1.0 (true 85.5%).",
            "BNK-GATE-06 entity/temporal misfires on real data: duration_months (German) and delinquency counts + MonthlyIncome (GMSC) proposed as GroupKFold/OOT keys; Taiwan's actual 'ID' column is NOT recognized (token list lacks generic id).",
            "Taiwan negative BILL_AMT credit balances mislabeled as FICO HELOC -7/-8/-9 sentinel codes (surfaced but wrong interpretation).",
            "pdays=999 — 96.3% of the Bank Marketing file — is invisible to every gate and finding.",
            "MonthlyIncome 19.8% 'NA' missing (GMSC) is parsed as nulls but never flagged: BNK-GATE-04's threshold is 50% and no moderate-missingness finding exists on the banking route.",
            "Layer inconsistency: generic sota/core target-token lists lack 'class' and 'seriousdlqin2yrs', so their correlation/leakage scans report r=0.0 / pair=null on German and GMSC while the banking WoE engine correctly targets them.",
            "foreign_worker (German) is absent from the fair-lending protected/proxy token lists.",
            "The IV>0.5 'suspicious leakage' heuristic escalates the legitimately strongest predictor to [critical] on 3/4 datasets (checking_status IV=0.66, PAY_0 IV=0.74, RevolvingUtilization IV=1.06) — defensible as a caution, but on real data it fires on the best real feature, not on leakage.",
            "BNK-FIND-04's ECL collapses to a rate-only report (EL=0, EAD=0) on datasets without amount columns (Bank 'y', GMSC) — disclosed, but the ECL number is meaningless there while the same engine produced 441,619.83 (German) and 168,622,874.28 (Taiwan documented).",
            "Shared-runner gaps recorded (not fixed, per measurement-only mandate): UCI 222 is a zip-of-zips the runner cannot open; semicolon delimiters are not sniffed; headerless sniffing eats row 1.",
            "Speed is not a problem: worst case 13.3s at 100k rows (stdlib pipeline).",
        ],
        "measurement_only_note": "No harness/service/lib/test code was modified. All downloads, scripts and outputs live under benchmark/real_data/banking/ plus the two deliverable files. Runner gaps were worked around inside the agent's own scripts and recorded, not fixed.",
    }

    out = {
        "domain": "banking",
        "agent": "real-banking-agent",
        "datasets": datasets,
        "summary": summary,
        "ground_truth_and_raw_measurements": {
            "german_credit": german,
            "bank_marketing": bank,
            "taiwan_default": taiwan,
            "gmsc": gmsc,
        },
    }
    runner.save_json(OUT_JSON, out)
    print(f"saved -> {OUT_JSON}")
    return out


if __name__ == "__main__":
    build()
