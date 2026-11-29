# SOTA Roadmap — Consolidated Future Work (Round 2 Output)

Deferred change requests compiled from all 8 swarm agents. These items were **intentionally not
implemented** in round 2 (P3); they need dedicated design work and per-domain re-baselining.
Grouped by owning domain, one line each. Items already landed in round 2 are marked accordingly.

## HR
- Funnel-timestamp monotonicity gate: assert `applied_at <= screened_at <= offered_at <= hired_at` and flag negative/reordered intervals.
- Per-manager empirical-Bayes rater-bias z-scores: shrinkage-adjusted ratings per manager to expose lenient/harsh raters before calibration.
- Fisher's exact test for EEOC four-fifths disparate-impact ratio significance on small promotion/hiring counts.

## TIMESERIES
- Real pure-Python ADF/KPSS stationarity tests (augmented Dickey-Fuller regression via `statistics`/numpy linear algebra, no scipy).
- Wide `d_1..d_k` day-grid audits: missing/duplicate calendar cells per series, gap runs, and irregular-sampling warnings.
- Hierarchical coherence gate (Total == sum of levels) plus cross-series lead-lag leakage detection (target lags appearing as features of related series).

## HEALTHCARE
- Finer sub-domain taxonomy: pharmacovigilance, telehealth, hospital-operations, and imaging as first-class sub-domains.
- Promote censoring, capacity-censoring, and class-imbalance signals from name-based findings to typed quality gates with remediation text.

## ECOMMERCE
- Pre-aggregated arm-totals SRM metadata contract for small-sample A/B tests (expose expected/observed arm counts via metadata instead of raw rows).
- Fuzzy near-duplicate order matching (token/edit-distance on customer+item+amount+time) to catch split-order abuse and dirty re-submissions.
- FX-adjusted GMV consolidation plus ratio-based (not absolute) bot/fraud thresholds for cross-currency marketplaces.

## ACCOUNTING
- Fuzzy invoice matching (Levenshtein / Jaro-Winkler on vendor+invoice-number+amount) for duplicate-payment detection under OCR noise.
- Benford chi-square small-sample guard (Nigrini MAD fallback) so first-digit tests don't fire on tiny strata.
- Off-hours (22:00–05:00 local) posting window finding combined with dollar-materiality-weighted segregation-of-duties checks.

## BANKING
- Finer sub-domain taxonomy (mortgage servicing, BNPL, deposit/NIS, AML transaction monitoring as separate sub-domains).
- 5–10-quantile monotonic WoE binning for Information Value tables with zero-occasion pooling.
- Schema-only screening for sentinel/temporal/currency findings (grade the profile without `sample_rows`) so coarse gates fire even on schema-only submissions.

## SUPPLY_CHAIN
- Naming-independent IoT channel detection: infer condition-monitoring channels from value semantics (cyclic floats, sensor ranges) rather than column names.
- OTIF quantity/date milestone contract: typed in-full and on-time sub-checks with per-milestone evidence on `GateCheckResult`.
- Survivorship finding sensitivity beyond degenerate 0%/100% rates: statistical (KM-style) survival estimates for time-to-failure datasets.

## CORE (shared foundation)
- UCUM unit metadata on `DatasetProfile` columns (unit, magnitude, reference range) to drive cross-unit and impossible-value gates.
- Declarative column-scoped gate libraries: gates declare column-pattern scope + threshold in data, evaluated by the core engine.
- O(cols²) collinearity scan chunking beyond ~500 numeric columns (blocked correlation batches with progressive pruning).
- Warning metadata on dropped non-dict rows (currently silent; row_count stays truthful, loss is unreported). — partially addressed: the 10k findings cap notes truncation, non-dict row drops remain silent.
- Typo-tolerant routing: damped Levenshtein-1 keyword fallback so `laon_amnt` weakly signals `loan_amnt` instead of routing to GENERAL.

## Recently landed (round 2, for context)
- CORE single-feature Mann-Whitney AUROC target-leakage screen (fires only at n>=30, both classes >=5, |AUROC-0.5|>0.45).
- CORE universal findings: class imbalance (<5% minority, n>=40), zero-inflation (>60% zeros, n>=25), missing-value (null_ratio>0.2, n>=25), exact duplicate rows (>2%, n>=25).
- Router: condition-monitoring columns count as supply-chain operations evidence; plain `timestamp` columns verified never to trigger the dedicated-TS boost.
- Orchestrator: 10,000-row findings cap with truncation note in profile metadata; metadata preserved on pre-built profiles.
