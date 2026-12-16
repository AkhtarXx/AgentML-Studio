# 99_PANEL3_REAUDIT — The Wave-12 Verification Round (Dec 17)
**Standing rule:** every big update gets the senior-panel audit. Wave-12 shipped the loop-first intake + FE vocabulary (`5702bef`, 1,934 tests). The three Panel-3 experts re-audited their OWN blockers.

## The analyst's re-verdict (COMPLETE): **ADOPT — "the first tool I open on day one"**
- **Blockers #3/#8 CLOSED** (live-verified: auto-emit at ingest, finding→chart links, the 3 kinds exactly as specified, sample-path compute, byte-identical regen — the original "harness-silent, chart-caught-it" finding is DEAD in-flow)
- The counter-question conceded: "they've adopted my position and productized it" — text/pictures now 50/50
- The Porto −1→null question now settles in seconds via `compare`, and `rate_by` shows the `(missing)` level carrying the 100% default rate — the actual Porto lesson, in the tool's own output
- Next unlocks (priced): finding-semantic links + quantile bins (cheap); **sql→chart on the DuckDB path** (medium — gap #8's top half)
- ADOPT scope: supervised-EDA intake flow (scale caveat honest: aggregate-first viz at 50M is the next bill)

## The DS re-verdict (COMPLETE, 2026-12-17): **PILOT → intake-loop ADOPT — "the first thing I open on day one" is now literally true for hour one; the daily-driver flip still waits on pushdown**

Re-audited my OWN three blockers at `5702bef`, then walked the flow live on a fixture I built for the purpose: a 3,000-row credit-shaped origination table (`lending_q4`) with a planted post-chargeoff leak column (`recoveries`, grouped AUROC 0.933), a utilization MNAR pattern (missingness→target AUROC 0.68), a FICO −1 sentinel family, an entity repeat (customer_id, ~1.4 rows each), and a collections-policy rate jump from 2025-06 (planted 15.7%→32.0%). Ingested with a CSV dictionary declaring `recoveries` as `do_not_use`. Every command below ran from the CLI on the fixture; verbatims in the session log.

### Blocker table (my three + my redefined steps)

| Blocker | Verdict | Evidence (file:line + live) |
|---|---|---|
| **#1 explore invisible in CLI** ("answers 'is this safe?' before 'what IS this data?'") | **CLOSED** | Subcommand cli.py:2218-2228; handler cli.py:564-590 (runs on the lake's own strided analysis sample with the registry's TRUE row count passed through — the sampling is disclosed, never hidden); the R1 §6.2 formatter cli.py:472-561 (grain→entity→time→target→ranked signals + leak flags→MNAR→monthly jumps→"Look at"→next-commands). Live: minute one answered grain (`one row per loan_id (unique)`), entity (`customer_id repeats (~1.4 rows each) → split by customer_id`), time span, target rate, ranked signals, the MNAR line, the jump line, and told me what to run next. |
| **#2 no fast target-rate interrogation loop** ("~30 iterations a day-one, each broken") | **CLOSED at day-one scope** | Subcommand cli.py:2230-2246 (`--by --target --bins --time --version`); computation cli.py:660-851 (n/share/rate/lift per quantile bin or level, n<5 suppressed cli.py:597/773, `(missing)` row never dropped, grouped-AUROC strength with the >0.95 leak marker, per-period drift rows); chart sidecar cli.py:604-657 (deterministic file, sha256-recorded); questions log datalake.py:3080. Live: four asks in ~30 seconds — fico deciles ran 51.0%→9.5% monotone, `--time month` exposed the planted jump (2025-06 onward 23-36% vs ~15% before), `dti` kept its `(missing)` row (17.6% rate), `recoveries` printed the leak as a table (3.3% vs 100% bins). Residual: the loop answers on the ≤50k analysis sample — exact-population rates still need pushdown (folded into the open item below). |
| **#3 dictionary cannot be imported** | **CLOSED** | `--dictionary` at ingest cli.py:205-216 + 2169-2213; parsers datalake.py:677 (CSV/TSV, dbt manifest, YAML/JSON); import datalake.py:2957; `dict` shows BOTH the auto and imported sections (ran it: `user dictionary (imported at v1 from csv lending_dictionary.csv): 11 column(s) defined`); `do_not_use` → guidance citations datalake.py:2886-2897 + prep_session.py:1119-1135 — `prep suggest` now says `recoveries (user dictionary v1 (source csv lending_dictionary.csv): role …)`. And the part I didn't ask for but will take: the contract is ENFORCED at train time — trainer.py:3185-3186 refused my leaky config: `training features are target, split keys or excluded by policy: ['recoveries']` (escape hatch `confirmed_features` disclosed in the same message). |
| **Orient** (redefined step) | CLOSED | same as #1 |
| **Interrogate** | CLOSED | same as #2, plus every ask lands in `questions.jsonl` with its chart sidecar sha256 |
| **Gate** | unchanged, still the crown jewel | Live: `check` exit 2, `BLOCKER BNK-GATE-01 … ['recoveries'] … must be dropped immediately`, `Do not use: recoveries: domain rule: SEVERE TARGET LEAKAGE`, safe-features list, split hint. Do not touch. |
| **Repair** | unchanged mechanics, better-sourced suggestions | `prep suggest` cites the user dictionary AND the recorded goal ("note (recorded goal at v1): the owner wants … PR-AUC"). |
| **Prove-split** | **PARTIAL** | Entity-safe group split works (`crossing_group_policy: "exclude"`, no split warnings, sealed-test counter honest). NOT shipped: the rate-per-time-bucket sanity view / train-test shading at split time — `prep split` prints nothing and the temporal sanity check is manual (`rate_by --time`). |
| **Baseline-zero-ceremony** | **PARTIAL** | `train` still requires `--manifest` AND `--config` (cli.py:2414-2421) — it's two-ceremony, not `train NAME --target X`. What DID ship and is senior-grade: the row-scaled budget ladder (trainer.py:408-443, 600s at 3k rows, loud stderr disclosure), CAPACITY NOTICE as the report's first block (trainer.py:2398-2453), the sealed-test scoring counter ("the sealed test partition has now been scored 2 times … treat the first run's test estimate as the unbiased one"), and the FE arms ran live (interaction_search kept 4/13 with the basis disclosed — `fico__x__monthly_income` top; TE-OOF/frequency/scale recorded in the config dump). Honest leak-free baseline: test AUC 0.784, PR-AUC 0.621, KS 0.494. |
| **Record** | unchanged (praised, do-not-touch) | runcard/eval-claims/verify/explain all live; the auto-emitted dashboard (`charts_v1.html`, 6 Vega charts, sha256 in the card) and finding→chart links (run_card.py:321-327, 407-411) were the Analyst's blocker #3 — they landed on my step too. |

### What still caps MY adoption (honest)

1. **The iteration engine at scale — still open, by design.** Wave-12 shipped the cheap-first order; the DuckDB-pushdown apply did NOT ship (duckdb appears only in the sql/parquet path, datalake.py:2531-2588; prep apply remains materialize-based). At my 10-40M behavioral panel this is still the wall — but note the intake loop itself no longer lives behind that wall: explore/rate_by are sample-based and fast at any size.
2. **Warehouse pushdown — still open, and still the flip.** warehouse.py:26/102 = connect/sync (snowflake/bigquery/redshift/databricks/sqlite) that materializes INTO the lake as a CSV version. The P1 "single change that would flip me" is untouched. My loop answers on a ≤50k sample; my validators ask about the population.
3. **Smaller residuals:** split sanity view absent; two-ceremony baseline; and the explore leak marker is a hard >0.95 (eda.py:449) so a 0.93 leak carries no `<- TOO STRONG` flag in explore — the defense worked HERE only because the harness review tier (0.85-0.95) caught it as `[info]` and the domain gate blocked it; a lazy reader of explore alone could wave a 0.93 through.

### Re-verdict

Original position: "meets me AFTER day-one unless warehouse pushdown + Orient + Interrogate land (then 'the first thing I open')." Two of the three landed — and the unplanned `goal` step is the sleeper: its auto-feasibility derived my split recipe for me (`customer_id repeats → group split needed`, `temporal split possible: use --time-column issue_date`, do-not-use echoed, fairness flagged). That's a senior's hour-0 judgment, deterministic, recorded.

**Move: PILOT → the intake loop is ADOPT-tier for me. "The first thing I open on day one" is now literally true for hour one** — orient in a minute, 30-iterations-an-hour interrogation that is actually fun, gates that block, a dictionary that follows me into suggestions and enforcement, and a baseline whose honesty stack (budget ladder, CAPACITY NOTICE, sealed-test counter) I would put in front of a validator without flinching. What keeps the full daily-driver ADOPT gated is unchanged and structural: my tables live in Snowflake/Teradata, and until the loop pushes down, every day-one here starts with a download I have to defend at the next MRM exception call.

**Next 1-2 unlocks for my persona:**
1. **Push the LOOP down before the engine.** `rate_by`/`explore` compiled to Snowflake SQL for exact population rates + a lineage-bound extract identity — the cheapest, most-used commands are the right place to start the pushdown flip, and they kill my "is the ≤50k sample lying?" question.
2. **Wire the zero-ceremony baseline from parts that already exist.** Goal feasibility already computes the group column, time column and safe-features list; check already prints safe features; `train` just needs to accept them as defaults. Two-ceremony → one command, no new engine.

## The MLE re-verdict: (pending — will be appended)

## The measurement wave (parallel): CTP frequency/TE + Allstate interactions + Web Traffic smape — (pending)
