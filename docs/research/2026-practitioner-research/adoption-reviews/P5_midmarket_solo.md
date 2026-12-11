# P5 — Field Evaluation From the One-Person Data Team (200-person manufacturer)
**Persona:** Senior Analytics Engineer (team of one), SAP → Excel → that's the stack. Intermediate Python, no Docker, no MCP, no dbt, no Snowflake. ~60–100 manual hours/month. Most-asked question: "why did the number change."
**Session:** ses_d99ef0a2affevR60lHMcBa11ch · **Date:** 2026-12-12
**VERDICT: PILOT — scoped to: dupes screen + single-sheet ingest + harness + explain (via a 2-script shim written in week 1).** "The lake is a folder is a *feature*. But the engine never gets used the month I'm busy — as shipped, it's worth $0 as a *product* to my company regardless of engine quality."

---

**What I did before writing this:** read README.md, docs/METHODOLOGY.md, studio/cli.py (all 2,033 lines), explain.py, dupes.py, run_card.py, eval_sets.py, receipts.py, datalake.py (versioning/drift paths), llm/agent.py + providers.py, xlsx_reader.py + tabular_io.py, the accounting harness, mcp_server.py, the research corpus, and the tests that lock the behaviors I care about.

## 1. My month, walked through the product

### The close (Excel hell) — ~25–35 h/month
**Today:** someone exports SAP to a 40-sheet workbook. I hand-check trial balance, eyeball AP for duplicates (badly — the auditors found $9,400 of INV-100/INV-100O-style double-pays two years ago), check sign conventions and currency mixing by filter-and-stare, then rebuild the same workbook tabs every month.

**What the code actually gives me:**
- `python -m studio.cli ingest --name close --file close_may.xlsx` — one command, and the *full 7-domain harness runs automatically on ingest* (verified at `tests/test_xlsx_ingest.py:87-90`). No config.
- The accounting harness — **my domain, verified real** — checks exactly the things I check by hand (`services/accounting_harness/harness.py:983-1103`): unbalanced debits/credits tie-out (SAP SHKZG/DMBTR parity named), segregation-of-duties, missing GL/voucher id, sign-convention, multi-currency unnormalized, backdated postings, three-way-match bypass, voucher-sequence gaps, and `duplicate_invoice_or_payment` — the layered scan with fuzzy OCR variants (Levenshtein ≤ 1, ±3%, 30-day window) and credit-memo exclusion. The INV-100/INV-100O pair is a *pinned acceptance test* (`test_wave2_dupes.py:44-48,99-115`): 1 cluster, exposure $1,002.00, exit code 2, negative controls unmatched. Plus Benford first-two-digit MAD (Nigrini 0.0022).
- **The column detection tables literally contain my SAP field names:** `lifnr`, `kunnr`, `dmbtr`, `wrbtr`, `xblnr`, `belnr`, `budat` (`studio/dupes.py:54-80`). Whoever wrote this talked to someone like me.
- The xlsx reader is real and written for my exact workbook: merged cells (value at anchor, covered forced empty), the 1900 leap-year-bug serial (kept raw, "documented, never fabricated"), `$1,200`/`(500)`/`50%` coercion via `parse_dirty_numeric`, empty-sheet skipping, 2 GiB total cap, zip-bomb/DTD security.

**THE CATCH THAT CHANGES EVERYTHING (verified, the big one):** `studio ingest --file close.xlsx` ingests **only the first sheet with data** (`tabular_io.py:186-194`; `studio/README.md:41-43`). The 40-sheet fan-out exists as a Python API loop (`iter_workbook` + `sheet_dataset_names`), and the test that proves it says out loud: *"the fan-out `studio ingest --file` needs one `_register_stream` hook (see the report's INTEGRATION TODO)."* The CLI has **no `--sheet` flag at all**, and ingest doesn't even print which sheet it took. **A 40-sheet workbook silently becomes a 1-sheet dataset that looks successful.**

**Second catch, just as bad:** there is **no CLI command that adds version N+1 from a file**. `ingest` always stores version 1; `--replace` does a *full reset* (old versions, runs cache, lineage and files — `datalake.py:1569-1576`) and kills stored eval-claims (`eval_sets.py:74-78`). The only way to get v5 → v6 under one name: the Python API `lake.save_version("close", rows)` — a ~6-line script I'd run monthly. **The flagship demo flow — "ingest then `studio explain --from 5 --to 6`" — is not reachable from the CLI with two monthly files. It works on the version chain, and only Python builds the chain.**

**Net for the close:** the harness replaces roughly the *data-hygiene* third of my close — honest estimate **6–10 h/month saved** plus real audit-protection value (the part auditors billed extra hours to find). It does not touch the mechanical close.

### The ad-hoc treadmill — ~15–25 h/month
Once a pull is ingested, the answer is *replayable*: `studio runcard NAME` re-prints the evidence card byte-identically; `studio eval-claims NAME --add ...` stores a human-vetted claim **re-verified on every save**, flipping to `rejected` when the data moves underneath it (locked at `test_wave1_lake_wiring.py:602-613`). The second identical ask becomes "re-run and paste" instead of "rebuild." Honest savings: **6–10 h/month**, capped because the metric registry is small and SQL assertions require SQL I'd have to learn.

### "Why did revenue drop in March?" — ~8–16 h/month
`studio explain NAME --from v5 --to v6` returns row/column deltas, schema deltas, per-column drift (CDF distance vs threshold, missingness delta, category-share shifts, join-cardinality fan-out), flipped gates, added/removed findings — deterministic, byte-identical, **deliberately never causal** (a test asserts "because/due to/caused" never appear).

**Honest read:** explain tells me *what changed*, not *which customer drove it* — no top-contributor analysis in the drift engine. I still need one SQL query to get "Account 4402 went from $200k to $0." So the day becomes ~20 minutes of commands + 1–2 hours of interpretation. **Saves ~4–6 h per incident; 1–2 incidents/month.** The adjacent MCP tools `certify_answer`/`answer_delta` are the *actual* "answer once, replay forever" killer — but they're **MCP-only, not CLI, and I have no MCP client.**

**Total honest savings: ~20–30 h/month** against my 60–100 — about a third of my pain, concentrated in the highest-value third (the why-did-it-change triage and the audit exposure).

## 2. Feature-by-feature verdict

| Feature | Verdict | Hours/month | What it replaces | Evidence |
|---|---|---|---|---|
| **xlsx ingest (single sheet)** | **DAILY USE** | 4–6 | Save-as-CSV + re-typing; the on-ramp to everything | `xlsx_reader.py:1-93`; merged-cell/date/currency edges genuinely handled |
| **xlsx 40-sheet fan-out** | **WOULDN'T (as shipped)** | 0 as-is | — | CLI ingests first data sheet only; fan-out is a Python loop, explicitly the "INTEGRATION TODO" (`test_xlsx_ingest.py:177-201`). **The #1 workflow gap for me** |
| **dupes check** | **DAILY USE** | 4–6 + risk avoidance | My non-existent/eyeball duplicate screening; auditors finding it first | `dupes.py`; INV-100/INV-100O pinned; exit 2; SAP field names. CSV-only — one Save-As per run |
| **explain** | **DAILY USE** (once version chain exists) | 5–10 | The day of hand-diffing spreadsheets | Facts-only, byte-identical; **requires the monthly Python shim to build versions** |
| **Run cards** | **DAILY USE** (read), zero effort | 2–4 + audit-response speed | The close evidence pack I never write | Auto-generated on every save; deterministic, no timestamps |
| **Auto-drift receipts** | **DAILY USE** (it's automatic) | (folded into explain) | Remembering to run drift | Warning-severity cap = correct anti-fatigue call |
| **eval-claims** | **OCCASIONAL → daily for recurring reports** | 4–8 | Rebuilding the same report | Verified→rejected flip locked by test; claims die on re-ingest `--replace` |
| **Answer receipts / ask agent** | **TRY-ONCE** | 0–2 | Me being my own slow analyst | UNVERIFIED-number audit genuinely good. But needs `.[llm]` + an API key (subscriptions rejected), keys in OS keyring, pay-per-token [UNVERIFIED cost] |
| **Accounting gates subset** | **DAILY USE** via auto-harness | 6–10 | Manual tie-out/SoD/FX/sign checks | 9 gates + Benford MAD; *literally my close checklist* |
| **ml_test_score / monitor** | **WOULDN'T** | 0 | — | ML features; I have no models in production |
| **CLI learning curve** | **survivable** | — | — | 41 top-level commands is sprawl; the ~16 I need have plain-language help and genuinely excellent error messages; but JSON-on-the-command-line is engineer behavior |

## 3. The real friction test (no data team, just me)

- **Install:** git clone + venv + `pip install -e .` (pydantic, numpy, fastapi, httpx, uvicorn only; Python ≥3.11). **No Docker needed for anything I care about** — the CLI imports harnesses in-process. First run auto-creates `./datalake`. Even fixed a Windows cp1252 crash class. **This is a pip install, genuinely.**
- **Python daily? No. Python monthly? Yes — and that's the friction:** the 40-sheet fan-out and the monthly version-chain both require ~6-line Python scripts. I can write them once. But I know myself: the month I'm slammed, I skip the shim, ingest under a new name, and the explain/eval-claims value quietly dies. **Tool value that depends on me remembering to run a script is fragile.**
- **CLI docs?** Engineer-writing, but the most careful I've seen: copy-pasteable quickstart, one-sentence help strings, error messages that teach (`'--columns must be a JSON object like …'`). I'd use ingest/harness/dupes/explain/runcard/eval-claims and stop there. That subset justifies it.
- **The LLM agent:** needs a real API key (procurement conversation about a cloud AI key touching *financial data* — a quarter-long security review at my company). The MCP path requires learning what an `mcp_config.json` is. The agent's receipt-audit — every number the model can't trace to a tool receipt gets stamped UNVERIFIED — **is the single most trustworthy LLM design I've seen. Doesn't matter if I can't get the key past IT.**

## 4. The CFO test

Actual run-card format (locked by test): content hash, routed industry, gates passed/failed with ids, severity-ranked findings, actions, drift. **My CFO will not read this.** He lives in Excel. "sqlite-cached harness run," gate ids, content hashes — that's *my* language, not his. Explain markdown is better but still a facts sheet, not a story — by deliberate design.

**The delivery gap, precisely:** there is **no xlsx/PDF export anywhere** (the only OOXML code is the reader; `export` writes ODCS YAML / OpenLineage JSON). What I *can* hand him: a self-contained HTML chart dashboard, or the raw version CSV he'd genuinely open. Realistically: run explain/runcard for myself, screenshot two drift lines into an email, attach the CSV. **It's auto-generated docs for the auditor and for me. The CFO still needs me to translate.**

## 5. Dealbreakers

- **Local SQLite/CSV lake: not a dealbreaker — it's the killer feature for me.** No server, no DBA, no cloud bill, files I can hand auditors on a USB stick, byte-identical replay. At a 200-person company, "the lake is a folder" is a *feature*. The lack of dbt/Snowflake costs me nothing; I'd never stand those up anyway.
- **No GUI: survivable for me, fatal for the bus factor.** If I'm out during close week, it's back to Excel. Caps the ceiling at "my personal power tool," not "company infrastructure."
- **What breaks when the workbook changes shape:** this is where it *wins* — schema deltas/type changes/missing columns are blocker-severity drift findings on the next save; a renamed vendor column in dupes fails loudly with instructions. The 40-sheet silent-first-sheet trap is the one shape-change that *hurts* instead of helping — the tool being wrong about scope, quietly.
- **`--replace` destroying version history + eval-claims** is a loaded gun for my monthly pattern. One rushed `--replace` and the explain chain is gone. I'd write DO NOT USE --replace on a sticky note.

## 6. The kill test — my week-1 abandonment trigger

**Trigger: Friday of week 1, if I have not diffed two real months of close data with `studio explain` end-to-end, I uninstall.** As shipped, that Friday looks like: first ingest grabs one sheet of 40 with no warning → discover the fan-out needs Python → write the fan-out script → discover there's no CLI way to add June as v2 → write the `save_version` shim → *now* explain works. **Two Python scripts before the product's flagship sentence functions.** I'm intermediate-Python, so I'd probably make it. A true Excel-only analyst would be gone Wednesday. The product's own research says its beachhead persona is that analyst (R5 §6), and the R5 acceptance as written — "`studio ingest --file ledger.xlsx` → each sheet lands as a versioned dataset" — was **not** what shipped. The reader shipped; the one-loop wiring didn't.

## 7. Verdict

## **PILOT — scoped to: dupes screen + single-sheet ingest + harness + explain (via a 2-script shim).**

Not ADOPT: the 40-sheet fan-out and the monthly version chain — the two mechanical prerequisites of my core workflow — are Python-API-only, and the CFO-facing delivery gap means I'm still the translator. Not PASS: the dupes screen alone (exit-2, exposure totals, OCR variants, SAP field names, credit-memo exclusion, negative controls) **is worth more than tools I've paid for**; the accounting gates are *literally my close checklist*; and the receipts/UNVERIFIED discipline is the only LLM-adjacent design I'd trust with finance numbers. The honesty of the codebase (facts-only explain, "no underlying study exists" methodology, byte-identical replay) is the reason I believe the rest of it.

**The single change that would flip this to ADOPT:** make the monthly version chain a pure-CLI operation — `studio ingest --file close_june.xlsx --name close --append` (new version N+1, not a reset), and make `ingest --file workbook.xlsx` fan out every data sheet the way R5's acceptance actually specified. One flag, two `_register` hooks; the engine behind it already exists and is tested. **Fix that and this stops being a Python library with a CLI and becomes my data stack.**

**What I'd pay:** As an MIT-licensed repo — $0, and I'd happily donate the two scripts upstream. For a supported/business tier **with those two changes plus an xlsx render of run cards**: my saved 20–30 h/month at loaded rate ≈ $1,400–2,200/month of value; realistic willingness-to-pay through a 200-person company's procurement for a single-seat analytics tool: **$150–300/month, $99 if self-serve.** [SPECULATION] Without the two CLI fixes, it's worth $0 as a *product* to my company regardless of engine quality — because the engine never gets used the month I'm busy.

**[UNVERIFIED] items:** PyPI availability, LLM token costs, the 1,492-test count and throughput claims (repo claims, not independently run by me). Everything else cited from files read.
