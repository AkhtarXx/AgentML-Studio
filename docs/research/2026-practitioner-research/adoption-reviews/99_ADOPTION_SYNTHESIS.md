# 99_ADOPTION_SYNTHESIS — Cross-Persona Verdicts
**Date:** 2026-12-12 · **Input:** 6 persona evaluations (P1–P6), every claim file:line-verified against the merged tree (1,492 tests green). Zero politeness inflation was permitted; [SPECULATION]/[UNVERIFIED] discipline enforced.

---

## 1. Executive Verdict

**The panel returns: 1 ADOPT (consultant's fintech engagement), 6 PILOTs, 0 PASS.**

Nobody rejected the tool. Nobody adopted it unconditionally. Every persona found the same shape: a **deterministic verification instrument with receipts** whose core features (leakage screens, explain, dupes, calibration, receipts) genuinely replace manual work today — but whose reach stops at the lake's edge, and whose adoption mechanics have small, specific, fixable gaps.

**The single most important finding is unanimous:** the honesty discipline (METHODOLOGY.md's myth-traces, the ablation's published limitations, THREAT_MODEL's "detects and masks ≠ immune," the UNVERIFIED stamps) is not marketing decoration — it is the reason six skeptical senior practitioners kept reading and why every one of them said a version of "I believe the rest of it because of this." P6 put it in procurement terms: *"the vendor pre-wrote the reviewer's report — including its limitations, which is the part reviewers never get."*

---

## 2. The Scoreboard

| # | Persona | Verdict | Scope | Flip condition (the ONE change) |
|---|---|---|---|---|
| P1 | Banking DS (SR 11-7) | **PILOT** | Deterministic CLI only: leakage screens, label maturity, B4a calibration, drift on refits | **Run the gates in the warehouse** (Teradata/Snowflake pushdown, or extract-connector lineage to source); 2nd: validator Excel/Word export |
| P2 | Product MLE (SaaS) | **PILOT** | Hygiene layer: check in CI, adversarial validation, explain in incidents, scores() imported, eval-claims | **Wire the serving path** (train-vs-serve drift; 80% of primitives exist; "the skew tripwire since our last 2 a.m. page") |
| P3 | Staff DE (enterprise) | **PILOT** | Partner-file landing zone + curated snapshots + dupes | **Warehouse-side drift engine** ("move the arithmetic to Snowflake and I'll put it in front of the whole estate") |
| P4 | Clinical DS | **PILOT** | Validation auditor + cohort QC + xlsx; modeling stays in R | **Development-side pmsampsize** (Riley 4-criteria at cohort-design time) |
| P5 | Mid-market solo | **PILOT** | Dupes + single-sheet ingest + harness + explain — via a 2-script shim he must write in week 1 | **CLI `--append` + 40-sheet fan-out** ("stops being a Python library and becomes my data stack") |
| P6 | Consultant ×3 | **fintech ADOPT · retailer PILOT · health-tech gated PILOT** | Fintech: engagement instrument, ask disabled, microservices undeployed | **Productize distribution** (PyPI, releases, SBOM, support channel — "a CISO cannot underwrite clone-a-solo-repo") |

**0 PASS** — and every PILOT is conditional on a *specific, buildable* flip, not on a different product.

---

## 3. The Five Cross-Persona Convergences

### 3.1 The CLI version-chain gap — found TWICE, independently (P3 + P5) — the #1 actionable fix
Both the enterprise data engineer and the solo mid-market analyst discovered the same thing without coordination:
- `studio ingest --file` always creates **version 1**; there is **no `--append`** flag to load next month's file as vN+1
- `--replace` performs a **full reset** — versions, lineage, eval-claims all die ("a loaded gun for my monthly pattern" — P5)
- The 40-sheet fan-out is **Python-API-only**; the CLI silently ingests the first data sheet (P5: "a 40-sheet workbook silently becomes a 1-sheet dataset that looks successful")
- P5's kill test makes it existential: *"Two Python scripts before the product's flagship sentence functions. A true Excel-only analyst would be gone Wednesday."* — and his pricing verdict: **"without the two CLI fixes, it's worth $0 as a product to my company regardless of engine quality — because the engine never gets used the month I'm busy."**
- Effort: one flag + two `_register` hooks (the engine behind it exists and is tested). This is the cheapest, highest-leverage item on the board.

### 3.2 "Run the checks where the data lives" (P1 + P3)
Both enterprise personas independently identified the same flip: compile the gate/drift arithmetic to warehouse SQL (or a certified extract connector that binds source query + identity into lineage).
- P1: *"kills both the volume dealbreaker and the lineage gap in one move"*
- P3: *"the hard part (version pinning, receipts, severity policy, explain composition) is already built and is the part dbt doesn't give me. Move the arithmetic to Snowflake and I'll put it in front of the whole estate."*
- The comparison logic is ~150 lines of pure-Python set math — the moat (receipts, versioning, severity discipline) already exists on top of it.

### 3.3 The deterministic core is the product; the LLM agent is ahead of its market (ALL SIX)
Every enterprise persona reached the same ruling without prompting: **adopt the deterministic, offline path; disable `ask` in regulated contexts.**
- P1: "Customer-level bank data to an external LLM endpoint is dead on arrival… every feature I care about works on the LLM-free path. I would run it as a local CLI tool, never as an agent host."
- P2: "My org just isn't putting customer data in front of an LLM host this quarter."
- P4: "I can run the entire CLI/notebook path with no LLM attached — how it would run under my IRB protocol."
- P6: "`ask` disabled at kickoff; deterministic tools only. **No BAA is needed for the deterministic core — that's the wedge.**"
The receipts/UNVERIFIED discipline earned the highest praise of anything (P4: "the only LLM-adjacent design I'd trust with finance numbers"; P6: "the whole thesis in one screenshot") — but as **architecture**, not as a feature anyone will switch on in regulated shops today. Sell the receipts; ship the agent; let the market catch up.

### 3.4 The lake is a barbell (P5 vs P1/P2/P3)
The SQLite/CSV local lake is simultaneously:
- **The killer feature** for the mid-market/clinical personas (P5: "the lake is a folder is a *feature* — no server, no DBA, auditors on a USB stick"; P4: "local-only is a plus, full stop" under HIPAA; P6: "the only credible option that runs fully local for PHI extracts")
- **The dealbreaker** for the enterprise personas (P1: 10–40M-row panels vs a 541k demonstrated envelope; P2: 180M-row feature tables; P3: 800 dbt models the lake will never hold)
This is not a contradiction — it's **segmentation**. The same architecture wins the understaffed/local segment and caps the enterprise segment until warehouse pushdown exists.

### 3.5 The honesty dividend (unanimous — all six)
Every persona independently credited the same thing as the reason they kept reading:
- P1: "claims survived my first-pass audit better than most vendor materials"
- P2: "honest to a degree I've never seen in a vendor… its own score says 7 of 28"
- P3: "the code matches the docs; the docs match my scars — the reason the pilot is happening at all"
- P4: "the first vendor tool that cites the right literature in the right places — including the recommendations that make its own outputs look bad"
- P5: "the honesty of the codebase is the reason I believe the rest of it"
- P6: "the tool doesn't need me to inflate it. That alone puts it ahead of everything else I evaluated this year."
P6's procurement translation: METHODOLOGY.md is "a weapon" in regulated sales; one sentence + the Klarna story everywhere else.

---

## 4. Validated Differentiators (cross-persona DAILY-USE wins)

| Feature | Who claimed it as DAILY/top-tier | Verbatim anchors |
|---|---|---|
| **Leakage screens** (AUROC tiers, TE fingerprint, entity-panel) | P1, P2, P4, P6 | P1: "the strongest hour"; P2: "the flagship and it deserves the title"; P4: verified 3 layers, value-based; P6: demo #2 |
| **`studio explain`** | P2, P3, P5, P6 | P2: "my Monday-morning tool"; P5: replaces the day of hand-diffing; P6: demo #6 |
| **`check --dupes`** | P3, P5, P6 | P5: "worth more than tools I've paid for"; P6: "one found cluster pays for my entire engagement" |
| **Calibration stack** (slope/intercept, O/E, floors, CI-width audit) | P1, P4 | P1: "the best-evidenced feature in the product for my domain"; P4: "methods-section-grade numbers with receipts" |
| **Receipts + UNVERIFIED discipline** | P4, P6 (+P1/P2 as concepts) | P4: "the only LLM-adjacent design I'd trust with finance numbers"; P6: "the whole thesis in one screenshot" |
| **Accounting gates** | P5 | "literally my close checklist" — SAP field names included ("whoever wrote this talked to someone like me") |
| **Local-first/offline determinism** | P4, P5, P6 | The HIPAA/IRB wedge; "the lake is a folder is a feature" |
| **Persistent eval claims** (verified→rejected on data change) | P2, P3, P6 | P2: "the only mechanism that survives 'the metric was true when I checked it in March'"; P6: the anti-GE compounding pattern |

---

## 5. Blocker Taxonomy

1. **Scale/data-layer** (enterprise personas): in-memory Python gates, 100k-row warehouse caps, 541k demonstrated envelope, versioned-CSV storage multiplication. Segments: kills nothing at mid-market; caps everything at enterprise until pushdown.
2. **The two CLI seams** (P3+P5): `--append` and the 40-sheet fan-out — flagship workflows reachable only through Python shims.
3. **Boundary problems**: enforcement radius (P2 — production training in Databricks is outside the tool's metering); sampling caps (P4 — the 10k-row strided gate sample on PHI screens: "a tripwire, not a certification"; P3 — 50k gate sample vs exact drift); lineage stopping at the lake (P1 — the warehouse→extract→who-ran-it chain is the part validators interrogate).
4. **Format/output gaps**: no Excel/Word/PDF anywhere (P1's validators' fixed templates; P5's CFO: "auto-generated docs for the auditor and for me — the CFO still needs me to translate").
5. **Serving path** (P2): no inference-log story; the platform honestly self-reports the gap (Breck N3 unclaimed).
6. **Distribution maturity** (P6): "v0.7.0, one author, MIT, no releases/changelog/SBOM — procurement treats it as an uninsured dependency. This, not features, is the adoption blocker."
7. **No scheduler** (P3, P6): `--watch` is a terminal poll loop; compounding-vs-dying is determined by whether a scheduled refresh is wired before the champion leaves.
8. **Known, published gaps the personas verified and accepted**: schema-anchored detection on legacy column names (P1's kill-test #4), mandate-gates firing on shape (P6's 30-minute expectation-setting), metric registry thinness (P1, P5).

---

## 6. The Flip-Condition Roadmap (ranked by leverage ÷ effort, persona-cited)

| Rank | Change | Who needs it | Effort read | The unlock |
|---|---|---|---|---|
| 1 | **CLI `--append` + 40-sheet fan-out** | P3, P5 (found twice) | S — one flag, two hooks; engine tested | Mid-market becomes adoptable as-is; "stops being a Python library and becomes my data stack"; P5's $0→$150-300/month |
| 2 | **Serving-path wiring** (ingest serving snapshots as versions; one command + docs) | P2 | S–M — 80% of primitives exist | "The skew tripwire"; converts the hygiene tool into production infrastructure |
| 3 | **Warehouse pushdown** (gates/drift compiled to warehouse SQL; extract-connector lineage) | P1, P3 | M–L — ~150 lines of set math to port onto an existing moat | Kills volume + lineage gaps together; "in front of the whole estate" |
| 4 | **Distribution/productization** (PyPI, versioned releases, SBOM, support channel) | P6 (all three clients) | M — packaging, not code | "A CISO cannot underwrite clone-a-solo-repo"; unlocks regulated procurement |
| 5 | **Development-side pmsampsize** (Riley 4-criteria at cohort-design time) | P4 | M | Spans the full grant cycle; R becomes the plugin, AgentML the audit perimeter |
| 6 | **Validator/CFO format exports** (Excel/Word/PDF render of run cards + audit bundles) | P1 (2nd place), P5 | S–M | The evidence-package hour; the CFO translation layer |
| 7 | **One-command scheduled mode** (cron/CI examples around warehouse-sync + eval-claims) | P6 runner-up, P3 | S | The compounding-vs-dying determinant after champions leave |

---

## 7. Adoption Archetypes + Pricing Signals

**The YES archetype (P6, confirmed by all):** the understaffed regulated analytics shop — 30–100 people, 1–2 technical owners, external audit pressure, LLM usage restricted, data that gets modeled. Plus, conditional on fix #1: the solo/mid-market data person whose stack is Excel (P5's 20–30 saved hours/month).

**Pricing signals (all [SPECULATION], persona-stated):**
- P5: $150–300/month supported single-seat (WITH the CLI fixes; $99 self-serve); $0-as-product without them
- P6: fintech $20–50k/yr productized; retailer AP screen $5–15k fixed-fee (repeatable quarterly); health-tech $15–30k/yr
- Packaging consensus: **open-core or per-engagement service — NOT per-seat** (P6: "per-seat pricing would kill it the way it killed Dataiku — 300 seats, 4 users, rot")
- The dbt-evals clock: ~18 months before dbt absorbs the commodity half [SPECULATION]; the defensible core = domain gate catalog + receipts/audit artifacts + offline PHI mode

---

## 8. The Kill Tests (aggregated — what kills it in week 1, per persona)

- P1: the 8M-row day-one failure; lineage interrogation that can't reach the source; the format fight; one false blocker gate on legacy column names
- P2: `safe_features` wrongly excluding legitimate strong features (prevalence-dependent AUROC tiers); warehouse-sync setup >half a day; nobody opens a single save_receipt in two weeks
- P3: the 12-month replay finds only already-known drifts → "a nicer diff printer, PASS"; false-positive rate >50% on clean deliveries
- P4: would have been "gates as name-pattern theater" — verified false (value-based screens held)
- P5: no end-to-end explain on two real months by Friday of week 1 → uninstall
- P6: the engagement ends with "here's a lake, here's a CLI" instead of the self-running loop

---

## 9. What This Means for the Product

The panel's collective answer to "would you use it daily?" is: **the engine is right, the evidence discipline is rare, and the adoption blockers are mechanical, specific, and mostly small.** The consensus order of operations: ship the two CLI seams (days, unlocks the beachhead persona), wire the serving path (the production unlock), productize distribution (the procurement unlock), then warehouse pushdown (the enterprise unlock). Every claim in this synthesis traces to a persona report with file:line citations — the same standard the product holds itself to.
