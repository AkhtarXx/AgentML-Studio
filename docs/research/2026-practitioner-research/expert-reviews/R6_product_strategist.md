# VERDICT SHEET — EXPERT 6: Product Strategist
**Persona:** Product strategist for developer tools, ex-PM at a data platform that reached 10K+ users. Reviews for what practitioners will USE AND PAY FOR vs academic perfection projects.
**Session:** ses_d9b43599fffePqc3Gt4mEzMwFB · **Date:** 2026-12-11
**Inputs reviewed:** 99_SYNTHESIS + Reports 01, 03, 04, 08, 09, 10, 12, 17, 18; code audited: `cli.py` (30+ subcommands incl. `check` exit-code-2 semantics, `verify --claims`, `prep suggest/apply --force`, `ask`), `mcp_server.py` (17 tools + conditional `sync_warehouse`, readOnlyHint annotations, `AGENTML_ALLOW_FORCE` operator-only force gating), `prep_session.py` (B1/B2/B3 guard, suggest() with finding-id-cited reasons), `notebook.py` (`check`/`split`/`fit`, `safe_features`), `orchestrator.py` (profile→route→gates→contract; `verify_agent_report` where unverifiable≠verified), `ablation_report.md` (48/48 vs 18.8%, 0% FPR, sensitivity arm 56.2%, only 3 of 7 harnesses exercised).

---

# 12 Strategic Bet Verdicts

## 1. "Be the evaluation substrate for data agents" (MCP + gates + receipts)

- **VERDICT: BET NOW** (mechanism already shipped — the bet is committing GTM to it)
- **WHY:** Four vendors independently hand-rolled your exact layer within 12 months: dbt evals (deterministic data-test grading of agent SQL, "the agent start[ed] answering 4... Nobody noticed until finance did" — Report 18 F6), OpenAI's ~200 re-run vetted pairs (F11), Microsoft's Work Trend Index naming "evaluation infrastructure that can keep up with agents" as the bottleneck (F25), WrenAI's "correct instead of confidently wrong" pivot (F3). Report 08 F17: >90% of 45 surveyed DS agents lack trust/safety mechanisms — the emptiest cell in the taxonomy. Your MCP server already exposes 17 tools with safety annotations, operator-only force gating, and `verify_report` mirroring POST /verify. The wedge: warehouse-agnostic (dbt evals is dbt-garden-locked), deterministic where OpenAI's pairs are hand-maintained.
- **RISK:** The named consumers (DS-Agent/AIDE-class research agents) have no budget. dbt could productionize evals in-garden. Substrate plays only pay when a distribution partner (Claude Code/Cursor users, 57%/43% daily usage per State of Code) adopts it as default.
- **SUCCESS METRIC:** 10 external teams running agents against the MCP server weekly; ≥3 design partners replacing hand-rolled eval pairs; one dbt-eval-shaped YAML eval adopted by a non-dbt customer.

## 2. "Verified answers only" — every number carries its receipt

- **VERDICT: BET NOW**
- **WHY:** This is the single densest evidence chain in the corpus: the 4.2% number that "goes into the Monday board deck... nobody can reproduce" (Report 09 F25); "silent semantic errors are never caught by the loop" — the correct reframe is "can I verify whether it got the right answer" (F26); Tian Pan's prescription "make every number it does produce carry its receipt" (F27); OpenAI's own paper says hallucination is structurally rewarded (Report 10 F4); SO 2025's #1 frustration is "almost right" at 66% (Report 09 F14). Reality check: **receipts are currently prompt-enforced, not structural** — `agent.py`'s system prompt asks the model to ground numbers and name gate ids, and `verify_report` exists but is optional in the loop. The gap is small: auto-verify numeric claims in every `ask` answer and attach receipt objects (manifest hash, gates passed, source-row count, definition version).
- **RISK:** Over-verification friction (every number audited = slow answers); "unverifiable" verdicts could read as product weakness rather than honesty; competitors (Tableau Pulse already converged deterministic-first) productize receipts faster.
- **SUCCESS METRIC:** 100% of numeric claims in `ask` outputs carry machine-checkable receipts; the 4.2%-board-deck scenario reproducible in <2 minutes in a demo; 5 design partners using receipts in board decks.

## 3. Anti-hype positioning: "measured, replayable, hash-verified"

- **VERDICT: BET NOW**
- **WHY:** The loudest replacement claim publicly reversed: Klarna's 700-agent story → "lower quality... went too fast" → rehiring humans (Report 18 F26); Duolingo scaled 12x and ignited a quality backlash (F29); Brex displays "99.7% GL coded" with no evidence (F14); Microsoft's own survey: 86% treat AI output as "a starting point" and the top human skill is now "quality control of AI output" (F25). You uniquely own the proof format: the ablation report with its publication-grade honesty section (48/48 seeded, offline, reproducible, 0% FPR) is exactly the falsifiable evidence the Answer.AI/Devin-critique audience demands (Report 09 F3-F4). Zero build cost.
- **RISK:** Anti-hype undersells in hype-driven procurement; "boring" positioning can lose deals to vendors making bold unverifiable claims; requires sales discipline when a prospect asks "how many analysts does this replace?"
- **SUCCESS METRIC:** Methodology page live with zero unverified stats; win-rate tracked on deals where the Klarna question arises; ≥3 independent practitioner citations of your claim-trace table.

## 4. Excel-first mid-market wedge

- **VERDICT: BET NEXT**
- **WHY:** The pain is quantified and real: "SAP→Excel... That is the entire stack," 60–100 manual hours/month in finance (Report 03 F17); 40-sheet workbooks as the central hub (F18); "zero SQL experience among stakeholders" (F19). But reality check: **ingest only takes csv/tsv/zip/rows-json — no .xlsx**, the product path assumes Python/notebook fluency, and the research itself documents why this wedge resists tools: "most people would prefer their own daily Excel file than your awesome PowerBI" (Report 01 F19), and the finance-close motion is already owned by Numeric/Ramp/Brex with proven economics (Report 18 F12–F14). The viable version is narrow: xlsx ingestion + Excel-shaped static evidence packs, with the buyer being the finance-ops lead, not a DS.
- **RISK:** You'd compete against Numeric/Ramp's installed base with a worse-fit workflow product; mid-market manufacturers with zero SQL don't buy developer platforms; the 60–100-hour stat is one Reddit thread (n=1 company), not a segment measurement.
- **SUCCESS METRIC:** .xlsx first-class ingest shipping; 5 mid-market finance pilots; baseline 60–100 hrs/month measured down ≥30% via certified reports — before scaling GTM.

## 5. Regulated verticals the incumbents disclaim

- **VERDICT: BET NOW** (GTM focus — the product surface already exists)
- **WHY:** Microsoft's own FAQ bans Excel Copilot from "finance, legal, or medical" decisions (Report 10 F14); Databricks demands human review (F12); and developers resist AI most exactly where you'd sell: 65.6% won't use AI for predictive analytics, with the blocker being verifiability, not capability (Report 09 F15). The winning pattern already exists in your architecture: Atropos (clinical leader) runs approval gates + per-dataset data-fitness scores — AgentML's exact shape (Report 18 F15); BNY runs a data-issue-investigation agent in a bank (F24). Code reality: banking/healthcare/HR harnesses with PHI gates, keyed PII quarantine, audit lineage — all shipped.
- **RISK:** Long procurement cycles; the ablation only exercises 3 of 7 industry harnesses (documented limitation #8) — regulated claims need planted-flaw coverage across the other four; model-risk teams (SR 11-7-style) will demand validation documentation you don't yet emit.
- **SUCCESS METRIC:** 3 regulated design partners (1 bank, 1 clinical); the gate report accepted as a model-risk/audit artifact; planted-flaw ablation extended to all 7 harnesses.

## 6. "Integrity-verified benchmark runs" as a service

- **VERDICT: DEFER**
- **WHY:** The integrity vacuum is documented — MLE-bench's own README shows leakage in 6+ competitions and its leaderboard paused 2026-04-24 (Report 08 F9); SWE-bench deprecated over contamination (Report 09 F36). But kill-the-darling check: **no report in the corpus documents a buyer willing to pay for benchmark services** — it documents benchmark *authors* struggling. The buyers with budgets are agent vendors who build in-house (OpenAI's 200 pairs) or free-ride on public benchmarks. Your 213-dataset suite + seeded ablation is contamination-resistant, but "as a service" is a consulting-shaped line with tiny TAM and no WTP evidence.
- **RISK:** Labs view benchmarks as strategic moats, not purchases; publishing evals for others' agents invites gaming attacks against your own suite.
- **SUCCESS METRIC (if pursued anyway):** 10 customer conversations finding ≥2 labs committing budget to verified runs. Until then: use the capability as marketing (publish integrity-audited runs of public agents), not revenue.

## 7. "ML Test Score" auto-computation

- **VERDICT: BET NEXT**
- **WHY:** Breck's rubric is the industry-standard readiness test, and "none of these tests was implemented by more than 80% of teams" *at Google* (Report 12 F4); Tecton: only 9.5% have a full MLOps stack; no competitor productizes the rubric (Report 12 opportunity 1). Reality check: **no score emitter exists** — the ~90 gates compile into trimmed harness summaries and ODCS/OpenLineage exports but no Breck-shaped per-project score with a paydown roadmap. Cheap build on existing parts.
- **RISK:** Breck's 28 tests span infrastructure and monitoring that data gates cannot auto-verify — a partial mapping marketed as "ML Test Score" invites the exact fact-check you preach. Must ship as "ML-readiness score (Breck-aligned, covering X of 28 tests)" with honest coverage disclosure. Also a feature, not a category: it opens doors, doesn't close deals alone.
- **SUCCESS METRIC:** Score emitted on every run with documented Breck-category coverage %; cited in ≥5 prospect evaluations; 2 deals where the score was the deciding artifact.

## 8. Prep-time reduction as headline ROI (~40%)

- **VERDICT: BET NOW — as the ROI *unit*, with measured-not-asserted discipline**
- **WHY:** ~40% on collection+prep is the largest verified block in every instrument that measured it (Kaggle 2018 n≈16k: 41.1% DS-role mean; Anaconda 45→39→38%; Report 04 F7–F11), prep exceeds all modeling combined, and Monte Carlo: 40% of time firefighting, 61 incidents × 13 hours each (F19). The product attacks this: 30 preprocessing actions, suggest() (reasons citing finding-ids), apply() with guards. Practitioners already price their misery in hours ("Automate the data cleaning," Report 01 F2). The 90-day version: state "~40%, the largest block — never 80%" and quote hours-reclaimed *instrumented from pilots*.
- **RISK:** Time-savings claims are the most commoditized, least verifiable vendor claim, and METR proved perceived savings run +20% while reality is −19% (Report 09 F17) — an unmeasured time headline would betray the brand. Anaconda itself wrote "automation is not the solution" (Report 04 F10). The 80% myth is one fact-check away from torpedoing credibility.
- **SUCCESS METRIC:** Hours instrumented (not surveyed) across 5 pilot teams; a published methodology page with the 40% trace; ≥1 case study with measured hrs/week reclaimed against the 13-hour-incident baseline.

## 9. "Answer once, replay forever" for the ad-hoc treadmill

- **VERDICT: BET NOW**
- **WHY:** The pain is quoted in the buyer's own words: "90% of my team's time chasing down data and pulling together ad hoc reports"; "I could spend 40 hours just working on other people's requests" (Report 01 F11); "the 'quick data pull'... turns into almost a week of troubleshooting" (F14); self-service BI demonstrably failed to stop it (F12, F20). Reality check: **the replay machinery exists** — hashed split manifests, `--verify-run` replay for relate/forecast/train, `monitor` re-scoring later versions, `compare_versions`/drift, MCP delivery where requests arrive. The missing thin layer: a saved, named, re-runnable "answer artifact" so the second identical ask is a re-run and "why did the number change" (the biggest ad-hoc category, per synthesis Theme 5) becomes a diff.
- **RISK:** Adoption requires the requester-side habit change that failed for BI tools; a saved answer whose gates newly fail on fresh data must degrade loudly, or users lose trust in the replay.
- **SUCCESS METRIC:** Saved-answer re-run rate (target: ≥30% of saved answers re-run); second-identical-ask answered in <5 minutes; 5 pilot teams of one reporting measured weekly hours reclaimed against the 40-hour baseline.

## 10. Claim-trace discipline as brand differentiator (never say 80%/87%/85%/95%)

- **VERDICT: ALREADY DOING — now weaponize it**
- **WHY:** The discipline is demonstrably practiced in your own artifacts: `ablation_report.md` publishes eight numbered limitations including "conventions, not truths" threshold disclosure and the 3-of-7-harness gap; the research corpus tags every claim [VERIFIED]/[SNIPPET]. The market needs it: the 80% factoid traces to a Forbes reporter summing 60%+19% from an n≈80 vendor survey (Report 04 F3–F4), "87% never reach production" has no source study, and "VLDB Journal cites the 45% from a news article" (F21) — while "buyers increasingly arrive pre-armed with the trace" (ELL Advisory, F18).
- **RISK:** Internal drift — one sales deck reverting to "80% cleaning" destroys the whole position; discipline costs time-to-market vs competitors who just make numbers up.
- **SUCCESS METRIC:** Public methodology page live; a quarterly self-audit showing zero unverified stats in all collateral; external citations (HN/Reddit/analyst) of your myth-trace table as the reference.

## 11. Trust-collapse numbers in marketing (46% distrust vs 33% trust; "almost right" = 66%)

- **VERDICT: BET NOW**
- **WHY:** These are the rare marketing numbers that survive your own claim-trace audit: primary-sourced from the SO 2025 survey page directly (Report 09 F13–F14; Report 17 F14 confirms the inversion 42–43%→33% trust, 27%→46% distrust), independently corroborated by DORA 2024 (39% little/no trust), and they name your exact product gap — the #1 frustration (66% "almost right") and #2 (45.2% "debugging AI code is more time-consuming") are both closed by deterministic gates and receipts. Crucially they describe *adoption exploding alongside trust collapsing* — demand for the verification layer, not for less AI.
- **RISK:** These stats are becoming ambient in AI-safety marketing — they establish the problem, not you as the solution; overuse breeds banner blindness; SO's population is developers broadly, not data scientists specifically (DORA's "DS/ML specialists are the most AI-reliant role" covers that gap).
- **SUCCESS METRIC:** Message-testing lift vs a control claim (CTR/survey); 75%+ prospect recall of the pairing "problem stat + your measured stat (48/48 vs 18.8%)" in sales calls.

## 12. Auto-generated documentation (run-docs as the only adopted pattern)

- **VERDICT: BET NOW**
- **WHY:** Catalogs fail by the market's own testimony — "In all cases, it got zero usage"; Collibra "a complete failure" (Report 03 F25) — while the only adoption pattern Redditors endorse is "documentation as a byproduct of runs," against a backdrop of "transformations only they understand" (F17) and ERP dictionaries that lie (F19). Reality check: **every ingredient already ships** — `get_dictionary` (auto data dictionary), `get_lineage` (per-action params, row/column diffs, emitted code), `dict` CLI, ODCS/OpenLineage exports, verify receipts. The missing build is small: assemble these into a living run-doc artifact (definitions version, gates passed, metric-ambiguity advisories) that updates per run.
- **RISK:** Run-docs must be stakeholder-beautiful ("if it's not beautiful they will just ignore it," Report 01 F29) or they become another catalog; hand-maintained sections will rot like every catalog did.
- **SUCCESS METRIC:** ≥70% of gated runs emitting a doc artifact; stakeholder open/share rate on run-docs; 2 accounts retiring a catalog tool; audit-prep time cut measurably in 1 account.

---

# Top 3 Strategic Bets (evidence × GTM simplicity × willingness-to-pay)

**#1 — Bet 2: Verified answers, receipts on every number (delivered over Bet 1's MCP rail).**
Highest evidence density in the entire corpus (four independent chains: SO 2025 primary-sourced trust collapse; the 4.2% board-deck case; OpenAI's own paper on structurally rewarded hallucination; Tableau's deterministic-first convergence), and it maps to the smallest code delta — `verify_report` and provenance plumbing already exist; receipts just become structural in `ask` rather than prompt-enforced. GTM is a single demo: ask the question a stakeholder asked, get the number, get the receipt, replay it in front of finance. WTP: this is the answer to the #1 and #2 documented frustrations of a population where 84% use AI daily and 46% distrust it — and to the "agent answered 4 instead of 3 and finance noticed" fear dbt built a product around.

**#2 — Bet 9: "Answer once, replay forever" for the ad-hoc treadmill.**
The pain is quantified in the buyer's own words ("40 hours of other people's asks," "90% of team time on ad hoc reports"), it recurs across every sampled year, and self-service BI already failed to fix it — so the alternative isn't crowded. GTM is one narrative demo (the same ask, answered twice: first run gated, second a hash-verified replay with "here's what changed"). WTP: solo data scientists and team leads live this weekly and already budget for anything that shrinks the treadmill; the replay machinery is shipped code, so the build is a thin product layer, not a research project.

**#3 — Bet 3, armed by Bets 10 + 11: the measured brand ("measured, replayable, hash-verified").**
Zero build cost, entirely primary-sourced ammunition, and a uniquely defensible counter-narrative in a market where the flagship replacement claim (Klarna) publicly reversed and the reversal is documented verbatim. It multiplies bets #1 and #2: a product whose pitch is "every number carries its receipt" is only credible from a company whose marketing carries its own receipts — the claim-trace table and the 48/48-vs-18.8% ablation with its published limitations *are* the receipts for the company itself. That coherence is the moat no Brex ("99.7% GL coded," unlabeled) or Klarna ("700 agents," reversed) can copy without changing what they ship.

The one thing I'd explicitly not do this quarter: chase the Excel-first mid-market (Bet 4) or benchmark-runs-as-a-service (Bet 6). The first is a real pain in the wrong buyer's hands with incumbents (Numeric/Ramp) already in the seat; the second has no documented payer — the corpus proves benchmark *authors* have a problem, not that anyone will buy the fix.
