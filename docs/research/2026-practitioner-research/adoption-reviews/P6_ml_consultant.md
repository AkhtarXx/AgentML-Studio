# P6 — Independent ML Consultant Deployment Evaluation (fractional Head of DS × 3 clients)
**Persona:** 14 yrs; fractional Head of DS for a 40-person fintech, a 300-person retailer, a 60-person health-tech; evaluates and recommends/blocks tools; watched GE die quietly at two clients and a Dataiku rollout rot.
**Session:** ses_d99ef0a27ffeOE41XPFCzATWBU · **Date:** 2026-12-12
**VERDICT: fintech — ADOPT (inside the engagement; platformize if it survives one audit cycle) · retailer — PILOT (standalone screens = immediate free win) · health-tech — gated PILOT (retrospective, de-identified only).** "Would I put my name on it? Yes... The tool doesn't need me to inflate it. That alone puts it ahead of everything else I evaluated this year."

---

**Method:** read the merged tree, ran the suite on this machine, verified every load-bearing claim against file:line. Live verification: **1,492 tests collected** (matches the README badge exactly), `test_studio_security.py` passes (52 tests, 1 skip, 0 fail), `test_wave2_sql_eval_claims.py` passes (18/18).

## 0. Executive summary

This is the rare tool I don't have to lie about, and that changes my calculus. It is not a platform in the Dataiku sense — it's a **single-analyst verification instrument with receipts** that happens to have 7 domain brains. It installs in minutes (base deps pydantic/numpy/fastapi/httpx/uvicorn — no pandas), runs fully offline, and its fastest win (`studio check --dupes`) produces a CFO-legible dollar exposure number with zero config and zero LLM key. The receipts/audit-bundle system is the first thing I've seen in a decade that converts "trust me, the number is right" into a sha256-stamped artifact an auditor can replay.

The kill risk is not features — it's that this is a **v0.7.0 single-author MIT repo**, and my regulated clients' procurement will treat that as an uninsured dependency.

## 1. Three clients, one verdict each

### Fintech (40-person, regulated) — **ADOPT** (inside the engagement; platformize if it survives one audit cycle)
- **Where it slots:** Week 1 of a 6-week model-governance engagement. Their MRM/documentation backlog (every credit model needs evidence of split discipline, feature justification, monitoring plan) is exactly what the receipts + run cards + ml_test_score emit as a byproduct.
- **Week-1 demo:** ingest their lending book, plant nothing — let the harness find their real leakage. The `audit_bundle` markdown sidecar goes straight to internal audit as an engagement deliverable.
- **Why adopt and not pilot:** the security review actually passes here, and the alternatives don't do this job: dbt tests check what someone already knew to write; Monte Carlo watches pipelines, not model evidence. This fills the "evidence of split/leakage discipline" gap that today is a Word document nobody re-verifies.
- **Conditions:** deterministic core only in regulated scope; the `ask` agent stays off until DPA/legal sign-off.

### Retailer (300-person, Excel + some dbt) — **PILOT**, but the standalone screens are an immediate free win
- **Where it slots:** Week 1 AP duplicate screen needs no lake, no config, and handles their messy Excel exports. **One found cluster pays for my entire engagement.**
- **Week-1 demo:** dupes scan on their AP export, SRM gate (`ECM-GATE-03`) on their last A/B test file, `chart --html` for the merch VP.
- **Why not full ADOPT:** 300-person retailer with "Excel + some dbt" has maybe two people who will ever type a CLI command. The full lake/versions/claims discipline will not be maintained there. I adopt the *screens* permanently; the *platform* gets a 6-week pilot only if a named internal owner emerges — otherwise it becomes shelfware with a `datalake/` folder nobody opens.

### Health-tech (60-person, clinical) — **PILOT**, gated to retrospective, de-identified data
- **Where it slots:** Week 1-2 of a model-validation engagement on their readmission model. The healthcare harness encodes precisely the documented clinical-ML failure modes: PHI identifier screen, impossible vitals, discharge post-outcome leakage, patient-level GroupKFold enforcement, calibration mandates.
- **Week-1 demo:** their de-identified extract + their existing model's features → show them the post-outcome column the model has been quietly using, and the random split straddling patients.
- **The unique enabler:** the only credible option that runs **fully local/offline** — no BAA needed because nothing leaves the machine. Every SaaS competitor is dead on arrival for their PHI extracts.
- **Why not ADOPT yet:** clinical bar is higher. Real-data flaw recall is honestly published at ~0.70; several gates are mandates that fire on shape, not flaws — a 2-person clinical DS team will experience some advisory noise, and I need one cycle to tune expectations before their trust is spent.

## 2. Time-to-first-value audit (from the code, not the README)

- **Install:** `pip install -e .` — base deps pydantic, numpy, fastapi, httpx, uvicorn. Deliberately no pandas/duckdb in base. Extras opt-in per need. **The 9 FastAPI microservices are NOT required** — the CLI/MCP path runs the harness in-process. Docker Compose is optional packaging.
- **Config:** none. Lake root defaults to `./datalake`. The dupes screen needs no lake at all.
- **LLM key required for:** ONLY `ask` and `llm` subcommands. Verified: `providers.resolve()` hard-fails with "no credentials" and `run_agent` calls it first. Everything demoable — ingest, dict, harness, prep, verify, receipts, audit_bundle, eval-claims, explain, why, check, dupes, charts, certify_answer, answer_delta — is offline and deterministic.
- **Fastest visible win:** `studio check --dupes ap_export.csv`. Auto-detects columns by ERP-native conventions (vendor/lifnr/kunnr/dmbtr/xblnr), runs the layered scan, prints clusters + exposure, **exits 2**. Requires the client to do exactly one thing: export a CSV.
- **Honest hours-to-first-demo: ~1 hour** — venv + install 10-15 min; client's analyst exports AP file 15-30 min (always the real bottleneck, never the tool); run + interpret 10 min. +20 min if nonstandard column names (`--columns` mapping).

## 3. The demo I'd actually run (fintech, 25 minutes, every feature verified in code)

| # | Command | What the client sees | Pain it lands |
|---|---|---|---|
| 1 | `studio check --dupes ap_q4.csv` | Exit 2, duplicate-payment clusters with dollar exposure, OCR-variant pairs named | "We paid the same invoice twice and no one caught it." Finance feels this in the chest. |
| 2 | `studio ingest loans --file lending_q4.csv --target default` then `studio harness loans` | `BNK-GATE-01` post-outcome leakage block; sentinel-code findings (96/98) | "Our current model's 0.93 AUC is partly fiction." The leakage wedge — the #1 documented practitioner pain in their own research corpus. |
| 3 | `studio prep suggest loans` → `studio prep apply loans drop_leakage_columns` | The guardrail blocks unsafe edits, emits standalone pandas code + immutable lineage entry | "The fix is reviewable and reproducible — not a black box." |
| 4 | `studio verify loans --claims '[...]'` | VERIFIED / REJECTED with recomputed evidence | Determinism — the same claim re-checks forever. |
| 5 | `audit_bundle` | `audit_bundle_v3.md`: provenance receipt, content hash, gate failures, verified numbers, lineage chain + sha256 of the bundle | Hand to internal audit. Carries "NOT an audit opinion" — which, ironically, makes it *more* credible to auditors. |
| 6 | `studio explain loans --from v1 --to v2` | Deterministic diff: schema deltas, drift distances, flipped gates | The "silent monthly regression nobody re-checked" — the dbt-evals motivating story. |

Closer, if they allow one LLM key: `studio ask "Which columns are safe to train a default model on?"` — the loop appends a receipt audit and any number the model can't trace appears marked **UNVERIFIED**. For a regulated buyer primed by the Klarna reversal, watching an AI's answer get stamped with UNVERIFIED flags is the whole thesis in one screenshot.

## 4. The security review — walked like a CISO

**What's in the room:**
1. **Data residency — genuinely local-first.** A source-level test statically asserts no outbound-call primitives anywhere in `studio/`; the single outbound channel is URL-ingest download, SSRF-guarded with DNS-rebinding IP pinning. The MCP server is stdio, local. **Verified: without an LLM key configured, nothing leaves the machine.** This is the headline answer for the health-tech.
2. **The LLM question:** the question, the system prompt, and every tool result (capped 24,000 chars) go to the provider; tool results are data-derived (top-3 real category values, min/median/max; query returns actual rows). The docs say it plainly: "Sending data to any LLM API is a disclosure under HIPAA/GDPR — BAAs/DPAs are prerequisites." **My ruling: `ask` disabled at kickoff; deterministic tools only. No BAA is needed for the deterministic core — that's the wedge.**
3. **Secrets — above bar.** API keys in the OS credential store; keys read from stdin, never argv; masked-tail display; legacy in-file keys migrated to the keyring. The Windows chunked-keyring for oversized OAuth tokens is real engineering.
4. **Prompt injection through data:** deterministic ingest scan, masked samples, fixed 30-action typed catalog, no free-form exec — "data cannot become instructions or code; no egress" and the threat model explicitly refuses to say "injection-proof." That phrasing discipline is exactly what I want to hand a CISO.
5. **Model-settable destruction:** `force` stripped from the MCP schema, operator-only via env var; model-supplied salt/secret refused; readOnlyHint/destructiveHint annotations on all 21 tools. The 479/960 injected-delete evidence makes this rule easy to defend.
6. **Query sandbox:** DuckDB single-SELECT, external access off, allowed-paths pinned, caps — and the eval-claims path *reuses it verbatim* rather than re-implementing policy. One policy, one place. Correct design.

**What gets flagged:**
- **Vendor viability** — v0.7.0, one author, MIT, no releases/changelog/SBOM. A regulated client flags this as an uninsured third-party dependency before they ever read the threat model. **This, not features, is the adoption blocker.**
- The 9 microservices' HTTP plane is out of scope of the threat model. Mitigation: don't deploy them — the in-process orchestrator makes them unnecessary.
- No multi-user story: per-workstation sqlite/CSV tree, no auth, no audit log of *who*. Fine for analyst-workstation use; flagged if someone proposes a share.
- Known, honestly-published gaps (hash-shaped answer-smuggling gate "next step, not shipped"; DNS pin process-global; pattern scan capped and non-semantic).
- No compliance artifacts (SOC2/ISO), no support SLA.

**Verdict: passes** at the fintech with conditions. It would be the smoothest security review of any data tool I've brought in, largely because **the vendor pre-wrote the reviewer's report — including its limitations, which is the part reviewers never get.**

## 5. The competition I'd actually face

| Client | Real alternative | When AgentML wins | When it loses |
|---|---|---|---|
| **Fintech** | dbt tests + hand-built MRM docs; Monte Carlo | Wins vs dbt tests: 58 pre-built gates vs whatever tests a human remembered to write — the "you can only test for known problems" gap. Wins vs GE (dead at two of my clients — the REJECT ledger explicitly cites "config burden killed GE"). Receipts/audit bundles have **no incumbent** doing this for model evidence. | Loses to Monte Carlo at warehouse-scale pipeline observability — AgentML monitors per-model per-version, not an estate. |
| **Retailer** | "Nothing + Excel" (the real incumbent); ChatGPT for ad-hoc | Wins vs Excel: it can't do Levenshtein-1 OCR matching, and `check --dupes` needs one export. Wins vs ChatGPT: exit code, exposure number, replayable — versus "almost right" (66% top frustration). Switching cost ≈ 0 for the standalone screens. | Loses to nothing for the *platform*: 300-person Excel culture won't sustain lake discipline; no business-user UI — deliberately. Targets their 1-3 technical people. |
| **Health-tech** | Manual chart review + bespoke Python; no SaaS (PHI blocks it) | **Wins by default: the only pre-built, offline, PHI-screening harness on the market.** | Loses if the clinical team demands validated cut-points: gate thresholds are published conventions, not clinical standards; the four-fifths rule is explicitly "not a legal finding." |

**The dbt-evals collision:** dbt shipped evals Dec 2026 — experimental, inside the dbt garden. AgentML's `eval_sets` is warehouse-agnostic and **grades on held-out later versions** so a hardcoded answer passes the vet version and fails the later one (verified: grading *re-executes* the ground-truth SQL per version; the stored `expected` snapshot is explicitly "the bait, never the grading target"). That's a genuine technical lead — but dbt's distribution advantage is enormous. 12-18 months before dbt evals absorbs the commodity portion [SPECULATION].

**On "is 108/108 meaningful?"** — my prepared answer for a technical buyer, straight from the report's own caveats: *No, not as an absolute number — and the vendor says so on the same page.* The flaws were planted by the detector's author; the comparison arm is this same tool with its screens off — a construction; the fairer arm reaches 30.6%; tables are 108-192 seeded synthetic rows; grading is column-anchored; catches are schema-anchored; every threshold is a convention. What it *does* legitimately establish: 18 literature-cited failure classes are caught deterministically with 0% false positives on 108 clean controls, regenerable offline with fixed seeds. **Treat it as a regression suite proving the gates fire on the classes they encode — not as a field accuracy claim. The fact that the vendor publishes this section at all is worth more than the 108.**

## 6. Maintenance burden — GE death or compounding?

**Who keeps gate thresholds current? Nobody at the client — by design.** The panel explicitly REJECTED a per-client threshold config surface; drift thresholds are relative-to-reference, zero-config. This is the single biggest structural difference from GE: **GE made the client maintain expectations; AgentML ships conventions and auto-runs.** The tradeoff must be disclosed: when a threshold misfires for a client's data, the fix is an upstream code change, not a YAML toggle.

**The two post-engagement futures:**
- **It compounds if** the engagement ends with the self-running loop wired: scheduled `warehouse-sync` → auto-drift receipt on every save → eval claims re-verified with human-vetted claims flipping verified→rejected → monthly answer_delta / audit bundle delivered to a named consumer. Value arrives **without anyone maintaining gates**. That is the anti-GE pattern.
- **It dies if** the engagement ends with "here's a lake, here's a CLI." Then no new versions land, claims never re-verify, the `datalake/` folder becomes a frozen artifact — the quiet GE death I've watched twice.

**The determinants, in order:** (1) a named internal owner who runs one command a month; (2) a scheduled refresh that keeps versions flowing; (3) a consumer of the receipt artifacts — if nobody reads the audit bundle, it's theater. I'd scope engagements to deliberately install (1)-(3) and treat the rest as rented capability.

**Alert-fatigue honesty:** several gates are mandates that fire on data *shape* (temporal-validation, class-imbalance, lab-missingness, HR protected-attribute advisories). The suite excludes these from ablation graders for good reason, but the client *sees* them in output. Mitigation exists (severity tiers; eval-set messaging never frames data movement as agent error), but I will spend 30 minutes of expectation-setting in week 1 or lose trust in week 2.

## 7. Pricing / packaging logic **[SPECULATION — explicitly marked]**

- **Fintech:** the audit-bundle/receipts system replaces days of manual MRM evidence assembly per model, per quarter. Realistic internal willingness-to-pay: **$20-50k/yr** if productized — the price of one avoided model-governance finding or one week of audit prep. Today it costs $0 plus my rate, which is exactly how I'd deploy it.
- **Retailer:** one duplicate-payment cluster typically exceeds five figures; the screen is free and runs in seconds. No rational price resistance — the resistance is attention, not budget. Fixed-fee "AP duplicate & fraud screen" bolt-on: **$5-15k one-off**, repeatable quarterly.
- **Health-tech:** PHI-safe local screening replaces manual chart-review sampling. **$15-30k/yr** as a validated internal tool, contingent on the distribution problem.
- **Packaging that fits:** NOT per-seat SaaS — no server, no tenancy, no auth (by design). The viable shapes: **(a) open-core** — free CLI/lake/gates/receipts; paid = hosted scheduling + dashboards + attestation workflow + supported enterprise distribution (SBOM, signed releases, SLA); **(b) per-engagement service** — "data verification audit" fixed-fee using the tool as the instrument; **(c) embedded** — OEM into audit/advisory firms. **Per-seat pricing would kill it the way it killed Dataiku (300 seats, 4 users, rot).**
- **The dbt-evals clock:** if dbt evals graduates, the commodity half (stored claims, SQL grading) gets absorbed within ~18 months [SPECULATION]. The defensible core is the *domain gate catalog* + *receipts/audit artifacts* + *offline PHI mode* — none of which dbt will build for non-dbt data.

## 8. Verdict

**The YES archetype: the understaffed regulated analytics shop** — 30-100 people, one or two technical owners, external audit pressure, LLM usage restricted, data that gets modeled. That's my fintech, exactly. There, the tool's three currencies — receipts an auditor can replay, deterministic gates on documented failure classes, and honest self-labeling — map to obligations they already have and evidence they already struggle to produce. It slots into week 1, demos in an hour, passes security review, and its auto-running checks compound without maintenance.

The retailer gets the standalone screens forever and a platform pilot only if an owner appears. The health-tech gets a gated retrospective pilot — genuinely the only local-first option for their PHI extracts, held back by validation bar and advisory noise, not by the code.

**On METHODOLOGY.md as a sellable differentiator:** to a technical buyer at a regulated firm — yes, this is a weapon. It is the first vendor page I could hand a client that *debunks the vendor ecosystem's own favorite numbers* with receipts, publishes its own limitations next to its headline, and tells the Klarna story against its own category. To a 300-person retailer's CFO it's inside-baseball — it compresses to one sentence ("we refuse to quote the numbers everyone else quotes") and one story (Klarna).

**The single change that unlocks the other two clients: productize the distribution, not the features** — a versioned PyPI package, releases with changelogs, an SBOM/security-review pack, and a named support channel. Verified reality: the code is already adoption-shaped (xlsx ingest, exit codes for CI, `--json` everywhere, offline determinism, honest labels). What blocks the health-tech and second-year fintech isn't a missing gate — it's that **a CISO cannot underwrite "clone a solo GitHub repo and pip install -e ."** Runner-up: ship a one-command scheduled mode (cron/CI examples around `warehouse-sync` + `eval-claims`), because that's what determines whether it compounds or dies after I leave. [SPECULATION]

**Would I put my name on it?** Yes — as an engagement instrument at the fintech next quarter, with `ask` disabled, the microservices undeployed, and an eval-claims file wired to their monthly refresh before I hand over the keys. I've killed GE twice and watched Dataiku rot; this is the anti-both, and its honesty budget — the published limitations, the "NOT an audit" disclaimer, the UNVERIFIED stamps — is the thing I'd stake credibility on. **The tool doesn't need me to inflate it. That alone puts it ahead of everything else I evaluated this year.**
