# L13 — Data-quality, observability, contracts and semantic-layer tooling (2015-2026): what exists, what users say, what to align with
Collected: 2026-11-26 · Agent: L13-dq-tools-semantic · Sources opened: 17 pages/APIs (fetched in full or by extraction) plus 16 search-result summaries used as `partial` · Searches run: 16 (the web-search budget ran out mid-lane; see "Not found")

Verified key: `yes` = I opened the page and read the number. `partial` = the claim appears only in a search-result summary, or the page was reachable but only part of it was read. `UNVERIFIED` = not opened.

## Top takeaways (ranked by impact on our project)

1. **Do not invent a gate DSL. Our `QualityGate` has `validation_logic: str` (free text) plus `severity: blocker|warning|info`. That is the weakest possible form.** ODCS v3.x (Bitol, Linux Foundation) already defines the vocabulary we need: `type: library|text|sql|custom`, `metric`, comparison operators (`mustBe`, `mustBeBetween` ...), `dimension`, `severity`, `unit`. OpenLineage's `dataQualityAssertions` facet is the standard wire format for results. Map to both; keep our domain stats as `custom`/`sql` entries (F1, F2, F3).
2. **Nobody has standardised "computed statistical gates" (PSI, WoE/IV, SRM, Benford, ADF).** ODCS library metrics are only `nullValues`, `missingValues`, `invalidValues`, `duplicateValues`, `rowCount`. Everything we do beyond that is `type: custom` with `engine: harness`, or `type: sql`. That is a genuine gap we occupy. It is also a risk, since no consumer will interpret those checks (F2, F20).
3. **The 2026 incumbents are in flux, which is an opening and a warning.** GX Cloud was shut down on 2026-06-01 after FICO bought it; GX Core went to Fivetran's stewardship. Soda Core v4 (Jan 2026) rewrote to data contracts, dropped SodaCL as the default and moved to the Elastic License 2.0. WhyLabs shut down; whylogs has had no release since 2024-12. Targeting a GX suite JSON now means targeting a vendor-less open-source project; targeting ODCS means a foundation standard that Soda and GX both reference (F4-F7).
4. **The "semantic layers make LLM analytics reliable" claim is true in a narrow, measured sense and over-sold in the broad one.** Best numbers: dbt Labs (Apr 2026) 98-100% with a semantic layer vs 84-90% for text-to-SQL on a modeled schema, but only 11 questions, vendor-authored, in-sample. Independent paired study (arXiv 2604.25149, 100 questions): a 4 KB semantic markdown doc lifted accuracy from 45.5-50.5% to 67.7-68.7%. So the ceiling without enforcement is about 68%, not 100% (F8-F12).
5. **Most of the gain is modeling, not the semantic layer.** In dbt's own benchmark, 3 added dbt models alone lifted Sonnet 4.6 text-to-SQL from 64.5% to 90.0%. For us: shipping "what is critical / what to drop" as structured context is worth about as much as any semantic-layer product (F9).
6. **The semantic-layer failure mode is refusal; the text-to-SQL failure mode is a confident wrong number.** That is the exact argument for our `/verify` contract. A deterministic check should refuse or flag rather than answer. The GROUND paper (2608.26157) shows that metric definitions alone still leaked row-level-security violations; only an enforcement layer reached zero measured violations (F10, F11).
7. **Maintenance, not capability, kills semantic layers.** AngelList (Aug 2026) argues stale definitions are worse than none and replaced the layer with a regenerated markdown catalog. Our playbooks are exactly this kind of declarative text. Add a `last_validated` date and a drift check on playbook content (F13).
8. **Structural contracts are not enforced where it matters.** On Snowflake, BigQuery and Redshift a dbt contract's `primary_key` is metadata only; the build passes with duplicate keys. Our gates are runtime-computed on the actual rows, which is the gap. Say so, but do not over-claim: we compute on a sample or profile, not the warehouse (F14).
9. **Label-error and leakage tooling exists, but nobody runs it at the preprocessing step.** cleanlab found at least 3.3% label errors on average across 10 benchmark test sets (6%+ on ImageNet validation). Not a duplicate of our checks; a candidate optional gate (F22).
10. **Do not export GX suite JSON first.** Order of value: (a) ODCS `quality` block (YAML), (b) OpenLineage `dataQualityAssertions` facet for results, (c) pandera schema `to_yaml` only for the structural subset, (d) GX suite only on request. The ODCS-in-OpenLineage proposal (#5176, opened 2026-11-17) is still untriaged, so it is an opportunity to contribute, not something to depend on (F3, F5, F19).

## Findings

### F1 — ODCS already provides a declarative check vocabulary that is a superset of our `QualityGate` fields
- Year / type: 2024-2026, standard
- Source: Bitol ODCS "Data Quality" doc, https://github.com/bitol-io/open-data-contract-standard/blob/main/docs/data-quality.md   Verified: yes (opened)
- Evidence: A `quality` entry has `id`, `name`, `description`, `type` (`library` default, `text`, `sql`, `custom`), `metric`, `arguments`, `query`, `engine`+`implementation` (for custom), `unit` (rows|percent), `dimension` (accuracy, completeness, conformity, consistency, coverage, timeliness, uniqueness), `severity`, `businessImpact`, `tags`, `scheduler`/`schedule`. Operators: `mustBe`, `mustNotBe`, `mustBeGreaterThan`, `mustBeGreaterOrEqualTo`, `mustBeLessThan`, `mustBeLessOrEqualTo`, `mustBeBetween`, `mustNotBeBetween`. `rule` is deprecated in favour of `metric`.
- Pain point / failure mode: Our `QualityGate.validation_logic` is an unstructured string; no consumer other than our own code can run or audit it. Our `severity` vocabulary (blocker/warning/info) does not match anything external.
- Implication for our harness: **Align, do not invent.** Add an exporter `QualityGate -> ODCS quality entry`: `gate_id -> id`, `name`, `check_description -> description`, `remediation -> customProperties`, `severity` via a fixed map, comparison -> `mustBe*`. Keep `blocker|warning|info` internally if wanted, but document the map (ODCS severity is free-form in the docs I read; I did not see a closed enum, so state that in the doc).

### F2 — ODCS library metrics are tiny; statistical/domain checks must be `custom` or `sql`
- Year / type: 2025-2026, standard
- Source: same doc as F1.   Verified: yes
- Evidence: Library metrics are exactly `nullValues`, `missingValues`, `invalidValues`, `duplicateValues`, `rowCount`. Vendor `custom` engines named in the spec text: Soda, Great Expectations, DQX (Databricks Labs); dbt tests and Monte Carlo monitors are mentioned. `sql` checks accept `{object}`/`{property}` placeholders.
- Pain point / failure mode: PSI, WoE/IV, Benford, SRM, Fisher DIR, ADF/KPSS, HIPAA Safe Harbor have no standard representation.
- Implication for our harness: Export our ~statistical gates as `type: custom, engine: agentml, implementation: {gate_id, params, version}` and, where a threshold on a scalar is the whole check (e.g. PSI < 0.25, SRM p > 0.001), also emit an equivalent `sql`/`mustBeLessThan` form so a generic reader sees the threshold. Document that `custom` is not portable. This is where we differentiate; claim it carefully.

### F3 — ODCS has no contract-level quality block (v3.2.0); checks hang off schema objects and properties
- Year / type: 2026-09/11, GitHub issue
- Source: bitol-io/open-data-contract-standard issue #344, https://github.com/bitol-io/open-data-contract-standard/issues/344   Verified: yes
- Evidence: Opened 2026-09-22, closed 2026-11-13. Maintainer reply, paraphrased: quality is linked to elements in the schema; there is no contract-level `quality` in v3.2.0.
- Pain point / failure mode: Dataset-wide gates (SRM across arms, leakage-by-name screens, "this table is PHI") do not fit a column or table scope.
- Implication for our harness: Attach dataset-wide gates to the `schema[0]` object (table level) when exporting. Do not emit a root-level `quality`; a strict JSON-schema validator will reject it. Add an export unit test that validates against the published ODCS JSON schema.

### F4 — GX Cloud was shut down on 2026-06-01; GX Core now sits under Fivetran
- Year / type: 2026, vendor event
- Source: Fivetran airflow-provider PR #244, https://github.com/fivetran/airflow-provider-great-expectations/pull/244 (opened); Code With SQL comparison, https://codewithsql.com/compare/soda-vs-great-expectations (opened); DataKitchen post https://datakitchen.io/blog/when-the-cloud-goes-dark-a-note-to-great-expectations-customers/ (opened, competitor, no dates)   Verified: yes for the date and the 1.18.0 behaviour; partial for "FICO acquired" (appears in the comparison page and search summary, not in the PR; the DataKitchen post does not name the acquirer)
- Evidence: The PR states GX Cloud "stopped being publicly available on 2026-06-01" and that GX 1.18.0+ raise an error for Cloud-backed contexts. The comparison page says announcement date 2026-05-06, FICO acquired GX Cloud, Fivetran stewards GX Core (Apache-2.0, repo now `fivetran/great_expectations`, 11.9k stars, pushed 2026-11-17 per GitHub API). 0.18 line EOL 2025-10-01. DataKitchen: customers had about 30 days to migrate tests and alerts.
- Pain point / failure mode: Customers had roughly one month to rebuild tests, alerts and retrain. A hosted, proprietary dependency can vanish.
- Implication for our harness: (1) Strong argument for exporting to open, file-based formats and not to any hosted product. (2) Drop any "GX Cloud" integration idea. (3) If we do emit a GX artifact, target GX Core 1.x file context only.

### F5 — Soda Core v4 is a rewrite around data contracts and a license change
- Year / type: 2026-01, vendor release
- Source: Code With SQL comparison (opened); PyPI JSON for `soda-core` (opened: version 4.32.0, uploaded 2026-11-25, license "Proprietary"); GitHub API `sodadata/soda-core` (license `NOASSERTION`); Kestra plugin PR #132 (search summary only)   Verified: yes for license/version metadata; partial for "from-scratch rewrite" and the January release date (the docs release-notes URL I tried returned 404)
- Evidence: Soda Core moved from Apache-2.0 to Elastic License 2.0, announced 2026-01-27 per the comparison page; v3 SodaCL is now legacy; v4 defines expectations in YAML data contracts verified through CLI/Python/Cloud.
- Pain point / failure mode: A check language users had written for years was demoted. ELv2 may block OSI-only organisations.
- Implication for our harness: SodaCL is a dead-end export target. If we ever emit Soda YAML, it should be v4 contract syntax, and that is lower priority than ODCS (Soda is listed as an ODCS custom engine).

### F6 — whylogs / WhyLabs: commercial shutdown, library unmaintained
- Year / type: 2025-2026, vendor event
- Source: appsecsanta WhyLabs review / markaicode pricing page (search summary only); PyPI JSON for `whylogs` (opened: 1.6.4, last upload 2024-12-03)   Verified: partial (PyPI date yes; shutdown and reported Apple deal are third-party; search summary says GeekWire reported it and neither company confirmed)
- Evidence: The platform repo was open-sourced; whylogs has had no release for about 23 months.
- Pain point / failure mode: Profile-based drift monitoring tied to a startup disappeared.
- Implication for our harness: Do not depend on whylogs profile format. If we want mergeable column profiles, use our own JSON, and name pandera/ODCS for contracts rather than whylogs for profiles.

### F7 — Other tooling is alive and moving; exact PyPI/GitHub states as of 2026-11-26
- Year / type: 2026, tool status
- Source: PyPI JSON and GitHub REST API (opened). Verified: yes
- Evidence: pandera 0.36.0 (2026-11-10, MIT, 4.5k stars, 507 open issues); great-expectations 1.25.0 (2026-11-12); evidently 0.7.23 (2026-09-11); giskard 3.0.1 (2026-10-02, repo `Giskard-AI/giskard-oss`, 6.0k stars); cleanlab 2.9.0 (2026-01-13, 11.8k stars, last push 2026-01-13); tensorflow-data-validation 1.21.0 (2026-06-11, 786 stars); pydeequ 1.7.0 (2026-09-14); deequ repo pushed 2026-10-20; OpenLineage-python 1.55.0 (2026-10-29); datacontract-cli 1.2.11 (2026-11-17, 1.1k stars); sweetviz 2.3.3 (2026-04-11); skimpy 0.1.1 (2026-11-12). `ydata-profiling` PyPI and GitHub lookups returned errors or a redirect; `deepchecks` PyPI lookup errored.
- Pain point / failure mode: n/a (status table)
- Implication for our harness: pandera, ODCS tooling (datacontract-cli) and OpenLineage are the active interop targets. TFDV is low-activity. cleanlab has been quiet since January.

### F8 — dbt Labs 2026 benchmark: semantic layer 98-100% vs text-to-SQL 84-90% (modeled schema); vendor, 11 questions
- Year / type: 2026-04-07, vendor benchmark
- Source: Ganz & Perigaud, "Semantic Layer vs. Text-to-SQL: 2026 Benchmark Update", https://docs.getdbt.com/blog/semantic-layer-vs-text-to-sql-2026   Verified: yes (opened)
- Evidence: ACME Insurance dataset (from the data.world benchmark), 11 questions x 20 runs, models claude-sonnet-4-6 and gpt-5.3-codex. Modeled project: Sonnet 4.6 text-to-SQL 90.0% vs SL 98.2%; GPT-5.3-Codex 84.1% vs 100.0%. Original unmodeled schema, all questions: text-to-SQL 64.5% vs SL 72.7%. Within SL scope: text-to-SQL 62.5% / 51.2% vs SL 100%. Out of scope ("too many hops"): SL 0%, text-to-SQL 70-100%. 2023 baseline (GPT-4): text-to-SQL 32.7%.
- Pain point / failure mode: Headline numbers are in-sample, tiny, vendor-run; the authors themselves list vendor bias, 11 questions and full-schema context as caveats.
- Implication for our harness: Quote the range, not the headline, and always with "vendor benchmark, 11 questions". Do not cite 100% in README.

### F9 — Most of the gain came from modeling the data, not from the semantic layer
- Year / type: 2026, vendor benchmark (same source)
- Source: same dbt post.   Verified: yes
- Evidence: An LLM added 3 new dbt models joining tables. Sonnet 4.6 text-to-SQL went from 64.5% (raw) to 90.0% (modeled) with no semantic layer in the path. GPT-5.2 on modeled text-to-SQL scored 68% vs GPT-5.3-Codex 84.1%, so model choice still moved results by 16 points on text-to-SQL while SL scores were near ceiling.
- Pain point / failure mode: Vendors attribute the whole lift to the semantic layer.
- Implication for our harness: Our "what to drop / what is critical / joins and grain" playbook output is the equivalent of pre-modeling. Position it that way, and measure it: run our context in front of an LLM and score accuracy with and without it, on a public question set.

### F10 — Independent paired study: a 4 KB semantic doc gives +17-23 points, to only about 68%
- Year / type: 2026-04-28, paper
- Source: Rumiantsau & Fokeev, arXiv 2604.25149, https://arxiv.org/abs/2604.25149   Verified: yes (abstract page)
- Evidence: 100 questions, Cleaned Contoso Retail Dataset in ClickHouse, Claude Opus 4.7, Sonnet 4.6, GPT-5.4. Schema-only: 45.5-50.5% accuracy. Schema plus 4 KB hand-written markdown (measures, conventions, disambiguation): 67.7-68.7%. All paired comparisons p < 0.01; models statistically indistinguishable within each arm. Single-shot, context-only; the abstract reports no separate hallucination rate (UNVERIFIED in the full PDF).
- Pain point / failure mode: Even a good semantic document leaves about one third of questions wrong in a single shot.
- Implication for our harness: Our claim that the harness reduces silent wrong numbers needs a number of this kind. Cheapest credible test: reuse this paired design with our playbook text as the "document" on a public question set.

### F11 — GROUND: governed definitions are not enough; enforcement (validate SQL, abstain) is what produced zero measured violations
- Year / type: 2026-07, paper (single author)
- Source: Pillai, arXiv 2608.26157, https://arxiv.org/abs/2608.26157   Verified: yes (abstract page)
- Evidence: 100-question synthetic enterprise benchmark, replicated on NHTSA data. GROUND validates generated SQL against schema, metric, join, grain, filter, security and cost rules before execution, then retries or abstains. Semantic-only grounding with exact metric definitions still leaked row-level-security violations. On an adversarial set across 4 models, enforced guarantees had zero violations; judgment-dependent behaviours (refusing undefined metrics) remained fallible.
- Pain point / failure mode: "We gave the model the definitions" is not a guarantee.
- Implication for our harness: Supports our design (deterministic gate plus `/verify`) over a context-only design. Cite as evidence, with the caveat that it is a single-author preprint on synthetic data.

### F12 — Earlier landmark: data.world knowledge-graph benchmark, 16.7% to 54.2% (GPT-4, 43 questions)
- Year / type: 2023-11, paper
- Source: Sequeda, Allemang, Jacob, arXiv 2311.07509 https://arxiv.org/abs/2311.07509 (via search result; abstract not re-opened); follow-up arXiv 2405.11706   Verified: partial
- Evidence: Per the search summary: OMG Property and Casualty enterprise schema, GPT-4 zero-shot over SQL 16.7% vs 54.2% over a knowledge-graph representation; low-question/high-schema-complexity cells 0% for SQL. The 2024 follow-up with ontology-based query checking reports 72.55%. The dbt post (opened) confirms the ACME Insurance dataset originated at data.world.
- Pain point / failure mode: 2023 numbers are stale; dbt's own re-run shows plain text-to-SQL roughly doubled (32.7% to 64.5%) with 2026 models.
- Implication for our harness: Do not quote 2023 figures as current. Cite as history only.

### F13 — "The semantic layer nobody maintains": drift makes semantic layers worse than nothing
- Year / type: 2026-08-28, practitioner blog (AngelList)
- Source: https://www.angellist.com/blog/the-semantic-layer-nobody-maintains   Verified: yes (opened)
- Evidence: Vendor semantic layers need a new YAML/DDL artifact, a query-time service and manual mirroring of every model change; stale definitions are "confidently wrong". AngelList instead generates a markdown catalog (1,400+ mart models, 59 domains) from the dbt manifest plus Snowflake information schema on every push, with a glossary carrying a "last validated" date and 13 skills routed by `AGENTS.md`. Self-stated trade-off: no deterministic planner-generated queries; correctness depends on documentation quality.
- Pain point / failure mode: Maintenance cost, drift, vendor lock-in.
- Implication for our harness: Our industry playbooks are static text and will drift (regulations, thresholds). Add `last_validated` and `source` fields to each gate/playbook entry. This also matches the "docs 47%" root cause in the existing synthesis.

### F14 — dbt model contracts enforce shape (names, types, not-null) but not keys on most warehouses
- Year / type: docs + consultancy blogs
- Source: dbt docs "Model contracts" https://docs.getdbt.com/docs/mesh/govern/model-contracts and Clarivant (via search summaries)   Verified: partial (search summary only; docs page not opened)
- Evidence: On Snowflake `primary_key`, `foreign_key`, `unique` are "definable and not enforced"; `not_null` is enforced; `check` not definable. Check constraints are enforced only on Postgres and Databricks per the summary. Sources, seeds, snapshots have no model contract.
- Pain point / failure mode: "The build passes with a duplicated key."
- Implication for our harness: Our runtime key-uniqueness and leakage gates are not duplicated by contracts. Keep. A `dbt` export (schema.yml `data_tests`) is a cheap secondary target because dbt consumers can run it where our server cannot.

### F15 — Databricks community benchmark: metric views took Genie from about 47% to 97%, with the author's own confounders
- Year / type: 2026, practitioner benchmark
- Source: Databricks Community "Which context improves Genie accuracy most?" https://community.databricks.com/t5/genie-hub/which-context-improves-genie-accuracy-most-i-benchmarked-4/td-p/174513   Verified: yes (opened)
- Evidence: `samples.wanderbricks`, 30 questions (15 scenarios x 2 phrasings), 2 runs per layer. Tables only 40%; +UC descriptions 47%; +metric views 97%; +example SQL 100%; +text instructions 97%. Tables-only got 1 of 36 business-definition answers right (missing definitions such as which booking statuses count as revenue). Commenter noted confounded layers, possible example-SQL leakage, ceiling effect and only 2 runs.
- Pain point / failure mode: Without definitions, "revenue" is a guess.
- Implication for our harness: Business-definition gates ("revenue excludes cancelled") are where the measured gap is. Consider a `definitions` section in each playbook that the verify step checks against.

### F16 — Databricks "Genie One" vendor benchmark (partial)
- Year / type: 2026, vendor blog
- Source: https://www.databricks.com/blog/genie-one-accuracy-why-curated-agents-need-governed-context (search summary only)   Verified: partial
- Evidence: Per the search summary: 125 questions on a fictional insurer; 93-95% with curated agents plus governed context, 83% with either alone, 64% tables only; definition accuracy 31% to 100%. I did not open the page.
- Pain point / failure mode: Vendor-run, small.
- Implication for our harness: Treat as directional only; do not quote without opening.

### F17 — Snowflake's "90% with a semantic model, about 2x GPT-4o single-shot" is an internal benchmark
- Year / type: vendor claim, repeated in a paper
- Source: Search summary citing Snowflake engineering blog, a Mistral case study and arXiv 2602.08320 / 2604.28049; Snowflake blog itself returned 403 when I tried   Verified: partial
- Evidence: About 90% on Snowflake's internal 150-question BI suite; gain from a semantic model about 20 points regardless of LLM. Third-party blog figures (Kanerika, Querio) of 85-90% with a semantic view vs 60-70% or 19.2% without are of unknown method.
- Pain point / failure mode: Non-reproducible, unlike dbt's public repo.
- Implication for our harness: Do not cite the Snowflake number as evidence. Prefer F8, F10, F15, which have public data or repos.

### F18 — Semantic-layer interchange standard exists and is early: Apache Ossie (formerly OSI)
- Year / type: 2025-2026, standard
- Source: https://ossie.apache.org/ (opened); search summaries for launch date and vendors   Verified: yes for what the page says; partial for dates
- Evidence: Declarative YAML with Semantic Model, Datasets, Fields, Metrics, Dimensions, Relationships; compliance tests that check consistent query results. Accepted to the Apache Incubator in July 2026 under the new name; the sample file shows version `0.3.0.dev0` and the page does not state a release (search summaries say 0.1.x and "no Apache release yet"; they disagree, so treat the version as unsettled). Launched 2025-09-23 per search summaries with Snowflake, Salesforce, dbt Labs and others. The page does not mention quality checks or data contracts.
- Pain point / failure mode: Metric definitions locked in each BI/semantic tool.
- Implication for our harness: If we ever describe metrics (e.g. "churn", "PSI of score"), watch Ossie, but do not build to it now: no stable release, no quality/contract coverage, so it is orthogonal to our gates.

### F19 — OpenLineage has a results facet and a draft proposal to carry contract definitions
- Year / type: spec + GitHub issue
- Source: https://openlineage.io/docs/next/spec/facets/dataset-facets/data_quality_assertions/ (opened); issue #5176 https://github.com/OpenLineage/OpenLineage/issues/5176 (opened)   Verified: yes
- Evidence: `dataQualityAssertions` facet (schema 1-0-3): required `assertion`, `success`; optional `column`, `name`, `severity` (`error` blocks, `warn` advisory), `description`, `expected`, `actual`, `content`, `contentType` (`sql|json|expression`), `params`. `success` and `severity` are independent. Issue #5176 opened 2026-11-17 proposes an ODCS dataset facet because "there is no facet transferring the tests definitions themselves"; labelled needs-triage, no maintainer reply, as of reading. GitHub API: OpenLineage repo pushed 2026-11-26, 2.8k stars, 423 open issues; openlineage-python 1.55.0.
- Pain point / failure mode: Lineage tools see test results but not what was tested.
- Implication for our harness: Emit one `dataQualityAssertions` facet per `/verify` or gate-run: `assertion = gate_id`, `success = passed`, `severity = error|warn` from blocker/warning, `actual`/`expected` from our `evidence`, `contentType = expression`. Cheap, standard, and makes our output consumable by Marquez/DataHub-style catalogs. Note `info` has no counterpart; drop or map to `warn` and document. Note also that `severity=warn` with `success=false` is legal, matching our non-blocking warnings.

### F20 — Evidence the contract world still separates "format" from "enforcement"
- Year / type: 2025-2026, newsletter
- Source: datapro.news "ODCS v3.1.0 Settles the Data Contract Format Without Settling Enforcement" https://www.datapro.news/p/odcs-v3-1-0-settles-the-data-contract-format-without-settling-enforcement   Verified: UNVERIFIED (title seen in search results; fetch returned 403)
- Evidence: Title only.
- Pain point / failure mode: A spec is not a runtime.
- Implication for our harness: Our differentiation is that we both specify and execute (`/verify`). Do not present ODCS export as enforcement.

### F21 — Monte Carlo and observability: tuning and alert fatigue are the recurring criticism
- Year / type: vendor/review blogs, 2025-2026
- Source: Sifflet "Monte Carlo Data Review 2025", RFP.wiki, Checkout.com tech blog, Acceldata (competitor), all via a search summary   Verified: partial (not opened)
- Evidence: Summary says out-of-the-box thresholds need tuning; one comparison describes 200 anomalies on day one and advises starting with 3-5 critical tables and a sub-10% false-positive rate before expanding; RFP.wiki scores alert prioritisation 3.7/5. Competitor sources are marketing.
- Pain point / failure mode: Anomaly-detection noise.
- Implication for our harness: We have deterministic thresholds from domain standards, not learned baselines, so we avoid this class. But our blockers will have false positives too; track a per-gate false-positive rate in the benchmark and ship `severity` downgrades accordingly.

### F22 — cleanlab: at least 3.3% label errors on average in the 10 most-used benchmark test sets
- Year / type: 2021, paper
- Source: Northcutt, Athalye, Mueller, arXiv 2103.14749 https://arxiv.org/abs/2103.14749   Verified: yes (abstract page)
- Evidence: "an average of at least 3.3% errors across the 10 datasets"; ImageNet validation at least 6%; with corrected test labels a smaller model (ResNet-18) can beat a larger one (ResNet-50) once mislabeled share rises about 6%.
- Pain point / failure mode: Evaluation sets silently wrong; model ranking flips.
- Implication for our harness: Not a duplicate of our gates (we check structure/leakage/domain stats, not label noise). Candidate optional gate for classification targets (e.g. banking default label), computed with confident-learning if cleanlab is installed. Keep optional; cleanlab last released 2026-01.

### F23 — Pydantic-style/pandera schemas can round-trip YAML/JSON, but only built-in checks
- Year / type: docs
- Source: https://pandera.readthedocs.io/en/stable/schema_inference.html   Verified: yes (opened)
- Evidence: `to_yaml()/from_yaml()`, `to_json()/from_json()`, `to_script()`; needs the `io` extra; "only built-in Check methods are supported" in serialisation; inferred schemas are drafts to edit. pandera 0.36.0, active (F7).
- Pain point / failure mode: Custom checks cannot be serialised.
- Implication for our harness: A pandera export covers only the structural subset (dtype, nullable, range, regex, isin). Fine as an optional exporter; all our stats gates would be dropped or written as custom Python. Do it last, for users who already run pandera.

### F24 — dbt-expectations and dbt tests are the "good enough" replacement route for GX in dbt shops
- Year / type: GitHub/HN (low evidence)
- Source: search results showed the `calogica/dbt-expectations` package and issue #289 ("rigid template" for results) and an HN comment describing it as GX-style tests without another tool   Verified: partial
- Evidence: I found no Reddit threads on GX abandonment (the search returned none). The notion that teams moved to dbt tests is therefore UNVERIFIED as a measured trend.
- Pain point / failure mode: Another service to run.
- Implication for our harness: Do not state "teams abandoned GX for dbt" in docs.

### F25 — GX 1.0 (Aug 2024) was a hard API break; store backends narrowed to files
- Year / type: vendor release + forum
- Source: GX Discourse thread "1.0 dropped support for non-filesystem based store backends?" https://discourse.greatexpectations.io/t/1-0-dropped-support-for-non-filesystem-based-store-backends/1968 (search summary); changelog; third-party migration pages (some look auto-generated)   Verified: partial
- Evidence: `create_expectation_suite` became `suites.add`; expectations became classes; `run_checkpoint` became `checkpoint.run()`; staff said nothing was removed beyond convenience methods.
- Pain point / failure mode: Churn: 0.x to 1.x to Cloud removal in under two years; the 0.18 line EOL 2025-10-01.
- Implication for our harness: A GX suite exporter has a moving target. If we emit GX JSON, pin a version and put it in the file.

### F26 — Profiling/EDA tools: slow, memory-bound, one-table, no decision output
- Year / type: blogs/comparisons
- Source: search summary of Real Python, pythondatabench 2026, Medium comparisons   Verified: partial (not opened)
- Evidence: ydata-profiling slow on millions of rows or hundreds of columns; `minimal=True` workaround; loads whole DataFrame; no Polars/Dask. Sweetviz stronger for two-frame comparison, less detail. Timings quoted: roughly 45-90 s full, 8-15 s minimal (ydata), 10-20 s (Sweetviz); a single 2026 source. One Real Python FAQ line says ydata-profiling was renamed fg-data-profiling in April 2026 and the original no longer receives updates; I could not confirm (my PyPI and GitHub lookups returned errors/redirect). Skimpy: no hits.
- Pain point / failure mode: They describe columns; they do not say what to drop or what is dangerous.
- Implication for our harness: We are not a profiler and should not compete on charts; our output is a decision-oriented profile. Frame as "profile plus verdict". Verify the ydata rename before writing anything.

### F27 — Deequ/PyDeequ, TFDV, Deepchecks, Giskard: coverage map and overlap with our checks
- Year / type: synthesis from tool status (F7) and background knowledge
- Source: PyPI/GitHub JSON (F7). Feature descriptions are from my background knowledge of these tools and were not re-opened this session   Verified: partial
- Evidence: Statuses in F7. Feature overlap: Deequ and TFDV do completeness, uniqueness, type, range, distribution-skew and drift (TFDV uses L-infinity / Jensen-Shannon; PSI is not built in, to the best of my knowledge, UNVERIFIED). Deepchecks and Giskard target ML-model validation and LLM testing. Evidently has data-drift presets.
- Pain point / failure mode: None of them contain domain gates (WoE/IV, Benford, SRM, Safe Harbor, HIPAA).
- Implication for our harness: We duplicate generic null/uniqueness/type/range/drift checks. Stop expanding those; expose them as ODCS library metrics instead of bespoke code, and spend effort on the domain layer.

### F28 — "Structural vs semantic" validation: already in our synthesis, and the contract standards confirm it
- Year / type: cross-source
- Source: ODCS doc (F1/F2) plus our existing synthesis cluster 5   Verified: yes for the ODCS part
- Evidence: ODCS library checks are all structural; semantic checks are `text` (non-executable) or `custom`.
- Pain point / failure mode: "Text" rules are documentation, not checks.
- Implication for our harness: Our domain gates are the executable form of what ODCS calls `text`. Export each as `type: text` plus a `custom` executable twin, so a reader sees both the intent and the runner.

## Contradictions & caveats
- **Semantic layer accuracy numbers conflict by design:** dbt 98-100% (11 questions, in-sample, vendor), independent 68% ceiling (100 questions, context-only, single shot), Databricks 97% (30 questions, confounded), Snowflake 90% (internal, unverifiable). Different questions, schemas, definitions of "correct". Do not average them. The consistent finding is only that explicit definitions help a lot and that results saturate on small sets.
- **dbt itself says SL accuracy applies only within modeled scope:** out-of-scope questions scored 0% on SL and 48-100% on text-to-SQL. "Reliable" means "refuses safely", not "answers more".
- **The 2023 data.world result is obsolete** (GPT-4). Current models roughly doubled text-to-SQL accuracy on the same dataset (32.7% to 64.5% per dbt).
- **Sources disagree on Ossie's version/date** and on whether GX Cloud was still sold (pricing page on 2026-11-07 still listed plans per one search summary).
- **No evidence found of GX users publicly abandoning it for dbt tests;** I only found the package existence.
- Many tool-comparison pages are vendor marketing (DataKitchen, Acceldata, Querio, Atlan). I treated them as claims, not evidence.

## Gaps vs our project
- **We do not emit any standard artifact.** No ODCS, no OpenLineage facet, no pandera/GX/dbt export. Smallest high-value additions: (1) ODCS quality YAML export (F1-F3); (2) OpenLineage `dataQualityAssertions` facet on gate run (F19).
- **`QualityGate.validation_logic` is free text.** Replace or supplement with `{metric|type, arguments, operator, threshold, unit, dimension}` so gates are machine-comparable and exportable.
- **No version/validated-date on gates** (drift risk, F13).
- **No measured effect of our context on LLM accuracy.** We cite no number of our own (F10 gives the experimental design to copy).
- **What nobody asked for:** a new gate DSL; bespoke generic null/unique/type checks (F27); competing with profiler chart output (F26).
- **What people clearly need that we partially do:** business-definition checking (F15), refusal rather than confident wrong numbers (F8, F11).

## Alignment recommendation (direct answer to the lane question)
1. **Primary target: ODCS v3.x `quality` entries** (YAML). Library metrics for the generic checks, `type: sql` for scalar-threshold checks, `type: custom, engine: agentml` for stats/domain gates, `type: text` for intent. Attach at table scope, not contract root. Validate exports against the official JSON schema in CI.
2. **Results target: OpenLineage `dataQualityAssertions` facet** (map blocker/warning to error/warn; `info` has no counterpart). Consider commenting on issue #5176 as the ODCS-in-OpenLineage path is undecided.
3. **Secondary, on demand:** pandera YAML for the structural subset (F23), dbt `schema.yml` data tests (F14). **Last/never:** GX suite JSON (churn, ownership change, F4/F25) and SodaCL (F5).
4. **Internal model:** keep `gate_id`, `severity`, `remediation`, but add structured fields so the ODCS and OpenLineage exports are lossless.

## Not found / could not verify
- The web-search budget (200 per turn, shared) ran out after 16 of my searches, so I could not search for: Reddit/HN threads on GX/Soda/Monte Carlo complaints, Elementary, Cube/Malloy/LookML/AtScale accuracy studies, Giskard/Deepchecks status text, Evidently criticisms, TFDV drift metrics, Uber commission-bug source. No such claim above is made from those; a follow-up lane could cover them.
- Not opened (fetch 403/404 or not attempted): Snowflake OSI blog (403), datapro.news (403), Soda release-notes page (404), dbt model-contract docs, Databricks Genie One blog, arXiv 2311.07509 abstract (figures via search summary), arXiv 2604.28049 / 2602.08320.
- `ydata-profiling` and `deepchecks` PyPI/GitHub status: lookups failed; the rename claim is a single secondary source.
- Whether ODCS `severity` is a closed enum: not seen in the doc I read.
- The HN Algolia queries I tried returned only irrelevant hits, so there are no HN thread scores in this lane.
