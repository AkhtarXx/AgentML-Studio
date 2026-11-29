# Lane 7 — DataOps / Data Quality / Pipeline Tooling: Practitioner Pain Points (2015 → 2026)

Agent: `research-lane7-dataops` · Repo: `agentml` · Status: research-only, no code edits.

Scope: the infrastructure layer under data prep/analysis — data quality frameworks, observability, orchestration, notebooks→production, data versioning, catalogs/dictionaries, semantic layers, data contracts, column-level lineage, and practitioner wish lists. Evidence types: `survey|reddit|hn|paper|blog|vendor|report|user_review`. Vendor-sourced material is labeled; independent practitioner voices preferred.

---

## 1. Timeline (what changed, when, why)

| Year | Event |
|---|---|
| 2014–15 | Maxime Beauchemin starts Airflow at Airbnb (Oct 2014); open-sourced & announced June 2015 at OpenAir. "Configuration as code" DAGs disrupt the cron/Azkaban/Oozie era. |
| 2016 | Apache Hudi created at Uber (upserts/freshness on lakes). Databricks begins Delta Lake development. Beauchemin's "The Rise of the Data Engineer" fuels the data-engineering wave. nteract's Papermill emerges. |
| 2017 | Great Expectations founded as a side project (Abe Gong, James Campbell); public launch at Strata 2018. Uber's NYC driver-commission bug (silent, 2.5 yrs, ~$45M refunds) becomes the canonical "pipeline ran green, data was wrong" story. Delta Lake ships to Databricks customers. |
| 2018 | AWS open-sources Deequ; Netflix creates Apache Iceberg (Hive-scale limits); Netflix publishes "Scheduling Notebooks at Netflix" (Papermill pattern). Airflow in Apache Incubator. |
| 2019 | Airflow becomes Apache top-level project (Jan; 234 companies). Delta Lake open-sourced. Pimentel et al. publish the 1.4M-notebook reproducibility study (only 4.03% reproduce results). "Airflow Is Overkill" essay (Prefect founder Dylan Sather) opens the orchestrator-replacement era. Gartner's "data lakes become data swamps" (90%) marks the first-lake hangover. |
| 2020 | Airflow stagnates (flat downloads, version stalls) then ships Airflow 2.0 (Dec) — the revival inflection. CHI 2020 paper documents notebook pain points. Martin Fowler publishes "Don't put data science notebooks into production" (Nov). |
| 2021 | Prefect 2.0 & Dagster rise as "asset-oriented" alternatives; Kestra and Mage appear. lakeFS popularizes "Git for data." Ploomber ships notebook-pipeline tooling. |
| 2022 | Soda Core released (SodaCL YAML DSL). Monte Carlo/Wakefield survey: data pros spend ~40% of time on data quality; 61 incidents/month avg. fal.ai's "The Unbundling of Airflow" (Feb); Shopify's "Lessons learned running Airflow at scale" (May); "Airflow's Problem" (Aug). dbt_metrics package era of metrics-in-dbt begins. |
| 2023 | dbt acquires Transform → MetricFlow/dbt Semantic Layer (the "semantic layer wars" year; Cube, Looker, Hex, Atlan all pitch in). Data-contract movement ignites (blog wave + tooling; e.g., datacontract-cli). Great Expectations announces GX 1.0 plan (Dec) and admits the learning-curve problem. Soda survey: 61% of data engineers spend ≥half their time on data issues. |
| 2024 | GX Core 1.0 GA (Aug 22): breaking rewrite — YAML/config files, Validator, Data Assistants, Profilers, and old Custom Expectations removed. dbt ships unit tests (v1.8/1.9 era) and strengthens model contracts. Discord picks Dagster+dbt over Airflow. Hugo Lu publishes "Unpopular Opinion: Column-Level Lineage is not a feature you need" (Nov). "Why don't data engineers test?" Reddit wave. |
| 2025 | Airflow 3.0 (April); IEEE Spectrum frames it as "Airbnb's dying software gets a second life" (35–40M downloads/month). Datadog acquires Metaplane (April). GX 0.18 and below sunset (Oct 1). "I Broke 7 Orchestrators" genre emerges (Mage's silent partial-failure bug documented). |
| 2026 | dbt/Fivetran takes stewardship of Great Expectations (Aug), admitting "OSS development slowed as GX Labs focused on GX Cloud"; roadmap revives Custom Expectations (1.21+). DataKitchen publishes the 849-comment "We Just Eyeball Row Counts and Pray" study of why data engineers don't test. "Why all data catalogs suck?" Reddit thread epitomizes catalog fatigue. Observability category consolidates (Datadog, Boomi/Elementary) amid persistent "expensive, mostly false positives" complaints. |

---

## 2. Numbered findings

Each finding: claim → quote (verbatim where possible) → source, URL, year, type.

### A. Data quality frameworks (GE, Soda, dbt tests, pandera, deequ, TFDV)

**F1. Great Expectations' core complaint across its life: extreme complexity, steep learning curve.**
"It's a configuration nightmare. … this tool is not for the faint of heart… it would take a serious amount of learning, effort, code, and configuration to implement well." — Confessions of a Data Guy blog, 2021. https://www.confessionsofadataguy.com/data-quality-great-expectations-for-data-engineers (blog)

**F2. GE itself admitted the learning-curve failure in announcing 1.0.**
"We started hearing very consistent feedback from the community: The plethora of options made the learning curve too steep. The constant need to pick how to accomplish the next step left users feeling lost even when they used our documentation." Also: "there are currently 19 parameters for `run_checkpoint`, including 6 dictionaries or lists of dictionaries… we plan to reduce them by a factor of… 19 (well, almost)." — GE blog "The next step for GX OSS: 1.0", Dec 5, 2023. https://greatexpectations.io/blog/the-next-step-for-gx-oss-1-0 (vendor)

**F3. The v1.0 rewrite (Aug 2024) broke everything at once — a mass migration tax on its most loyal users.**
GX Core 1.0 removed block-style Data Sources, the Validator workflow, `batch_request`, Checkpoint templates, and — most painfully — Data Assistants, Profilers, and the old Custom Expectations. A user on the GX forum: "Are there any configuration changes? Some features in the older version seem to be broken, and I'm finding it difficult to transition… it's frustrating that there isn't a straightforward way to transition to the latest version." — GX forum, Nov 20, 2024. https://discourse.greatexpectations.io/t/how-do-i-transition-from-0-17-version-to-1-2-4/2003 (user_review); changes list: https://greatexpectations.io/blog/changes-to-know-for-gx-core-1-0 (2024, vendor)

**F4. GE 2024–2026 direction change: OSS neglected for GX Cloud, then donated to dbt/Fivetran.**
"Great Expectations has a new home: dbt/Fivetran has taken stewardship of the library… Over the last few years, OSS development slowed as GX Labs focused on GX Cloud, their commercial offering." Also: "The GX community has documented many gaps over the years, some of which were simply not prioritized… many… were closed as 'won't fix'." — GX Roadmap announcement (Josh Stauffer), Aug 17, 2026. https://discourse.greatexpectations.io/t/gx-roadmap-community-meetup/2392 and https://github.com/fivetran/great_expectations/discussions/12072 (vendor/community)

**F5. GE war story: engine mismatches make simple workflows absurd.**
A practitioner recounting 11 steps of friction to get row-level failed-row indexes out of Snowflake and into DataHub: "The Datahub 'action' works only with the SQLAlchemy engine, while I receive validation results from the Pandas engine… So, I need to use two engines… At this point, I'm in tears." — "Why Great Expectations Failed to Meet My Expectations," Medium (kategera6), 2023. https://medium.com/@kategera6/why-great-expectations-failed-to-meet-my-expectations-8a9d92f7912f (blog)

**F6. Soda (SodaCL) is the "easy" alternative — and practitioners say exactly that.**
"I'm fairly certain I would pick soda-core over Great Expectations any day. Why? easy installation and administration. concepts are way more intuitive. writing checks is easy…" Commenter: "Once I had a look at this, I immediately ditched great expectations. Found it difficult to explain or make it simpler for faster adoption." — Confessions of a Data Guy, Sep 14, 2022. https://www.confessionsofadataguy.com/soda-core-data-quality-at-scale (blog)

**F7. But Soda's model has a hidden scale failure: hand-written checks don't cover a growing warehouse.**
"A warehouse of 300 tables with hand-authored coverage usually means 40 tables are covered well and the rest are covered by hope… explicit checks are excellent for the rules you thought of and silent about everything else." — AnomalyArmor blog, Sep 7, 2026. https://blog.anomalyarmor.ai/what-is-the-best-soda-alternative-in-2026/ (blog). Community-size complaint: "lack of community discussion and support around Soda" — cybersierra tool comparison, 2025. https://cybersierra.co/blog/best-data-quality-tools (blog)

**F8. dbt tests: structurally blind to four classes of data-quality problems.**
"dbt tests run after your models are built. That single architectural fact creates four categories of data quality problems that dbt tests are structurally unable to catch, regardless of how many tests you write": source-data quality (tests run post-load), freshness between runs, cross-system consistency, and business-rule/semantic validation. — Vexdata, "Why Your dbt Tests Are Not Enough," Nov 12, 2026. https://www.vexdata.io/post/why-your-dbt-tests-are-not-enough (blog)

**F9. "Green tests, wrong numbers" — the semantic gap in one anecdote.**
"Your dbt CI pipeline is green. All tests pass — not-null, unique, accepted_values, relationships. You merge the PR. Two days later, a stakeholder messages: 'The revenue numbers look wrong.' … Data can be high quality and still be wrong." A team shipped a fully-tested model whose only bug was an incorrect filter; bad data flowed a week before anyone noticed. — Recce AI blog, Feb 16, 2026. https://reccehq.com/ai-blog/why-dbt-data-wrong-when-tests-pass (blog)

**F10. Even dbt's built-in tests have semantics that surprise users (NULLs pass).**
"The built-in unique + relationships tests also ignore null values, and will pass even if nulls are present." — dbt-labs maintainer jtcohen6 confirming `accepted_values` passing on NULLs, GitHub issue #8543, Sep 2023. https://github.com/dbt-labs/dbt-core/issues/8543 (user_review/issue)

**F11. Test suites rot: one mature team cut tests by 80% to make them actionable.**
"If ignored, test failures can clog up a pipeline and create unactionable noise… one failing test becomes two becomes ten and suddenly you have too many test failures to act on any of them." Tempus: "we… cut the number of tests down by 80% to create a more mature framework that includes metadata and emphasizes actionability." — dbt Developer Blog (Noah Kennedy, Tempus), Jan 24, 2023. https://docs.getdbt.com/blog/aggregating-test-failures-with-dbt (blog)

**F12. dbt's own docs codify classic test anti-patterns, confirming field-wide behavior.**
"Tests that cannot fail… not_null on every column… Warnings nobody reads… Full-table tests on huge fact tables… No owner. An alert that lands in a shared channel with no name attached is an alert nobody fixes." — Kanerika "dbt Data Quality: 5 Controls," Nov 7, 2026. https://kanerika.com/blogs/dbt-data-quality (blog)

**F13. Academic study of DQ frameworks (Deequ, Pandera, dbt, GE, TFDV) documents shallow real-world usage.**
EASE 2024 paper "Data Quality Assessment in the Wild: Findings from GitHub" analyzes usage of the five most-starred open-source DQ tools on GitHub and finds adoption dominated by basic checks (e.g., greater/less/than/equal row-count patterns) rather than rich expectations. — ACM EASE 2024. https://dl.acm.org/doi/fullHtml/10.1145/3661167.3661213 (paper)

**F14. Framework choice by elimination: "Who needs Deequ or Great Expectations?"**
"Who needs Deequ or Great Expectations? A lightweight and straightforward way to add data quality to Pandas — use Pandera + Hamilton." — Show HN by Stitch Fix engineer (krawczstef), Aug 2022. https://news.ycombinator.com/item?id=32309905 (hn)

### B. Observability platforms (Monte Carlo, Elementary, Metaplane, Soda)

**F15. Observability pricing is the #1 complaint; Monte Carlo is the lightning rod.**
"One user on r/dataengineering called Monte Carlo 'incredibly overpriced' and added that the sales staff 'doesn't even know the basics'; another's blunter verdict was that it is extremely expensive and only makes sense if your company has money to spare. In a broader tooling thread, users described the whole observability category as 'extraordinarily expensive,' at '$50k or more.'" — Panoply review compilation, 2026. https://panoply.io/tools/monte-carlo (report/user_review compilation). Thread context: r/dataengineering "Thoughts on Monte Carlo" (Mar 2023). https://www.reddit.com/r/dataengineering/comments/11g7zpp/thoughts_on_monte_carlo_data_observability_company

**F16. Practitioners question the whole category's ROI — "expensive, mostly false positives."**
From "Is anyone here actually using a data observability tool? Worth it or overkill?" (r/dataengineering, 2025): "None of these projects ended up seeing the observability tool as an indispensable tool. From what I can remember, there was one or two cases where the tool caught an issue before anyone else. But they are expensive, and there are mostly false positives." Also in thread: "I think they are overkill for the price, but I think some level of observability is essential." — Reddit, Jun 2025. https://www.reddit.com/r/dataengineering/comments/1lj2tnp/is_anyone_here_actually_using_a_data (reddit)

**F17. What observability does NOT catch: semantic/domain errors — by construction.**
Vendor-independent framing repeated across sources: monitors catch freshness, volume, schema, distribution anomalies — not whether the data is right for the business. "Data correctness — whether the data is right for the business — is fundamentally different from data quality, which measures structural integrity… Data can be high quality and still be wrong." — Recce, 2026 (blog). Monte Carlo's own docs concede testing-relevant blind spots by pitching "beyond simple tests," and the Sifflet review of Metaplane (a competitor, labeled) notes: "Alert fatigue is common during onboarding… a stream of urgent and irrelevant anomalies with no clear way to tell them apart." — https://www.siffletdata.com/blog/metaplane-review (2025, vendor-competitor)

**F18. Anomaly-detection mechanics cause the noise: simple z-statistics, auto-expanding bounds.**
Elementary G2 review: "when an anomaly occurs, the upper and lower bounds expand, making it difficult to easily disregard the anomaly"; Reddit: "The anomaly detection is often a simple Z-statistic, so there is little chance of reducing false positives (other than accumulating more history)." — G2 (2025) https://www.g2.com/products/elementary-data/reviews; Reddit (2025) same thread as F16. Also: "If you don't have access to someone who can tell you if an anomaly is an error or not, these tools will be very annoying." (same thread)

**F19. Coverage limits: dbt-only or warehouse-only visibility.**
"Where it falls short: it is dbt-only. If you have pipelines outside dbt (ADF, Airflow, Spark jobs), Elementary has no visibility into them… a broken dbt model surfaces in Elementary, but you have to manually trace which reports are affected." — MetricSign comparison, Jun 2026. https://metricsign.com/blog/best-data-observability-tools (blog). Metaplane: "Its promises are few… no incident correlation, impact scoring… BI-layer coverage is not a focus" — Sifflet review, 2025 (vendor-competitor, labeled).

**F20. Category consolidation signals unmet needs: Datadog acquired Metaplane (Apr 2025); Elementary OSS described as "a free dbt package with anomaly tests and a CLI report"** — Elementary blog (vendor) https://www.elementary-data.com/post/looking-for-a-metaplane-alternative (2026); toolsfordata comparison (2026) https://toolsfordata.com/compare/elementary-oss-vs-metaplane

**F21. Survey baseline for the pain observability sells into: 40% of time on data quality; 61 incidents/month; 793 hours/month.**
"Data professionals are spending a whopping 40% of their time evaluating or checking data quality… The average organization experiences about 61 data-related incidents per month, each of which takes an average of 13 hours to identify and resolve… about 793 hours per month, per company." — Monte Carlo × Wakefield Research survey, 2022 (vendor survey, labeled). https://montecarlo.ai/blog-2022-data-quality-survey / https://www.montecarlodata.com/blog-2022-data-quality-survey/

**F22. Soda's own survey: 61% of data engineers spend ≥half their time on data issues.**
"61% of Data Engineers are spending half or more of their time handling data issues… just 12% of engineers have managed to keep the handling of data issues below 20% of their time… two-thirds of data engineers believe poor source data is the root cause." — Soda survey (≈100 data engineers), Jun 2023 (vendor survey, labeled). https://www.hpcwire.com/bigdatawire/this-just-in/majority-of-data-engineers-spending-more-than-half-their-time-handling-data-issues-soda-reveals/

**F23. dbt Labs 2024: poor data quality is the top challenge and getting worse.**
"Poor data quality is the most prevalent problem today… 57% of respondents now highlight it as one of their chief obstacles in preparing data for analysis, up from 41%." — dbt Labs, 2024 State of Analytics Engineering (vendor survey, labeled; n=456). https://www.getdbt.com/resources/reports/state-of-analytics-engineering-2024

### C. Orchestration pain (Airflow love/hate, Prefect/Dagster/Kestra/Mage, 3am debugging)

**F24. "Airflow is overkill" is a decade-long thread, from 2017 HN to 2022 essays.**
HN 2017 (sidlls): "Airflow and Luigi are overkill unless you have a certain level of complexity in your system… They both ended up getting in the way more than they helped and introduced developer overhead that wasn't justifiable." https://news.ycombinator.com/item?id=13761071. Prefect founder's essay "Airflow Is Overkill" (Oct 2019): https://medium.com/@dylan.sather/airflow-is-overkill-8c7239664cc5. "The Unbundling of Airflow" (fal.ai, Feb 2022): https://blog.fal.ai/the-unbundling-of-airflow-2/

**F25. Airflow's structural sins, as recited by its users in 2024: dependency hell and the wrong abstractions.**
"to take advantage of Airflow's core features (XComs, task mapping, etc) your biz logic/tasks must be in the same venv, which is not sustainable as teams grow… Why should biz logic that just needs to run Spark and interact with S3 now need to run a web server?" Also quotes Bluecore's "We're all using Airflow wrong," Lyft's Flyte comparison, and Dagster's critique: "Airflow lacks proper library isolation… There is no way to separate DAGs to development, staging, and production out of the box… nigh-impossible to run it locally or as part of CI." — HN comment by annexrichmond, Aug 2024. https://news.ycombinator.com/item?id=41224316 (hn)

**F26. Even Airflow's fans admit the operational tax; a founder offered a podcast for "orchestration horror stories."**
"That sort of feedback is so consistent that I'm half tempted to start a podcast for 'orchestration horror stories'… For the straightforward use cases, where you need to run tasks A → G daily, with a bit of branching logic, Airflow is overkill." — blakeburch (Shipyard CEO), HN on Shopify's Airflow-at-scale post, May 2022. https://news.ycombinator.com/item?id=31480320 (hn)

**F27. Airflow stagnated, nearly died, then revived with 2.0 (2020) and 3.0 (2025).**
"What was once a thriving project had stalled, however, with flat downloads and a lack of version updates. Leadership was divided… 'now we're averaging somewhere between 35 to 40 million downloads a month.'" — IEEE Spectrum, "Apache Airflow: From Stagnation to Millions of Downloads — Airbnb's Dying Software Gets a Second Life," Jun 17, 2025. https://spectrum.ieee.org/apache-airflow-3-programmatic-workflows (report)

**F28. Migration case: Discord chose Dagster+dbt (2024), citing declarative automation, UI, K8s, local-dev.**
"Ultimately, our team landed on a combination of Dagster and dbt." Caveat they hit: "dbt did not support parallelism well." — Discord Engineering, Jul 12, 2024. https://discord.com/blog/how-discord-uses-open-source-tools-for-scalable-data-orchestration-transformation (blog)

**F29. Migration case (vendor): Endpoint claims 73% cost cut moving Airflow→Prefect.**
"'Airflow's interface wasn't as user-friendly as we expected…' Switching from Airflow to Prefect resulted in a 73.78% reduction in invoice costs alone." — Prefect customer story (vendor, labeled), Nov 2024. https://www.prefect.io/blog/modern-orchestration-endpoint-s-evolution-from-airflow-to-prefect

**F30. Migration is not free: Dagster's Airflow-compat layer discards state.**
"The main reason why this is not working at the moment is because the Airflow state is thrown away after each run." — Alexandre Guitton's migration notes, Feb 2023. https://medium.com/@alexandreguitton_12701/notes-dagster-airflow-migration-95a66cee4636 (blog)

**F31. Newer orchestrators inherit new bugs: Mage's "silent success" is the scariest failure mode documented.**
"Mage caches each block's output… When my transform wrote about 60% of its data and crashed, the retry read the cached partial file, treated it as complete, and passed it downstream… Green boxes everywhere… the riskiest tool in this test for partial failures, because the failure looks exactly like success." Plus open GitHub issues: scheduler stuck (Dec 2024, recurred Mar 2025), backfill retry config not applying. — "I Broke 7 Orchestrators," DataExpert Medium, Oct 2026; mage-ai issue #5621 (Dec 2024). https://dataexpert.medium.com/i-broke-7-orchestrators-to-find-the-best-1-for-2026-ccd0f4f6b5a1 ; https://github.com/mage-ai/mage-ai/issues/5621

**F32. Kestra: loved for YAML readability, dinged for OSS/Enterprise gating and resource appetite.**
"The gap between [OSS and Enterprise] in terms of limitations is huge — which has stirred up some real frustration in the community, like the SSO limitation or having secrets management restricted from the UI." — Diego Domínguez, Jun 2026. https://diegodominguez.dev/writing/03-kestra-orquestation. Idle-memory complaints: kestra issue #15712 (Apr 2026). https://github.com/kestra-io/kestra/issues/15712

**F33. The 3am debugging war story is the genre-defining pain: no context, no runbook, silent partial loads.**
"It was 2:47am when my phone went off for a pipeline I'd never seen before. The engineer who built it had left 6 months earlier. No runbooks, no architecture diagrams." And the money quote: "A pipeline that completes 'successfully' while silently dropping 40% of its records because a schema change caused a type coercion? … The job log says 'success.' The data says otherwise." — DataExpert Medium, "How to Debug a Pipeline at 3am with 0 Context," Sep 2026. https://dataexpert.medium.com/how-to-debug-a-pipeline-at-3am-with-0-context-cbef079b4372 (blog; its "53% of engineering capacity" and "$1.4M/incident" figures are blog-cited — treat the blog itself as the source, underlying studies unverified)

**F34. "Nothing failed at 3am" is the worse failure class: green runs, quietly wrong data.**
"A supplier adds a column to their nightly export on a Tuesday. Your loader ignores columns it doesn't recognise, so nothing errors and nothing gets logged… Nobody was woken at 3am, because nothing failed. That is the part worth fixing… a job can complete having loaded 4 rows instead of 40,000." — Ikonnect Services, Jun 2026. https://www.ikonnectservice.com/blog/data-pipelines-that-dont-break (blog). Same pattern at scale: a Spark job "silently dropped 40% of records for 6 months. Nobody noticed… Finance used those numbers in board decks." — DataExpert "5 Postmortems," Sep 2026. https://dataexpert.medium.com/5-postmortems-that-made-me-a-staff-level-data-engineer-0fa59159246e

**F35. Canonical silent-data-error incident: Uber underpaid NYC drivers ~$45M for 2.5 years.**
Uber "mistakenly" computed its commission on the pre-tax fare instead of post-tax, from Nov 2014 until discovered during a receipts overhaul in 2017; refunds averaged ~$900/driver across ~50,000 drivers. — The Verge / CNBC / Reuters, May 23, 2017. https://www.theverge.com/2017/5/23/15681422/uber-underpaid-nyc-drivers-accounting-commission-error (report)

**F36. One zero-rows anecdote explains the entire testing gap.**
"My 4-hour pipeline ran 'successfully' and produced zero rows instead of 1 million. That was the day I learned to test inputs, not just outputs… most teams I talk to only do row counts at best." — u/Mountain-Crow-5345, r/dataengineering, 2026. https://www.reddit.com/r/dataengineering/comments/1rgki1m/what_is_actually_stopping_teams_from_writing_more (reddit)

### D. Why data engineers don't test (the meta-finding)

**F37. The most systematic community study: 849 comments; "nobody gives them the time" and "the data changes faster than the tests."**
"We read 849 comments across 18 community threads on Reddit, Hacker News, Stack Overflow, and the dbt Community Forum. The #1 reason data engineers don't test: nobody gives them the time. The #2 reason: the data changes faster than the tests can keep up." Ranked: (1) no time/budget (40 mentions), (2) schema/data change constantly (20), (3) field immature (15), (4) data inherently hard to test (12), (5) tooling painful (11). — DataKitchen, "We Just Eyeball Row Counts and Pray," Mar 16, 2026. https://datakitchen.io/blog/we-just-eyeball-row-counts-and-pray (report/vendor analysis of independent threads)

**F38. The perverse-incentive quotes that thread readers themselves supplied.**
"It can be more advantageous for engineers to deliver incomplete solutions, as they are often the only ones who can fix the resulting technical debt and are paid more for doing so." — summarized from r/dataengineering in PotokDes's "Why data engineers don't test: according to Reddit," Jun 2025. https://www.reddit.com/r/dataengineering/comments/1lioeql/why_data_engineers_dont_test_according_to_reddit/ (reddit). Companion: "Catching the error makes it your problem" — DataKitchen's "We Got Roasted," Mar 2026. https://datakitchen.io/blog/we-got-roasted-on-reddit-for-asking-why-data-engineers-dont-test

**F39. The operational playbook, not the test, is the hard part.**
"Writing tests isn't the hard part. It's deciding the operational playbook for each of the tests that gets tricky. Great, so you have 100 tests. Do you stop the pipeline if any of those fail? No? Ok, then which ones should stop the pipeline? … Are you reading the report that is sent for every pipeline run?" — u/lzwzli, r/dataengineering, 2026 (same thread as F36). (reddit)

**F40. HN's framing of why data testing differs from SWE testing.**
"Imagine if you wanted to test the inputs and outputs of a function you had to stand up an entire infra stack, run the full application, push significant data into it, then run your test." — HN user azirale, quoted in DataKitchen's study (op. cit. F37). https://datakitchen.io/blog/we-just-eyeball-row-counts-and-pray (hn quote via report)

### E. Notebooks → production gap

**F41. The reproducibility numbers: only ~4% of GitHub notebooks reproduce their published results.**
"We were only able to execute 24.11% of the notebooks that we attempted to run without exceptions, and only 4.03% produced the same results." (1.4M notebooks in 264k repos.) — Pimentel et al., "A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks" (MSR 2019; extended in Nature Scientific Reports as "Understanding and improving the quality and reproducibility of Jupyter notebooks"). https://leomurta.github.io/papers/pimentel2019a.pdf ; https://pmc.ncbi.nlm.nih.gov/articles/PMC8106381 (paper)

**F42. Biomedical notebooks: of 10,388 rerun from published papers, only 1,203 ran without errors (~11.6%).**
"Of these, 1,203 notebooks ran through without any errors, including 879 that produced results identical…" — "Computational reproducibility of Jupyter notebooks from biomedical publications," arXiv, 2023. https://arxiv.org/html/2308.07333v1 (paper)

**F43. The canonical anti-notebook position.**
"Data science ideas do need to move out of notebooks and into production, but trying to deploy that notebook as a code artifact breaks a multitude of good software practices." — Martin Fowler, "Don't put data science notebooks into production," Nov 18, 2020. https://martinfowler.com/articles/productize-data-sci-notebooks.html (blog)

**F44. The notebook-pain paper the industry cites.**
"Notebooks shine when performing quick, interactive, exploratory analysis, but these features also encourage sloppy coding practices that make it difficult to transition notebooks to production… Neither option [running the notebook in production or extracting code] is particularly pleasant." — Rule et al., CHI 2020, "What's Wrong with Computational Notebooks? Pain Points, Needs, and Design Opportunities." https://web.engr.oregonstate.edu/~sarmaa/wp-content/uploads/2020/08/3313831.3376729.pdf (paper)

**F45. Practitioner voices on notebooks in production (MLOps Community thread).**
"trying to maintain a large codebase based on notebooks can be a nightmare" — no versioning, state-dependent execution, no unit tests, no CI/CD, no dependency management, copy-paste reuse (André Bittencourt). Netflix's own pattern: "We do not execute ML models… in production as notebooks… Our ETL pipelines are executed as templatized notebooks… via papermill" (Savin Goyal, Netflix). — MLOps Community "Jupyter Notebooks In Production?", 2020–21. https://home.mlops.community/public/blogs/jupyter-notebooks-in-production (blog/forum)

**F46. The debate is permanent; tooling keeps trying to close the gap.**
"Putting notebooks and production in the same sentence is a sure way to trigger a heated online debate." — Ploomber, "Why (and how) to put notebooks in production," Jul 2021. https://ploomber.io/posts/nbs-production. 2026 verdict of one consultancy radar: monolithic notebook pipelines = "untestable, unschedulable assets with hidden state" — hold; keep notebooks for exploration; "run it through Papermill or Dagstermill as one explicit step." https://rubinlake.com/en/technology-radar/ai-and-data-engineering/monolithic-jupyter-pipelines (blog)

### F. Data versioning & lakehouse storage

**F47. DVC: works until it doesn't — performance collapses at scale.**
"I had a lot of problems when using it with a dataset of many jpg files. The indexing for every `dvc status` took many minutes to check every file. Caching did not work. Sadly I had to let go of it." (notrealyme123, Oct 2024) "Yes, its performance is rather poor and there can be a lot of headaches with caching" (woodson). Earlier: "DVC has had the following problems… It gets super slow (waiting minutes) when there are a few thousand files tracked." (2022). — HN threads Oct 2024: https://news.ycombinator.com/item?id=41888937 ; 2022: https://news.ycombinator.com/item?id=33056235 (hn)

**F48. Why lake version control exists: "the data changed under me."**
"MLflow knows that you trained on a dataset. It doesn't know which version of that dataset. If the underlying data has changed… there's no way to get back to the exact state of the data at training time. The experiment record points to a location, not a snapshot… teams tell us this kind of data archaeology can consume five to ten hours a week of their ML practitioners' time." — lakeFS blog (vendor, labeled), Feb 2026. https://lakefs.io/blog/computer-vision-healthcare-data-version-control/ (vendor)

**F49. Delta Lake was born from data corruption — half of Databricks' early support escalations.**
"Anecdotally, in the first few years of Databricks' cloud service (2014–2016), around half the support escalations we received were due to data corruption, consistency or performance issues due to cloud storage strategies." — Delta Lake paper (Armbrust et al.), VLDB 2020. https://www.vldb.org/pvldb/vol13/p3411-armbrust.pdf (paper)

**F50. The lakehouse timeline exists because the first-generation data lake failed.**
Periodization: Genesis 2010–14 (Dixon's data lake, Hadoop-centric) → Disillusionment 2015–18 ("the data swamp problem came to the fore. Gartner raised its failure-rate estimate to 85%… many organizations abandoned their first-generation projects") → Renaissance 2019–22 (Delta, Iceberg, Hudi mature) → Convergence 2023–25 (lakehouse, Data Mesh; "outcomes nonetheless remained mixed"). Gartner 2017: "Data Lakes will become useless data swamps" (90%). — "What Went Wrong with Data Lakes? A 15-Year Reality Check from the Field," arXiv 2026. https://arxiv.org/html/2606.08266 (paper; Gartner figures cited therein)

### G. Data catalogs & data dictionaries

**F51. The "empty catalog" problem: governance platforms nobody uses.**
"You spend a year implementing a governance platform, and nobody uses it. Collibra has this problem more than any other tool in the space. The implementation is long. The UX requires training… So the governance team populates it, the analysts ignore it, and within 18 months you have stale metadata and a $200k/year invoice." — fastero.com comparison blog, 2026. https://fastero.com/blog/collibra-vs-atlan-enterprise-data-governance-compared (blog)

**F52. Collibra user reviews: navigation and jargon are adoption killers (2000s-era UX complaints persist).**
"Countless times I hear employees have entered the tool and it has not been intuitive enough for them to find what they want, thus they leave." (Data Management Consultant, G2) "Very often, without any training, nobody in the organization is able to use the tool or understand how metadata is structured there." "The technical lineage views and diagram views are very confusing for users… hard to view the end to end." — G2/PeerSpot reviews 2022–2025. https://www.g2.com/products/collibra/reviews ; http://www.peerspot.com/questions/what-needs-improvement-with-collibra-catalog (user_review)

**F53. OSS catalogs don't escape it either: "why all data catalogs suck?"**
"We have near 60k tables and petabytes of data, and we're still sitting with a self-written minimal solution. we tried openmetadata, secoda, datahub — barely functional and tons of bugs, bad ui/ux. atlan straight away said 'fuck you small boy' in the intro email because we're not a thousand people company. am i the only one who feels that something is wrong with this product category?" — u/Few_Noise2632, r/dataengineering, 2026. https://www.reddit.com/r/dataengineering/comments/1p1jxkz/why_all_data_catalogs_suck (reddit)

**F54. DataHub/OpenMetadata adoption friction: heavyweight setups.**
"Datahub is a more complete tool but it might be overkill in certain situations, it is also not so straightforward to set up and maintain." — r/dataengineering catalog thread, 2023. https://www.reddit.com/r/dataengineering/comments/17wj6dc/data_catalog_tool_reviews_needed/. Even sympathetic reviewers limit claims: "Even fewer [integrations] are supported and many who are, only have table level lineage, and not column lineage." (Gnaskefar, same thread). Alation gets the same treatment elsewhere: "stay away from Alation… counting the days to skip renewing the contract." — u/arroadie, 2025. https://www.reddit.com/r/dataengineering/comments/1km4928/how_much_are_you_paying_for_your_data_catalog (reddit)

**F55. Data dictionaries specifically: high-maintenance, low-trust artifacts.**
"In practice data dictionaries and data catalogs end up being a large maintenance burden for little actual value, and tend to very quickly become out of date… once the documentation starts slipping (as it inevitably will) the consumers… will begin to lose trust in it." — Locally Optimistic, "You Probably Don't Need a Data Dictionary," Jun 2019. https://locallyoptimistic.com/post/data_dictionaries (blog). The drift loop, restated 2026: "Docs get out of sync → People stop trusting them → They stop using them → No one maintains them → They become even more outdated." — https://datadef.io/guides/en/keeping-data-documentation-in-sync (blog)

**F56. Keeping the dictionary in sync is mechanical — and nobody does it.**
Drift-check pattern: a FULL OUTER JOIN of dictionary vs `information_schema.columns` yields "undocumented: live column missing from dictionary" and "stale: dictionary row for a dropped column" — runnable as a scheduled test, i.e., the check exists but is rarely wired up because the dictionary "lives in a spreadsheet or wiki [as] a hand-written copy of something the warehouse already publishes." — Datadef guide, Aug 2026. https://datadef.io/guides/en/keep-data-dictionary-in-sync-with-schema (blog)

### H. Semantic layers (dbt metrics → MetricFlow/Cube/LookML, 2023–2026)

**F57. dbt deprecated its own first metrics package within ~a year of the semantic-layer push.**
"We feel strongly that the power of a Semantic Layer lies in its ability to serve the organization dynamically… MetricFlow will not support materializing metric queries as static database objects… it has come time for us to bid adieu to our beloved dbt_metrics package." — dbt Developer Blog, 2023 (deprecation at dbt-core v1.6). https://docs.getdbt.com/blog/deprecating-dbt-metrics (vendor)

**F58. Practitioner reception of the dbt Semantic Layer was hostile from the start.**
"I believe that this approach will be problematic… avoid the dbt metrics feature or migrate to dbt cloud. I really don't like the syntax." — r/dataengineering "Thoughts on dbt semantic layer," Oct 2022. https://www.reddit.com/r/dataengineering/comments/y21vbv/thoughts_on_dbt_semantic_layer (reddit). By 2025 a poll asks: "Do you have a semantic layer and if so, how reliable is it? … If you have a semantic layer but the team is just writing ad hoc queries all the time, then it's not really being used." — r/dataengineering, Sep 2025. https://www.reddit.com/r/dataengineering/comments/1ne90j9/poll_do_you_have_a_semantic_layer_and_if_so_how (reddit)

**F59. "The semantic layer is still a mess" — 2023 consolidation did not end the confusion.**
"Enter 2023 and with it, many promises to resolve all that mess… dbt announces the acquisition of Transform and soon thereafter ambitious plans to roll out a 'universal semantic layer' based on MetricFlow… [but] the semantic layer is still a mess." — Valentin Leister, Aug 24, 2023. https://valentinleister.medium.com/the-semantic-layer-is-still-a-mess-b3605de9fbfa (blog)

**F60. The counter-take that defines 2025–26 discourse: maybe you need better modeling, not another layer.**
"You probably don't need a semantic layer if you have strong dbt models. Well-designed data models should already contain enough business context for analysts and AI agents… I'm hearing… smaller teams reach for a standalone semantic layer when what they really need is a good star schema or OBT built properly in dbt." — Olga Berezovsky, LinkedIn, 2026. https://www.linkedin.com/posts/olgaberezovsky_im-once-again-questioning-whether-we-really-activity-7493277108622766080-8R8i (blog/LinkedIn). Architectural framing of the same debate: LookML's weakness "drove the entire semantic-layer debate… metrics defined in LookML are not accessible outside Looker"; warehouse-side semantic layers buy consistency at the cost of velocity: "Every metric change is now an analytics-engineering change." — Product Philosophy, 2026. https://www.productphilosophy.com/articles/warehouse-to-bi-arbitration-patterns (blog)

### I. Data contracts (2023–2026) and what they don't solve

**F61. Data contracts relocate quality problems rather than solve them.**
"Contracts don't solve data quality, they relocate it. Same concepts (completeness, validity, referential integrity), but enforcement moves upstream and becomes a release gate rather than a monitoring afterthought. Useful shift, but a contract with weak rules is just [documentation]." — comment on Tom Baeyens's data-contracts post, LinkedIn, 2026. https://www.linkedin.com/posts/tombaeyens_data-contracts-solve-4-architecture-problems-activity-7473070067052752896-AXZd (blog/LinkedIn)

**F62. The goldilocks problem and the producer-buy-in problem are organizational, not technical.**
"Finding the right balance is tricky. Too lax and the contract won't prevent issues. Too strict and it hinders development agility." And: "getting producer buy-in is the hardest part of any implementation. Software engineers are measured on feature velocity, not downstream data quality." — Monte Carlo's data-contracts explainer (vendor, labeled), 2024–25. https://montecarlo.ai/blog-data-contracts-explained

**F63. YAML-only contracts exclude the people who know what the data means.**
"Most data contract solutions force you to choose between technical rigor (YAML-only systems that exclude business users) and business accessibility (written documents that lack actionable content). This is a false choice that guarantees failure because data contracts aren't just technical agreements; they're business agreements." — OpenMetadata blog, 2025–26 (vendor, labeled). https://blog.open-metadata.org/end-the-2-am-pipeline-fixes-openmetadatas-collaborative-actionable-data-contracts-stop-breaks-df34adb27125

**F64. Coverage is the quiet killer: contracts for a few important datasets leave hundreds unprotected.**
"…have to choose between writing contracts for a few important datasets or leaving hundreds of others without any quality checks." — comment thread on F61's LinkedIn post, 2026. (Same structural critique as F7 for Soda.)

### J. Column-level lineage: hype vs reality

**F65. The "unpopular opinion" that vendors don't want aired: column-level lineage is often not the feature you need.**
"People mean different things when they say 'column-level lineage'… Column-level lineage may or may not be a feature of something you choose to build or buy… For assessing the blast radius of pull requests… it is a helpful tool… [but for runtime failure detection] the answer is no, of course we don't [need it]." — Hugo Lu (Orchestra CEO — vendor bias disclosed), Nov 16, 2024. https://dataopsleadership.substack.com/p/unpopular-opinion-column-level-lineage (blog)

**F66. dbt's own docs cap the feature's meaning: column lineage ignores joins and filters.**
dbt documentation: column-level lineage "reflects the lineage from select statements" and "doesn't reflect other usage like joins and filters" — i.e., the two clauses where money-wrecking logic usually lives. — quoted in precisian.io analysis, Oct 2026: "dbt's column-level lineage shows the columns, but not the filter that changed the result." https://precisian.io/blog/en/posts/data-lineage-marketing-metrics/ (blog, quoting dbt docs)

**F67. OpenLineage's column-level lineage arrived Spark-only and integration-dependent — coverage is the achilles heel.**
"Column-level lineage was added to the Spark integration with the release of OpenLineage 0.9.0… In its current form, column-level lineage in OpenLineage is limited to the Spark integration and not yet visible in the Marquez UI." (2022). By 2026: "the facet exists in the specification, but whether it is populated depends entirely on the integration doing the emitting… Support is per-integration, not guaranteed by the standard." — OpenLineage blog (Sep 2022) https://openlineage.io/blog/column-lineage ; DataTrail analysis (Aug 2026) https://datatrail.ai/blog/openlineage (blog)

### K. What practitioners wish existed (Reddit/HN, 2024–2026)

**F68. Wish: an orchestrator that doesn't require being an orchestration engineer.**
"I'm a data scientist. I hate using airflow, I wish there is something that automate airflow dags for me." — u/Immediate-Dark2020, r/dataengineering, Jun 2024. https://www.reddit.com/r/dataengineering/comments/1d7c9pn/any_tasksaspects_of_data_engineering_you_wish (reddit)

**F69. Wish: documentation that writes itself.**
Asked "any tasks/aspects of data engineering you wish were automated?", top-voted-style answers include "Writing column descriptions" (u/mailed) and data cleaning caveats — with a reality-check reply: "Where do you work such that cleaning data is NOT time consuming, full of edge cases, and extremely dependent on domain knowledge? If it were easy to clean data, don't you think Fivetran and every other drag and drop ETL tool would have solved this already?" — same thread, Jun 2024. (reddit)

**F70. Wish: less fragmented tooling; the stack fatigue thread.**
"Getting lost in so many emerging data tools… you can not stick to one particular tool and be good at, as it is going to be obsolete in a couple of years." — r/dataengineering, Nov 2024. https://www.reddit.com/r/dataengineering/comments/1h1t7ah/getting_lost_in_so_many_emerging_data_tools_what/ ; companion thread "Do you feel data tooling is fragmented?" (Jan 2025). https://www.reddit.com/r/dataengineering/comments/1ic7ti3/do_you_feel_data_tooling_is_fragmented (reddit)

**F71. Wish: end-to-end testing that works without a warehouse of fixtures.**
"We unittest with pytest. We have great expectations. We run some integration tests" — while others disable their inherited suites: "There are some unit tests that previous team did but they are already outdated and obsolete and I disabled some of them TBH… if one of table schemes is changed they fail and you need new test DFs." — u/PrestigiousAnt3766, u/NaturalBornLucker, "Testing in DE feels decades behind traditional SWE," Mar 2026. https://www.reddit.com/r/dataengineering/comments/1rti3za/testing_in_de_feels_decades_behind_traditional/ (reddit)

**F72. The grassroots open question for 2025+ from the field.**
"I want to survey this subreddit to understand the top pain-points… In your experiences, in 2025, what is still broken to do your job well?" — u/Far-Smell8292, "Survey of Data Eng Landscape 2025." https://www.reddit.com/r/dataengineering/comments/1iw3yj2/survey_of_data_eng_landscape_2025 (reddit)

---

## 3. Ranked pain points (by evidence weight)

1. **Tests/monitors check structure, not semantics — "green but wrong" is the dominant failure mode.** (F9, F17, F34, F35) The costliest errors (Uber's $45M; the 6-week NULL propagation; the 40%-silently-dropped Spark job) pass every generic check. Practitioners explicitly say business-rule/domain validation is what tools don't do.
2. **The time tax: 40–61% of data-engineer time goes to firefighting data issues, and testing loses to delivery.** (F21, F22, F37, F38) "Nobody will pay for it / no time" is the #1 reason tests don't get written (40 of 849 coded mentions); the second is that data/schema changes faster than tests.
3. **Test/noise lifecycle failure: suites rot, alerts get muted, one team cut tests 80% to make them useful.** (F11, F12, F18, F39) Unactionable failures clog pipelines; anomaly bounds expand and bury signal; nobody designs the failure playbook ("which test stops the pipeline?").
4. **Framework complexity & churn: GE's config sprawl → 1.0 rewrite broke users → OSS neglected for cloud → donated away.** (F1–F5) Years of "configuration nightmare" complaints, an own-goal admission (19-param checkpoints), a migration-hostile v1.0, and 2026 stewardship change. Soda is easier but hand-authoring can't scale (F7).
5. **Orchestration is a lose-lose default: Airflow is simultaneously overkill and underbuilt.** (F24–F27, F31, F32) Dependency-hell/XCom coupling vs. "overkill" for simple DAGs; replacements (Mage, Kestra, Dagster) carry migration taxes and their own silent-failure bugs — Mage cached a partial file and called it success.
6. **Observability ROI: expensive, false-positive-prone, and blind outside the warehouse/dbt boundary.** (F15–F20) "$50k or more," "mostly false positives," dbt-only or warehouse-only coverage; category consolidation (Datadog/Metaplane) signals unmet differentiation.
7. **Notebooks can't be pipelines: 4% reproduce; the production gap is a permanent tax.** (F41–F46) 76% of GitHub notebooks error on rerun; only ~4% reproduce; biomedical-paper notebooks fare no better (~12% rerun clean); everyone from Netflix to Martin Fowler has had to invent bridging tooling (papermill, Ploomber, Jupytext).
8. **Catalogs/dictionaries don't survive contact with scale or time.** (F51–F56) 60k-table org gives up on every vendor; Collibra's navigation/jargon wall; the dictionary is a stale copy of what the warehouse already knows — and the drift check is trivially automatable but rarely done.
9. **Semantic layers: consolidation churn (dbt_metrics deprecated within a year) and a credibility problem.** (F57–F60) "Still a mess" in 2023; by 2026 the contrarian take ("well-modeled dbt may suffice") is mainstream.
10. **Versioning & lineage are hyped past their mechanics: DVC crawls at thousands of files; column-level lineage misses joins/filters and depends on per-integration emission.** (F47, F65–F67, F48–F50)

---

## 4. Implications for our platform (max 8)

1. **Ship semantic/domain-aware checks as the headline, not structure checks.** The single most repeated gap across GE/Soda/dbt/observability complaints is "tests validate shape, not meaning" — our 7-industry domain-aware harness + /verify targets exactly the failure class that produced Uber's $45M and the 6-week silent NULLs. Make "green but wrong" the enemy in all positioning (F9, F17, F34, F35).
2. **Zero-boilerplate validation at the boundary — and a generated failure playbook per check.** The 19-param config days are over for users; emit every check as reviewable code with a recommended action ("stop pipeline / quarantine / warn + who owns it"), because the #1 unstated pain after writing tests is deciding what a failure should do (F39, F11).
3. **Attack the "no time to test" economics: auto-generate the boring checks from profiles, let humans review only domain rules.** Time is the #1 barrier (40 mentions); auto-generated structural checks (row counts vs weekday baselines, PK uniqueness, null-on-join-keys at each hop — the "validate at the door" list) remove the excuse while keeping human-in-the-loop for semantics (F36, F37, F69).
4. **Treat "job succeeded" ≠ "data is right" as a first-class invariant**: validate inputs AND outputs at every step boundary (partition-level idempotency + row-count/value-range assertions), because partial loads and cached half-writes are the scariest documented failures (Mage's silent success) (F31, F34, F36).
5. **Notebook→production bridge with one-click export**: papermill/Ploomber proved demand; reproducibility stats (4%) are our marketing ammunition. Every action in the UI should emit versioned code + a data snapshot reference (commit/point-in-time path), so any result can be re-derived — the lakeFS "location vs snapshot" gap is unsolved even in MLflow stacks (F41–F48).
6. **Auto-generated, drift-checked data dictionary**: the dictionary as spreadsheet dies (Locally Optimistic); make descriptions live beside the schema, run the dictionary-vs-information_schema FULL OUTER JOIN automatically, and surface description coverage as a freshness metric — nobody does this today and the check is one query (F55, F56).
7. **Be the anti-catalog**: Collibra's $200k empty-catalog story and the 60k-table Reddit rant show metadata-only tools die; our catalog should be earned from observed usage (ingest→prep→verify lineage we generate ourselves), not a separate system humans must feed (F51–F54).
8. **Price and scope against the observability backlash**: avoid quote-gated enterprise pricing and per-table metering ("$50k+", "overkill for the price"); deliver deterministic checks the user can read, not opaque ML anomaly scores that "expand their own bounds" — false-positive fatigue is what practitioners hate most about Monte Carlo/Elementary-class tools (F15–F18).

---

## Appendix: unverified / soft items (explicitly flagged)

- The "53% of engineering capacity goes to maintaining pipelines" and "$1.4M per incident" figures appear in practitioner Medium posts (DataExpert, 2026) citing no verifiable primary study — **unverified as stats**, though directionally consistent with the labeled 40–61% survey range (F21, F22).
- lakeFS's "5–10 hours/week of data archaeology" is a vendor estimate ("teams tell us") — directionally plausible, **unverified**.
- The 30%-fewer-records timezone anecdote ("The ETL Detective," 2025) is a personal war story — single-source anecdote.
- DVC's Oct 2024 HN thread also contains positive voices (ease of first use, meta-file cleanliness); the performance complaints are real but not universal.
- TFDV appears effectively in maintenance mode within the TFX ecosystem (docs last major update 2023; still referenced in 2024–25 comparisons); "abandoned" would be too strong — flagged as an inference, not a documented deprecation.
