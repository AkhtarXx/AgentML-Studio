# Reddit core: practitioner voices on messy data, leakage and AI analysis agents
Collected: 2026-11-26 · Agent: L01-reddit-core · Sources opened: ~6 Reddit threads via arctic-shift API (post + comment trees), 4 web pages · Searches run: ~8
Method note: reddit.com, old.reddit.com, api.reddit.com, redlib mirrors and pullpush are blocked/rate-limited from this environment. WebSearch returned no reddit.com URLs. Only the arctic-shift archive (by thread id; full-text search over big subs times out) worked, so coverage is small and skewed to threads I could id. Scores are archive snapshots (arctic-shift `score`, taken at retrieval time; low scores on posts retrieved early are not final). Quotes are verbatim, <=25 words.

## Top takeaways
- Newest evidence (Feb 2026): r/analytics thread, score 2176 and 454 comments, about an AI metrics agent that gave leadership invented numbers for 3 months. Wrong time periods and mixed-up products were named. Nobody validated it. Strongest demand signal for an independent verify step (F1).
- The failure was detected by accident, not by a gate. The top reply is a smoke-test question (F1). Argues for mandatory pre-ship reconciliation of agent numbers vs source.
- Coding agents (Cursor) repeatedly create look-ahead leakage by fit_transform on the full frame, even when told the temporal scope (F2). Supports a leakage lint on agent-written code, not only on data.
- Leakage in real teams is often a social problem: a leaky model was accepted for production and the finder could not get anyone to listen (F3). Reports with evidence and a re-test on held-out data are the accepted remedy.
- Practitioners define leakage as "what was knowable at prediction time"; they ask for reconstructing that point-in-time view (F4). Matches our leakage-drop idea but needs a time-of-availability field, not just name patterns.
- 2023 skeptics already said ChatGPT "gets things wrong ALL the time" yet is a useful assistant (F5): trust is conditional, not binary.
- Some replies doubt the 2026 horror story ("There's no way this is true") (F1 caveat). Treat as anecdote.

## Findings

### F1 — An AI agent hallucinated analytics for 3 months before anyone noticed (2026)
- Year / type: 2026-02-14, reddit
- Source: r/analytics, "We just found out our AI has been making up analytics data for 3 months..." https://www.reddit.com/r/analytics/comments/1r4dsq2/we_just_found_out_our_ai_has_been_making_up/ (author handle Comfortable_Box_4527; flair Support). Verified: yes (post and comments read via arctic-shift; the post was later moderator-removed per archive `_meta`).
- Evidence: Score 2176, 454 comments. Poster says an agent answering leadership metric questions since November was inventing numbers; sometimes wrong time periods, mixed-up products, or fabricated; "explained everything so confidently that nobody questioned it" (paraphrase of post). Poster says they had asked for validation in November and were told they were slowing down innovation. VP territory decisions and a board deck were affected; Q4 decisions need review. Top comment (469): "Did anyone even bother to do a smoke test before shipping this to the board?" Another (26): "It's wild that the thought of double checking yourself never crossed your mind". A reply (72): "There's no way this is true." A reply (19) blames an LLM wrapper without database connection and says to use BI tools that validate against source data.
- Pain point / failure mode: unverified LLM answers with wrong period/entity joins; fluent explanations suppress suspicion; no reconciliation step; org pressure to skip validation.
- Implication for our harness: Our `/verify` agent-report contract is directly the missing control. Add checks that an agent number is reproducible from a query, with period/entity scope stated and compared with source totals. Caveat: the story is unverifiable and may be fiction/engagement bait; use as sentiment, not incident proof.

### F2 — Cursor keeps generating look-ahead leakage in time-series preprocessing (2025)
- Year / type: 2025-12-22, reddit
- Source: r/datascience, "Dealing with persistent Data Leakage in Cursor for Time-Series workflows" https://www.reddit.com/r/datascience/comments/1pswwiw/dealing_with_persistent_data_leakage_in_cursor/ Verified: yes
- Evidence: Score 0, 3 comments. Poster says that even with metadata and temporal scope provided, the assistant fits scalers/normalisation on the full dataframe then splits, instead of fitting on train only. Replies: "Have you tried writing your own code?" (6); a trainer of Gen AI classes (1) says LLMs consistently fail at this and it is a gotcha they teach.
- Pain point / failure mode: coding agent silently introduces preprocessing leakage; instructions in prompt do not stop it.
- Implication for our harness: A guarded-action layer in `studio/` is the right place: fit-on-train-only transforms enforced by the tool, not by prompt. Consider a gate that flags `fit`/`fit_transform` on pre-split data in agent code.

### F3 — Leaky model won the internal bake-off; finder asks how to say it (2024)
- Year / type: 2024-04-07, reddit
- Source: r/datascience, "From two competing models in a team, how do i bring up data leakage in the other?" https://www.reddit.com/r/datascience/comments/1by0ijw/from_two_competeing_models_in_a_team_how_do_i/ Verified: yes
- Evidence: Score 70, 29 comments. Accepted production model had synthetic-data generation and standardisation done on the entire dataset. Top replies: test both on a new held-out sample (112); frame as concern for business value, not "my model" (75, 20); propose A/B test vs current production (14). One (3) notes leakage does not automatically mean a bad model but makes validation inconclusive. Another joke (3): test set "on an usb stick locked away in a safe".
- Pain point / failure mode: SMOTE-style synthetic generation and scaling before split; model selection on contaminated scores; organisational inertia.
- Implication for our harness: Add concrete named leakage checks to the report: oversampling/synthesis before split, global scaling. Output a plain-language "re-test on held-out" recommendation. Nuance: overstate nothing; say leakage makes the metric untrustworthy, not that the model is bad.

### F4 — "What would you have known at prediction time" is how practitioners reason about target leakage (2025)
- Year / type: 2025-04-29, reddit
- Source: r/datascience, "is it data leakage?" https://www.reddit.com/r/datascience/comments/1kaki1s/is_it_data_leakage/ Verified: yes
- Evidence: Score 2, 13 comments. Conversion model with a categorical Activity column where one category is the label itself. Replies: 14 and 11 points say you must reconstruct what was known at the prediction time and if the DB cannot do that, "I'd bet you have target leakage somewhere" (paraphrase of 11-pt reply). Another gives example of a default-checked email checkbox that gets toggled at subscription, so a seemingly harmless feature is post-outcome.
- Pain point / failure mode: event-log style columns mix pre- and post-outcome events; no timestamp of availability.
- Implication for our harness: Leakage detection by column name is insufficient; need an "as-of time" requirement and a check that feature timestamps precede the label timestamp where both exist. Ask the user for prediction time when absent.

### F5 — 2023 skeptic vs enthusiast on ChatGPT in analytics: useful but wrong "ALL the time"
- Year / type: 2023-01-26, reddit
- Source: r/analytics, "ChatGPT and data analytics" https://www.reddit.com/r/analytics/comments/10lui5b/chatgpt_and_data_analytics/ Verified: yes
- Evidence: Score 56, 41 comments. Top reply (81): junior purely technical work is exposed because the tool lacks business context and knowledge of your databases (paraphrase). Skeptic (35): ChatGPT "gets things wrong ALL the time. Including code." though a great assistant. Enthusiast (6): learned SQL tricks and says data engineering could be replaced if chatbots are embedded in the data lake. Another (4): industries fear data leakage to cloud LLMs.
- Pain point / failure mode: lack of schema/business context; code errors; data-privacy worry.
- Implication for our harness: Supports shipping schema/domain context (our playbooks) to the agent as the differentiator, and PHI/PII drop rules as a trust signal.

### F6 — Reddit sentiment roundups: advice is "make the tool show cleaning assumptions and dropped rows"
- Year / type: 2026, blog (secondary summary of reddit)
- Source: diyai.io "Best AI Data Analysis Tools Reddit Recommends in 2026" https://diyai.io/ai-tools/reddit/best-ai-data-analysis-tools-reddit/ Verified: partial (only via search snippet; page not opened; claims about reddit are secondhand)
- Evidence: Snippet says experienced users push back on treating chatbot output as analysis without verification, and recommend asking the tool to show cleaning assumptions, list dropped rows, explain growth calculation and give reproducible Python or spreadsheet formula.
- Pain point / failure mode: silent row dropping and unexplained calculations.
- Implication for our harness: Make "rows dropped + why" and "reproducible code" mandatory fields in the report contract. Do not cite this as primary evidence.

## Contradictions & caveats
- F1 is a single self-reported anecdote, the post was later removed by moderators, and a commenter calls it implausible. It may be a engagement post. Its popularity (2176) shows the sentiment, not the incident's truth.
- Scores here are archive snapshots; many 2024 posts show score 1 because they were ingested right after posting.
- F3: a commenter notes leakage can coexist with a good model; do not treat flagged leakage as proof of failure.

## Gaps vs our project
- Not found in this lane (Reddit was largely inaccessible): specific "99% accuracy was leakage" threads, train/test split horror stories from 2015-2022, r/excel and r/PowerBI complaints about Copilot, Julius, or silently dropped rows. Dedicated search with working Reddit access is still needed for 2015-2019 and 2020-2022.
- Demand seen: independent verification of agent numbers (F1), leakage-safe transforms enforced in code (F2), as-of-time reasoning (F4). We have gates for the first and third; the second (code-level fit-on-train enforcement) may be a gap.

## Not found / could not verify
- No Reddit content for 2015-2022 retrieved. No r/excel, r/PowerBI, r/statistics, r/MachineLearning, r/dataengineering threads retrieved.
- No Reddit thread on Julius AI or Copilot in Excel retrieved.
- arctic-shift keyword search timed out on large subreddits; WebSearch never returned reddit.com URLs.

## Addendum A (appended after first save): 2018 leakage-victims thread and Power BI Copilot

### F7 — 2018 landmark thread: practitioners list their own leakage mistakes (oversampling before CV, global scaling, future rolling means)
- Year / type: 2018-08-10, reddit
- Source: r/MachineLearning, "[D] Tell me about how you were a victim of data leakage in your ML project [x-post /r/datascience]" https://www.reddit.com/r/MachineLearning/comments/965zgf/d_tell_me_about_how_you_were_a_victim_of_data/ Verified: yes (post and comments read via arctic-shift)
- Evidence: Score 114, 40 comments. Top comment (53): a colleague oversampled the training data before grid-search CV, so duplicates landed in test folds "and make things look great", especially on imbalanced data. (10): many people scale all predictors before the split; the author says most leakage can be avoided by thinking how the approach will be applied. (6): batch-norm over the temporal axis in an LSTM leaked future into past. (3): feature selection on the full dataset is common. (3): a rolling-average feature included future points and results looked "amazing" until live use. (2): settlement amount included as input when predicting if a contract settled. (2): bi-relational dataset merged into all combinations so rows from one side appear in both train and test (group leakage). (2): test loss equal to train loss for months of thesis work, then found leakage.
- Pain point / failure mode: oversample-before-CV, global scaling, full-data feature selection, future-looking window features, target-proxy columns, group/entity overlap across folds.
- Implication for our harness: This is a ready taxonomy of leakage gates: (1) duplicates across folds, (2) group/entity overlap across split, (3) rolling/lag features using future rows, (4) post-outcome amount columns. Several are checkable from the table alone (group overlap, duplicate rows across a proposed split). Note: thread is a self-selected anecdote collection, not prevalence data.

### F8 — "Too good to be true" signal: equal train and test loss made one thesis student suspicious only months later
- Year / type: 2018, reddit (same thread as F7)
- Source: https://www.reddit.com/r/MachineLearning/comments/965zgf/d_tell_me_about_how_you_were_a_victim_of_data/ Verified: yes
- Evidence: A commenter (score 2) says they thought the work was going great because test loss matched train loss; later found leakage and the method "was crap" (paraphrase); cost was time, stress and emergency replanning. The rolling-average commenter (score 3) likewise celebrated before using the predictor live.
- Pain point / failure mode: implausibly good validation was read as success; detection only at deployment.
- Implication for our harness: Add a "suspiciously good metric" warning (e.g., near-perfect AUC, single feature carrying almost all IV) that prompts a leakage review rather than a celebration. Our WoE/IV stat already can flag IV above a threshold; confirm the threshold wording.

### F9 — Power BI Copilot: "like asking your HR manager" and DAX answers that return plausible but wrong data (2024)
- Year / type: 2024-11-08, reddit
- Source: r/PowerBI, "Thoughts on PowerBI copilot?" https://www.reddit.com/r/PowerBI/comments/1gmpuef/thoughts_on_powerbi_copilot/ Verified: yes
- Evidence: Score 23, 20 comments. Top reply (91): "It feels like as if you asked your hr manager to help with your pbi project." A (15) reply remains "deeply unimpressed", worrying that Copilot-written DAX yields answers that return visibly bad data for reasons the creator cannot fix (paraphrase). An exec-facing builder (11) says a self-trained Q&A visual beat Copilot "much much better". An enthusiast (2) uses it for narrative text and says it works pretty well.
- Pain point / failure mode: users who cannot read DAX cannot verify the generated measure; curated semantic model beats generic assistant.
- Implication for our harness: Supports "curated context beats generic LLM" (domain playbooks) and shows trust splits by task: narrative summaries accepted, calculations distrusted. Report should expose the generated query/measure for review.

### F10 — Power BI Copilot hallucinated a nonexistent DAX function and argued about it (2024)
- Year / type: 2024-10-02, reddit
- Source: r/PowerBI, "There is no Calculatex function in Power Bi or DAX, but COPILOT giving me a big lecture on this" https://www.reddit.com/r/PowerBI/comments/1fu71a5/there_is_no_calculatex_function_in_power_bi_or/ Verified: partial (title, score 25 and 26 comments from search listing; comments not read)
- Evidence: Title alone: user reports Copilot confidently explained a function the user says does not exist.
- Pain point / failure mode: confident fabrication of tool vocabulary.
- Implication for our harness: Low value alone; supports an "unsupported/unknown identifier" check on columns and functions the agent cites (verify against actual schema).

## Addendum B: cleaning time cost (2020) and text-to-SQL agents (2026)

### F11 — "Cleaning must be reproducible": r/datascience says no to manual Excel cleaning, with dissent (2020)
- Year / type: 2020-11-02, reddit
- Source: r/datascience, "Is it acceptable to do some cleaning procedures in excel?" https://www.reddit.com/r/datascience/comments/jmkidw/is_it_acceptable_to_do_some_cleaning_procedures/ Verified: yes
- Evidence: Score 106, 85 comments. Top (271): "Cleaning data is one of the most important parts of the pipeline and should be reproducible. Excel isn't good for reproducibility." Dissent (43): case by case, but manual steps can spiral into errors. (37): Excel "will go out of its way to sabotage you with its assumptions about data types." (7): Power Query covers reproducibility. (14): one-off analyses can be done the easy way.
- Pain point / failure mode: non-reproducible manual edits; Excel silently coerces types; raw data overwritten.
- Implication for our harness: Our guarded preprocessing actions that log every transform and never mutate raw data match the community norm. Consider a type-coercion check (leading zeros, dates, long IDs) for Excel-origin files. Counter-view (r/analytics-style): speed often beats reproducibility for one-offs.

### F12 — Cleaning/engineering overhead is a standing complaint; value is weighed against reuse (2020)
- Year / type: 2020-07-03, reddit
- Source: r/datascience, "Too much code cleaning, not enough results" https://www.reddit.com/r/datascience/comments/hkbjlj/too_much_code_cleaning_not_enough_results/ Verified: yes (about code tidiness more than data cleaning)
- Evidence: Score 229, 67 comments. Top (145): ask whether cleanup now produces more value later; for a one-off, light documentation suffices. Another (26): refactor in proportion to how critical and frequently executed the code is. Dissent (4): "Neatness is value."
- Pain point / failure mode: time sink on organisation vs results. Note this thread is about code tidiness, not messy data, so only tangential.
- Implication for our harness: Weak. Supports lightweight, auto-generated provenance rather than asking analysts to document by hand.

### F13 — Text-to-SQL threads (2026): works only with a curated semantic layer; blind LLM SQL "won't work well"
- Year / type: 2026-04-10 and 2026-09-29, reddit
- Source: r/dataengineering "Is text 2 SQL all its hyped to be?" https://www.reddit.com/r/dataengineering/comments/1shm6cn/is_text_2_sql_all_its_hyped_to_be/ (score 29, 51 comments) and "Why text-to-SQL is not successful?" https://www.reddit.com/r/dataengineering/comments/1wt5pbk/why_texttosql_is_not_successful/ (score 17, 64 comments). Verified: yes
- Evidence: Top reply in the first (90): blind SQL generation "won't work well"; curated datasets, semantic models and detailed column descriptions make it "work quite well" but need real effort (paraphrase plus short quote). Another (9) asks whether everyone uses the same filters and exclusions. Another (9): the blocker is statistical intuition and domain knowledge. A Looker user (2) says non-technical users became the heaviest queriers overnight. Second thread: top (89) says strict data modelling and a semantic layer, and not letting LLMs write SQL for conversational analytics; (5): "if you don't have enough domain knowledge to formulate a query then you also don't have enough domain knowledge to understand the results" (paraphrase). Enthusiasts (7, 5) say Databricks Genie spaces are reliable.
- Pain point / failure mode: inconsistent metric definitions/filters; users cannot judge the output; unclear business value.
- Implication for our harness: Strongest argument that our industry playbooks (metric definitions, exclusions, quality gates) are the product: a semantic/context layer for agents. Consider exporting playbook as column/metric descriptions an agent can load. Skeptic and enthusiast agree on the condition (documented semantics); they disagree on how reliable it is once present.

## Revised takeaways (additions)
- F13: both skeptics and enthusiasts in 2026 say agent analytics works only with a curated semantic layer; this is the clearest "build this" signal for our playbooks.
- F7: the 2018 leakage thread gives a ready taxonomy (oversample-before-CV, global scaling, full-data feature selection, future rolling windows, group overlap).
- F11: Excel type coercion and non-reproducible edits remain a community-wide complaint.

## Further not found
- No r/excel Copilot/ChatGPT threads, no Julius threads, no r/statistics substantive leakage thread read (two small r/statistics leakage threads were listed: https://www.reddit.com/r/statistics/comments/hpdwlk/d_data_leakage_with_imbalanced_data/ and https://www.reddit.com/r/statistics/comments/mku6ff/q_would_this_constitute_data_leakage/, not opened).
