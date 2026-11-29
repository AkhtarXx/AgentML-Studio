# DEEP RESEARCH BRIEF — Data Science Tooling Pain Points (2015 → 2026)

## Mission
We are designing a platform where data scientists / AI engineers bring data and do EVERYTHING in one place: ingest (mini data lake + auto data dictionary), domain-aware guided preprocessing (no boilerplate; every action emits reviewable code + lineage), charting/insights, and verified outputs (leakage/compliance gates + /verify). Before building, we need a COMPLETE evidence base of real pain points, studies, expert opinions, and failed/successful products — 2015 to 2026 — so nothing is missed.

## Context (what we already proved, use to sharpen implications)
- Surveys say data prep eats 38–45% of practitioner time (Anaconda) while model training is ~9%.
- We built a domain-aware harness (7 industries) + /verify; our Round-4 real-data tests showed generic tools miss leakage/compliance traps.
- Experts say: full automation of prep is dangerous (silent errors); the winning pattern is no-code UI + generated code + human-in-the-loop (Databricks/Mito pattern).

## Your lane
You own ONE research lane (assigned in your prompt). Go DEEP, not wide. Cover the 2015→2026 arc. Collect: surveys, papers, Reddit/HN/blog quotes (verbatim where possible), product post-mortems, user reviews. EVERY claim needs: source name + URL + year + type. NO hallucinated studies — if you can't verify it exists, mark it "unverified".

## Tactics
- Use websearch extensively; use webfetch for key pages.
- Hacker News: fetch via the Algolia API — https://hn.algolia.com/api/v1/search?query=YOUR+TERMS&tags=story (JSON, works well) and https://hn.algolia.com/api/v1/search_by_date?query=... — grab comment pain points too (tags=comment).
- Reddit: websearch "site:reddit.com r/datascience <topic>" and fetch thread pages; if blocked, use search snippets + archive.org links. Record usernames/anonymized quotes verbatim.
- Vendor claims ≠ evidence: label them. Prefer independent practitioner voices.
- 2015–2026: prefer sources that let you build the TIMELINE (what changed, when, why).

## Deliverables (both, in docs/swarm/research/deep/)
1. `0X_<lane>.md` — human report: timeline, numbered findings (each: claim + quote? + source + URL + year), ranked pain points, "implications for our platform" section (max 8 bullets).
2. `0X_<lane>.json` — machine-readable:
{
  "lane": "...", "agent": "...",
  "findings": [
    {"id": 1, "year": 2021, "type": "survey|reddit|hn|paper|blog|vendor|report|user_review",
     "claim": "...", "quote": "...", "source": "...", "url": "...",
     "pain_points": ["..."], "implication_for_platform": "..."}
  ],
  "top_pain_points": [{"pain": "...", "evidence": "...", "urls": ["..."]}],
  "timeline": [{"year": 2015, "event": "..."}],
  "summary": "..."
}

## Rules
- Every claim carries a URL. Verbatim quotes in quote field with attribution.
- Honesty over volume: 40 verified findings > 200 fuzzy ones. Mark unverifiable things explicitly.
- Final message: executive summary (≤12 lines) + top 10 pain points ranked + count of findings collected.
