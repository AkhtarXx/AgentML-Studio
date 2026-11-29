# Round 7 deep research — shared brief (read this first)

Date of collection: 2026-11-26. Window: **2015 → 2026** (weight 2023-2026 heavily; keep older landmark sources).

## What the project is
`agentml` = a "Domain Harness & Playbook Compiler" for AI data-analysis agents. Given a table, it routes to one of
7 industries (banking, accounting, timeseries, ecommerce, healthcare, supply_chain, hr) and returns: what is critical,
what to drop (leakage/PHI), analysis angles, machine-checkable quality gates, computed stats (WoE/IV, PSI, Benford,
SRM, Fisher DIR, ADF/KPSS, BG/NBD, HIPAA Safe Harbor...), and a verifiable agent-report contract (`/verify`).
`studio/` = mini data lake + guarded preprocessing actions + charts + MCP server.
Goal of this research: find **real pain points, failure modes, studies and expert/practitioner views** that tell us what
to build, fix or drop next.

## Already covered (do NOT repeat; go beyond it)
`docs/swarm/research/deep/00_MASTER_SYNTHESIS.md` and lanes 01-08 there, plus `docs/swarm/research/*_best_practices.md`.
Skim the synthesis first (2 minutes), then spend your effort on net-new sources, newer dates (2025-2026), and
contradicting evidence. If you re-find a known source, only keep it if you add a new angle.

## How to research
- Use WebSearch / WebFetch (deferred tools: load with ToolSearch `select:WebSearch,WebFetch` first).
- If search is weak, use public APIs from Bash/curl: HN Algolia (`hn.algolia.com/api/v1/search?query=...`),
  Reddit archive `arctic-shift.photon-reddit.com/api/posts/search` and `/api/comments/search`, arXiv API,
  Semantic Scholar API, OpenAlex, GitHub issues search. Real practitioner voices matter most.
- Read the actual page before citing it. **Never invent a source, quote, number or URL.** If you could not open
  it, mark `UNVERIFIED`. Prefer primary sources over blog summaries.
- Find disagreement too: people who say the problem is overblown, studies that failed to replicate.

## Output (strict)
Write ONE markdown file to the path given in your lane prompt (create the folder with `mkdir -p` if needed; never
touch other agents' files, never edit project code). Structure:

```
# <lane title>
Collected: 2026-11-26 · Agent: <lane id> · Sources opened: N · Searches run: N
## Top takeaways (max 10 bullets, ranked by impact on our project)
## Findings
### F1 — <one-line claim>
- Year / type: (paper | survey | reddit | hn | blog | regulator | incident | product-review | talk)
- Source: <title, author/subreddit, URL>   Verified: yes|partial|UNVERIFIED
- Evidence: <paraphrase of what it says + numbers; quote at most 25 words verbatim, in quotation marks>
- Pain point / failure mode:
- Implication for our harness: <concrete: new gate | new finding | fix | drop | doc claim to soften | no action>
### F2 ...
## Contradictions & caveats
## Gaps vs our project (what we do NOT do yet that people clearly need; what we do that nobody asked for)
## Not found / could not verify
```
Aim for 25-60 findings (quality over padding; every finding needs a real source). Be specific: numbers, dataset
names, tool names, dates, thread scores.

## Final message to the lead (max 250 words)
File path, count of findings, the 5 strongest insights, anything that contradicts the README's claims.
