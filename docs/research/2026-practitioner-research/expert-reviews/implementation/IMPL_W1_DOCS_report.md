# Wave 1 Docs Batch — Implementation Report
**Agent:** Docs/GTM implementer · **Session:** ses_d9ad150b5ffegqh3fDO6jhUXZj
**Worktree:** `C:\Users\hp\.local\share\opencode\worktree\e8bf76\impl-w1-docs` · **Commit:** `76a8cc0` (3 files, +270/−1). No push, no merge.
**Status:** ✅ COMPLETE

---

## What was written

**1. `docs/METHODOLOGY.md` (NEW, 156 lines — budget ≤250)**
- **§1 Claim-trace table** — the four banned numbers (80% / 87% / 85%-Gartner / 95%-MIT) each with one-line myth-trace and honest replacement, plus two more rows the same discipline demands (50%-debugging → 14% measured; DORA-2025 "30%" unverified → DORA 2024's 39%/24%). Row-by-row citations in an HTML comment block.
- **§2 Verified-numbers appendix** — 9 headline stats, each with source + year + corpus file/finding. House rule stated in-file: *a number without a citation does not appear here.*
- **§3 Anti-hype positioning** — "measured, replayable, hash-verified" defined; Klarna reversal as the cautionary tale, Brex's unlabeled "99.7%" as the anti-pattern, Microsoft's WTI-2026 "evaluation infrastructure" quote as the category, dbt evals as the thesis arriving from the other direction.
- **§4 Honest limitations** — mirrors all 9 published limitations of `benchmark/ablation_report.md` plus the all-surveys-are-self-reported caveat.
- **§5 Sources** table mapping every figure to its corpus file.

**2. `docs/THREAT_MODEL.md` (NEW, 106 lines — budget ≤200)** — the undone half of slate item 0.7 (R7 §5.3 confirmed no threat-model doc existed).
- **§2 Attack classes** (8 rows, each with shipped defense + test/review evidence): prompt injection via data values; CSV formula injection; SSRF incl. DNS-rebinding with the Wave 0 `_pinned_dns` IP pinning; path traversal (junctions/8.3/`..`/symlinks/zip members); PII (HMAC-SHA256 operator-keyed quarantine, pseudonymisation-not-anonymisation); model-secret rejection; model-settable destructive override (`AGENTML_ALLOW_FORCE`, with the 479/960 evidence); answer-smuggling/provenance — with the **honest gap** that the PetFinder hash-shaped-column screen is R4 #4 "IMPLEMENT NEXT", not yet shipped.
- **§3 Execution model**: fixed 30-action catalog / single-SELECT DuckDB (`enable_external_access=false`, pinned `allowed_paths`, `lock_configuration`, 2GB memory + thread caps — verified at `datalake.py:1398-1411`) / one statically-proven egress channel / hash-chained lineage + dependency-stamped fingerprint / 7 tested attack classes enumerated.
- **§4 Honest limits** — all required items present: "detects and masks ≠ immune" with R4's exact safe phrasing ("data cannot become instructions or code; no free-form exec; no egress" — never "injection-proof"); the process-global pin-scope note; pattern caps cut both ways; NOT covered (malicious host, user-supplied model weights, LLM host itself, microservice HTTP plane, operator-is-trusted); LLM-API-is-a-disclosure.

**3. `README.md`** — three touches, nothing else (diff: +6/−1).

## Every number used and its citation

| Number | Citation (corpus file, finding) |
|---|---|
| 80% = 60%+19% shares of n≈80 (Forbes 2016); NYT 2014 "50 to 80" interviews | Report 04 F1, F3, F4 |
| ~40% prep (26–50%); Kaggle 2018 n=15,937: 16.8%+22.9%, DS-role 41.1%/40%; Anaconda 45%→39%→37.75% | Report 04 F7, F9–F11 |
| 87% = no underlying study (uncited 2017 guest post) | Report 12 F8 |
| Gartner 2024 (n=644): 48% reach production, 8-month lag; 54% (2022) | Report 12 F9, F12 |
| 451/Verizon 2025: 46% ended PoC→prod | Report 12 F15 |
| MIT NANDA 2025: 95% zero return; funnel 60→20→5; "directionally accurate" | Report 12 F10 |
| 50% debugging = 2013 vendor survey → 14% (74 min) measured, n=5,971; 35–50% CACM 2017 | Report 17 F1, F2, F6, F26 |
| DORA 2024: 39% little/no, 24% high; DORA-2025 "30%" unverified | Reports 09 F20, 17 F15, F16 |
| SO 2025: 33% trust / 46% distrust / 3% highly; 42→43→33; 66% "almost right"; 45%; n≈49,000 | Reports 09 F13–F14, 17 F12–F14 |
| M5: 7.5% of 5,507 teams (415) beat ES_bu; 92.5% failed — flagged [SNIPPET]-grade | Report 15 F4 |
| 48/48 vs 18.8% (9/48); 0% FPR; 56.2% sensitivity; 8 types × 6 seeds; seeds 20261–66 | `benchmark/ablation_report.md` |
| 57 unique gate ids (55 domain + 2 gen; 56 pre-TS_GATE_09) | IMPL_MLEVAL item 7; R7 B.2 + §5.4; own recount (57 ids / 57 defs) |
| 1,235 tests (1,223 passed, 12 skipped, 0 failed) | R7 §4 (simulated merged tree) |
| 213 datasets / 4,523 assertions / 28 real / 541,909 rows | `benchmark/README.md`, `REAL_DATA_VALIDATION.md` |
| Klarna: 700 FTE (Feb 2024), "lower quality" (May 2025), "went too fast" (Sept 2025) | Report 18 F26 |
| Brex "99.7% GL coded" unlabeled | Report 18 F14 |
| Microsoft WTI 2026 quote; dbt evals quote (Dec 2026) | Report 18 F25, F6 |
| 479/960 injected-delete runs; 30-action catalog; 7 attack classes; 5-package fingerprint | round7 L14 F9; R4 #2; IMPL_LAKE item 4 (verified `datalake.py:157`) |

## README changes

- **(a) Badge**: `Tests-1,180 collected (0 failing)` → `Tests-1,235 collected (0 failing)`, plus a moving-count note in §8 with an HTML-comment citation to R7 §4/§5.2.
- **(b) Positioning line**: one sentence after the platform-promise paragraph — "The platform holds its own claims to the same standard—**measured, replayable, hash-verified**—…" linking both new docs, in README's em-dash voice.
- **(c) Gate-count claim**: **honest none** — grep finds zero gate-count claims in user-facing docs (prior "Fact-check all user-facing docs" commit already removed them). Nothing invented.

## Drift and contradictions found in the corpus (reported, not papered over)

1. **"~90 deterministic gates" pervades the research corpus** (00_MASTER_INDEX, 99_SYNTHESIS, reports 03/05/07/08/09/10/11/12/13, the slate, R6) vs. the verified 56 (Wave 0 commits) / 57 (merged tree). The corpus predates the recount; R7 B.2 documents the correction. Corpus not edited (outside ownership); the new pages use the verified count.
2. **The slate's own replacement number (0.14: "34 unique ids / 112 catalog definitions") is itself wrong** — R7 B.2 reproduced the regex artifact. The brief correctly said NOT "34".
3. **The brief's "56 unique gate ids" is the pre-TS-merge count.** This worktree has all three Wave 0 commits merged, so TS_GATE_09 is in: the current count is **57** — verified by recount and published with the 56→57 history, resolving R7 §5.4's TODO (the honest count was never published — now it is, in METHODOLOGY §2).
4. **Corpus-internal SO-2024 distrust discrepancy**: 99_SYNTHESIS §1 says "27%→30%→46%", Report 17 F13 records 2024 as "31% skeptical". Only the attested endpoints used (trust 42→43→33; 46% distrust 2025); disputed midpoint avoided.
5. **Monte Carlo 61 incidents/13 hours**: [VERIFIED] in Report 04 F19 but UNVERIFIED-in-session in Report 17 F24 (site down — infrastructure failure, not refutation). Deliberately left out of the appendix; flagged.
6. **IMPL_MLEVAL's "no n_pos<20 flag exists anywhere" was overstated** (R7 B.5: healthcare harness has one) — noted, no effect on the docs.
7. **`verify_data_integrity` false-positives on pristine applies** (R7 B.3): claimed only "tamper-evident hash chains" / "hash-chained lineage" — never the currently-broken content-hash-on-load.
8. **Index gap (outside ownership)**: `docs/README.md` doesn't yet list METHODOLOGY.md / THREAT_MODEL.md — flagged for the owner.
9. The 1,235 count comes from R7's **simulated** merged tree — the README's "run `pytest -q` for the live count" hedge is the honest bridge.
