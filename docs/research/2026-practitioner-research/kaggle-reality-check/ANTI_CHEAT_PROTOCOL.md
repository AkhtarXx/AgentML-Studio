# ANTI-CHEAT PROTOCOL — Campaign Law (v1, 2026-12-13)
**Trigger:** User directive: "bs khyal karna harness koi cheating na karay AI agent ke madad se" — the tool must earn every score itself; AI agents may not inflate tool performance.
**Scope:** Every competition run, every fix wave, every scoreboard claim — retroactive to KC1.

## The Six Laws

### LAW 0 — REAL-ONLY EVIDENCE (the foundation)
Every competition, dataset, and winner claim must be REAL and VERIFIED:
- **Real competition:** an actual ended public competition (Kaggle or equivalent) — dates, metric, and leaderboard verifiable from archived/official sources.
- **Real data:** the authentic dataset, provenance-verified — byte counts + MD5 against independent documentation, ideally the winners' own repo (KC12: Criteo `dac.tar.gz` MD5 `df9b1b37…` matched the 1st-place team's README; train.txt `4dcfe6c4…` exact; Colab ladder re-verified the same MD5 on the VM). No synthetic stand-ins, no "similar datasets."
- **Real winner notebook:** winner anchors only from verifiable primary sources — the winner's own write-up/repo, archived Kaggle leaderboard pages, official final-LB snapshots — with year + URL + verbatim quote (≤25 words). Every claim tagged [V] or [U]; **[U] items are NEVER used as measurement anchors** (the research corpus discipline).
- **Purpose (the user's words):** "taake humain pata chalay hum kahan ghalt huwe, hamari harness" — the winner notebook is the POST-SEAL reality-check that decomposes exactly where our harness lost: which capability the winner had that our tool lacked, measured, priced, and queued as a fix. A fabricated winner or swapped dataset would poison this entire loop.

### LAW 1 — BLIND BEFORE SEAL
No winner material (notebooks, scores, write-ups, leaderboard states) may be searched, read, or used by the operating agent BEFORE the sealed result is committed. Winner research happens only after the seal. Violations (accidental exposures) must be disclosed and quarantined (KC15 precedent: one repo-description exposure, disclosed, played no role).

### LAW 2 — TOOL-ONLY MODELING
**Every modeling decision must execute through the tool's own governed code paths.** The agent may: acquire data, run the CLI/API, set config knobs the tool exposes, read reports. The agent may NOT:
- hand-craft features outside the tool's vocabulary (pandas side-car features injected into the matrix = FORBIDDEN — the capability must be a tool feature, like `grouped_rolling_stats` became one)
- tune on sealed-test feedback (any config change after seeing sealed scores must be disclosed as test-driven, with the first sealed estimate reported as the unbiased one — the holdout-ledger convention)
- inject information the tool did not derive from the data it was given
- pick post-hoc decodes/thresholds using test scores — decode rules fit on INNER VALIDATION ONLY, recorded in artifacts (wave-7 design), never on the sealed set

### LAW 3 — METERED TEST ACCESS
Sealed-test consults happen only through the tool's holdout ledger, which meters and flags every consult. Multiple consults on one manifest are legal for re-validation but every one is disclosed (KC13b: 8 consults, all flagged).

### LAW 4 — REPLAY OR IT DIDN'T HAPPEN
Every claimed score must come from an artifact that replays byte-identically under `verify_training_run`. External scorers may verify but must agree to machine precision (KC13b: sklearn parity <1e-12, trainer-recorded QWK matched ≤2.2e-16).

### LAW 5 — EXTERNAL PROBES ARE FENCES, NOT SCORES
External diagnostics (KC13's oracle decode, KC14's log-trick probes, winner-method replays) are UPPER BOUNDS that price the gap — they NEVER count as tool scores on the scoreboard. Their only legitimate use: become tool capabilities in the next fix wave, then the RE-MEASURED number must come from the tool itself.

## Scoreboard admission rule
Only tool-produced, replay-verified, ledger-metered sealed numbers may enter the campaign scoreboard. The scoreboard states the tool's depth vs winner per comp, and the honest count of comps at winner-level (target: 200 competitions at match-level per the campaign goal).

## Why this is also the product's pitch
The laws are not just honesty hygiene — they are the adoption argument: P2 ("the only trainer where a declared leak cannot reach the matrix"), P1 ("the maintenance process is the most bankable thing"). A tool that wins by agent hand-holding wins nothing; a tool that wins blind, replay-verified, is a product.
