# P1-Follow-up — Bank PD/Scorecard Model Owner, Re-evaluation after 6 Fix Waves
**Persona:** Senior DS, 12 years, credit-risk PD/scorecard under SR 11-7
**Prior verdict (P1, 2026-12-12):** PILOT — narrow, local, deterministic-only
**New verdict: PILOT — same tier, WIDER SCOPE, materially higher confidence.** "The six waves fixed almost everything that would have burned me in week 1 of the P1 pilot. The three structural blockers to ADOPT — warehouse, validator formats, attestation — are byte-for-byte untouched."

## Key changes verified (all file:line cited)
1. **String-label fix = "the single most important one for my domain"** — legacy {1,2}-coded default flags were dead under the old screens; now the full AUROC/collinearity/TE-fingerprint family works on them.
2. **Adversarial validation: "was dead on arrival for my extracts" → now works.** The >100-distinct continuous fix (shift.py:238-246) revived the screen on his exact data shape.
3. **Trainer upgraded from WOULDN'T to TRY-ONCE→OCCASIONAL** as a challenger-GBM and LGD/EAD engine (RidgeCV/L2/tweedie, selection_metric="auc", native categoricals with packed-ordinal guards, byte-identical replay).
4. **Label maturity: "my P1 blocker is cleared by declaration"** — declared window/arrival-column exclusion mode replaces hand-rolled matured-vintage SQL.
5. **Confirmed_features escape works with disclosed overrides** — "a disclosed override channel is the difference between 'tool blocks me' and 'tool documents my judgment call.'"
6. **Sum-identity + train-only detection: "genuinely valuable"** — warehouse dev extracts routinely carry columns the production feed will never have.
7. **Kill test #1 (volume): "de-risked for pilot scope"** — envelope measured at 3.4M (KC7/KC8), his 200k-2M extract fits.
8. **Resampling provenance gate exists** — "my fraud windows oversample; my validators quote Elor at me. This gate exists now."

## Unchanged structural blockers (to ADOPT)
1. **Warehouse pushdown** (#1 — but "its argument lost half its force" since the volume half retreated)
2. **Validator-format export** (#2 — "now closer behind than at P1" because the evidence-out hour is still 100% manual transcription)
3. **Attestation** (receipts carry no signer/role — unchanged)

## Meta-observation
"**The maintenance process is now the most bankable thing about this tool.** Six waves, each priced by measured real-competition failures, each independently reviewed, full-suite runs before/after, and the bug ledgers published with line numbers and regression pins. Vendors hide this material; these people commit it."

## The quote for the pilot memo
"The KC2 line is the one I'd quote: a single default GBM, ten raw features, sentinels uncleaned, ~90 seconds, landed within one standard error of a 924-team winner and shipped decision-usable calibration — while the tool caught by name every data defect the winners had to clean by hand."
