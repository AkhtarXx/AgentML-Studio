# FIX-2 — Routing-Confidence Gate Demotion (the Ames false-blocker fix)
**Agent:** FIX-2 implementer · **Session:** ses_d9940b14b147ffeCqlcV459RBAYjR
**Worktree:** `fix-routing` · **Commit:** `d5d5ed5` (no push, no merge)
**Status:** ✅ COMPLETE — real-Ames demonstrated: pre-fix EXIT 2 → post-fix EXIT 0

---

## The traced routing path (read-only, file:line)

**Confidence computation:**
- `services/router_service/classifier.py:1533` `DomainRouterClassifier.route()` → `:1499 score_profile()` → per-industry score = `max(harness.detect_affinity, heuristic)` (`:1523`) → `RoutingDecision.confidence` = top score (`:1566`), stamped onto the profile copy (`:1585-1601`).
- **The Ames false positive, measured live:** `services/accounting_harness/harness.py:312-315` matches keywords by *substring* (`if kw == col or kw in col`); accounting keyword `dpo` (weight 0.20, `harness.py:99`) sits inside "Enclos**edPO**rch" → affinity exactly 0.2 → accounting route at exactly the confidence KC1 measured. **Ablation-verified on the real 1460×81 `train.csv` (460,676 B, the exact mirror KC1 verified): dropping `EnclosedPorch` alone drops accounting 0.2 → 0.0.** The AR/AP sub-domain KC1 saw comes from the same `dpo` token.

**Where confidence meets gate severities:** `services/orchestrator_service/orchestrator.py:508` (`router.route`) and `:575-581` (`build_harness_payload`) — the only place holding both. Gates evaluate in `libs/harness_core/base_harness.py:295` → accounting emits the failing `missing_gl_or_voucher_id` **blocker** at `services/accounting_harness/harness.py:1678-1686`; checklist (`base_harness.py:143-197`) and prompt (`:341-473`) derive from those results.

**Flow to `check` exit 2:** `studio/cli.py:1377 _cmd_check` → `studio/notebook.py:135 check()` (issues from `payload.gate_results` `:163-166`; `ok` false on any blocker `:76-78`) → `studio/trainer.py:379 harness_payload()` → `HarnessOrchestrator.orchestrate()`; exit code at `cli.py:1395-1397`.

## Where the seam landed and why

`services/orchestrator_service/orchestrator.py:559-574` — when the primary route is a specialized industry and `confidence < LOW_CONFIDENCE_DEMOTION_THRESHOLD` (**0.50**, `orchestrator.py:406`, justified in-code: midpoint of the [0,1] affinity scale — below it the router's top score is more-likely-wrong-than-right), the orchestrator wraps the harness in `_LowConfidenceGateDemoter` (`:319`), a delegating proxy that intercepts **only** `evaluate_quality_gates` and demotes **failing blocker** results to warning via `demote_low_confidence_blockers` (`:274`): severity→warning, deterministic reason `"low-confidence domain routing (conf=0.20) — domain gate demoted"` appended to details, structured evidence (`demoted_from_severity`/`demotion_reason`/`routing_confidence`/`demotion_threshold`) merged.

**Why a proxy:** checklist and prompt are compiled *inside* `build_harness_payload` from gate results — intercepting at the gate seam makes the harness's own deterministic compilers rebuild every artifact from demoted results, so JSON and prompt can never disagree. **High-confidence routes never construct the proxy** → byte-identical behavior (KC2). The accounting harness file was read but NOT modified — the design needed no severity annotation (minimal seam won).

## Tests — 11 new in `services/orchestrator_service/tests/test_routing_confidence_demotion.py`

Reason byte-pinned; demote-primitive unit tests (only failing blockers, threshold identity, evidence merge); Ames-like acceptance (accounting@0.2, gate warning+reason+evidence, catalog stays blocker, checklist/prompt sync); `notebook.check` ok=True + `cli.main(check) == 0`; forced-industry uniform rule; **KC2 GMSC pin** (banking@1.0, catalog + frozen live tuples, orchestrated == raw-harness build for every gate *and* finding severity); genuinely-failing BNK-GATE-02 blocker stays blocker → CLI exit 2; GENERAL never demoted.

## Before/after counts

| | collected | passed | skipped | failed |
|---|---|---|---|---|
| Before | 1492 | 1480 | 12 | 0 |
| After | 1503 | 1491 | 12 | 0 |

+11 new tests, **zero existing tests updated** (all 15 accounting swarm fixtures route at 1.00 — their blocker pins ride the untouched high-confidence path).

## Real-Ames demonstration (stash-dance on the actual KC1 file)

Pre-fix `studio check --target SalePrice` → **EXIT 2**; post-fix → **EXIT 0**, `OK - ames_train: 1,460 rows, domain=accounting`, the gate now `WARNING missing_gl_or_voucher_id: Dataset lacks any recognizable GL Account code… — low-confidence domain routing (conf=0.20) — domain gate demoted.`, `Id` still excluded from the 79 safe features.

## Honest deviations

1. Reason formats the confidence as `conf=0.20` (`:.2f`, deterministic width) vs the example's `conf=0.2`.
2. Demotion applies uniformly to **all** specialized domain harnesses (not accounting-only) and to forced-industry routes when the forced industry's own score < 0.5 — documented and pinned; GENERAL routes excluded (generic gates, not domain-presupposed).
3. Gate **catalog** definitions keep `blocker`; only live failing results demote (statute stands, charge reduced).
4. Confident misroutes (e.g. SCMS routed accounting at 0.60) deliberately untouched — that's routing precision, a different bug class.
5. Disclosed downstream consequences: executor B1 blocking and drift monitors see the demoted warning severity on low-confidence routes; `check --fail-on warning` (non-default) still fails on demoted gates.
