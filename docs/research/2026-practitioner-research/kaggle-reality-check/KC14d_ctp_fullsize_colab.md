# KC14d — Santander CTP Full-Size on Colab (Wave-5 BANK): 84.57% + the Synthetic-Screen Field-Fail
**Session:** `w5-ctp` (Colab high-mem EPYC, 50GB) · **Repo:** `0b9e913` · **Split:** KC14 parity EXACT — the regenerated manifest reproduces KC14's stored full-size hashes byte-for-byte (`0829e3b4…`, 160,000/40,000)

## The ladder (selection auc, budget 3600)

| Rung | Selected | Test AUC | Depth |
|---|---|---|---|
| (a) stack OFF | **linear** (.85678 inner > lgbm .85082) | **0.86006** | **84.57%** |
| (b) +RF | linear (RF .84668, honest 3rd) | 0.86006 | 84.57% |
| (c) +XGB | linear (XGB .83825 — Criteo honest-loss pattern repeats) | 0.86006 | 84.57% |
| (d) +blend | linear (blend weights [0,1,0,0,0] — all-linear vertex, search_truncated disclosed) | 0.86006 | 84.57% |

**vs KC14's 82.70% (100k budget-capped): +1.87pp from the full 160k.** The "structurally unrunnable" comp is now routine — every rung code-0, all arms completed in-budget (Colab prework 403-457s vs KC14's local 1197s = the wall was always machine-speed, 2.7×).

## Fix-8 field validation on the REAL KC14 shape
Rung (d)'s member plan verbatim: `{mode: "full", rounds: 120, leaves: 31, cells: 64,160,000, full_capacity_estimate_seconds: 428.4, decision: "time_headroom"}` — **64.16M cells > the 20M tier, but the time-aware estimate kept 120/31 — the exact operation KC14 measured as impossible.**

## THE HONEST NEGATIVE — the synthetic-row screen FAILS on real CTP
KC14's probe reproduced EXACTLY: **100,000/200,000 test rows zero-unique (50.00%), detector AUROC 0.9999643861125** (identical digits). But the shipped screen `core_stat_synthetic_row_signature` did NOT fire on any surface (operator path, full-density single-table, declared partition). Measured cause: **the terrain guard requires the normal cluster's median unique-hits ≥ 50, but real CTP rows carry median 13.0 (test) / 37.0 (train)** — the value pools are quantized (var_0: 109,897 distinct/400k). The guard was calibrated between the 2016 control (mean 2.6, silent by design) and unique-rich fixtures — **the real 2019 positive sits in the blocked band. The signature is fully present (te-only low-hit share 50.00%); the alarm is muted, not the evidence.** → Wave-11 backlog: terrain-guard recalibration (fixture-validated ≠ field-validated — the Porto convention-screen lesson, twice over).

## Other findings
- **Linear wins AUC but is badly calibrated** (ECE 0.335, slope 15.3, brier 0.1918 vs lightgbm's 0.0729 inner) — the KC4 brier-vs-auc selection divergence re-measured at full size; declared-metric selection ships the right arm for the metric.
- Ledger discipline at full size: a=1→d=4 consults, escalating warnings each rung.
- Network ops: a host outage + DNS flaps dropped exec repeatedly; the kernel kept executing server-side, results recovered from the state file (the nohup/state-file pattern proven again); one re-exec no-op'd by the results-skip logic (zero double-training).
