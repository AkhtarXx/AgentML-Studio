# KC7 — FIRST SCALE PROBES: THE TRUE ENVELOPE (NYC Taxi + Instacart)
**Worktree:** `kc2-scale` · all numbers measured on this machine (Win11, i5-135U 12C, **15.4 GB RAM**) · every wall-clocked, every python process peak-WS recorded · nothing committed, git clean. **Conditions disclosed:** 3 sibling agent workloads shared the machine and network — wall-clocks are honest under contention, not idealized.
**Session:** ses_d98c6b970ffeQ26he20yEL9pu3 · **Date:** 2026-12-12

**Briefing fact-check (KC3 §0 pattern):** "33.8M rows" = prior+train COMBINED; the big single file is **order_products__prior.csv = 32,434,489 rows, 577.6 MB**; train.csv is 1,384,617 rows (MD5-exact vs Zenodo). Taxi exact: **1,458,644 × 11** (duckDB count).

---

## 1. THE ENVELOPE TABLE (all measured)

### PROBE 1 — NYC Taxi (1,458,644 × 11, 191 MB)
| Stage | Wall | Peak RAM | Outcome |
|---|---|---|---|
| Download (75 MB zip, GitHub raw) | 1013.2 s | — | complete (HF CDN measured 13–23 KB/s — unusable) |
| Ingest `--file` | **430.9 s** | **3,470 MB** | **full 1.46M rows — completes, no truncation**; routed `timeseries` |
| Harness `--refresh` | 38.0 s | **145 MB** | **strided 50k sample** — 10 findings, 0 gates failing |
| `check` | 242.8 s | 2,403 MB | ok=True, exit 0, ZERO blocked columns |
| `prep apply log_transform` → v2 | 1254.4 s | **5,394 MB** | heaviest op; verified `ln(455)=6.1203` exact |
| `drift` (v1→v2) | 485.5 s | 4,095 MB | **runs FULL — both versions resident** (contrast: harness sampled) |
| `prep split` | 51.7-82.0 s | 2,303-2,487 MB | 1,166,915 / 291,729 |
| **Train, budget 1800 s, LightGBM** | **1537.4 s** | 2,562 MB | **ALL 5 candidates completed — no starvation**; 85.4% of budget |
| Train, default budget=10 | 718.4 s | 2,735 MB | **all candidates timed_out → naive constant**; starvation warning fired verbatim |

### PROBE 2 — Instacart
| Stage | Wall | Peak RAM | Outcome |
|---|---|---|---|
| Official S3 / page | — | — | **HTTP 403 / 404 — official channel DEAD** (registry outdated → mirror-only) |
| `order_products__train.csv` (1.38M × 4) | download 159.8 s; ingest **86.6 s** | **1,026 MB** | complete; routed `ecommerce/merchandising`; check ok 30.5 s |
| Split grouped by `order_id` | 29.0 s | 839 MB | 1,107,701 / 276,916, whole orders per side |
| **Train (reordered, 1800 s)** | **276.1 s** | 1,233 MB | lightgbm selected (brier 0.2307 < naive 0.2403); **zero warnings** |
| Ingest `orders.csv` (**3.42M × 7**) | **295.7 s** | **4,048 MB** | **complete — the 3.4M rung ingests fine** |
| Harness on 3.4M table | 47.1 s | **106 MB** | **memory FLAT vs 145 MB at 1.46M — the sampled path is scale-proof** |
| `order_products__prior.csv` (32.4M × 4, 577.6 MB) | **ACQUISITION-BLOCKED** | — | best pipe 13–35 KB/s ⇒ 4.6–12.4 h; feasible mirrors exhausted — **the wall is the data pipe first, then row-dict RAM** |

**Disk:** raw+runs 592 MB, datalake 810 MB; 131.3 GB free — disk never a constraint.

## 2. THE HONEST ENVELOPE VERDICT

**The lake handles ~1.4M–3.4M rows reliably end-to-end; it breaks at roughly 70–85M row-cells on this 15.4 GB machine.**

1. **Two memory regimes, confirmed by measurement:** sampled paths (harness/gates) hold a strided 50k sample: **peak 106–145 MB FLAT from 1.4M to 3.4M rows — scale-proof by design.** Full-load paths (check/split/train/apply/compare) load every row as a Python dict: peaks 777 MB (1.38M×4) → 2,403 MB (1.46M×11) → 4,048 MB (3.42M×7). **~140–230 bytes/cell; extrapolated, prior.csv's 130M cells ⇒ ~18–23 GB of row-dicts — the split/train path dies on RAM.**
2. **The trainer's true cost is the pure-Python encoder: identical model, data, split — trainer 1537.4 s vs 50.2 s pandas+LightGBM = ~30×.** Budget semantics finding: `budget_seconds` gates only candidate fits — the embedded harness payload + profile run **unbudgeted** (default-10 run still billed 718.4 s).
3. **Budget ladder at 1.46M×11:** 10 s ⇒ guaranteed starvation (all candidates out, naive constant, warning fires); 1800 s ⇒ completes with 15% headroom. 600 s would have been tight-to-starving here.
4. **Sampling honesty asymmetric, as the code promises:** gates strided-50k (38 s/145 MB) vs compare_versions full (485.5 s/4,095 MB) — both measured on the same table.

## 3. Deep waters — NYC Taxi
Sealed chronological split (291,729 out-of-time rows, 1 consult, replay-verified to 14 decimals):
| Model | RMSLE |
|---|---|
| Naive constant (log-median) | 0.8003 (measured) |
| **Studio trainer, 1800 s, LightGBM, tool-native features** | **0.55616** |
| Same LightGBM + haversine + hour-of-day (reference) | 0.44395 |
| Simple no-leak public models (2017) | 0.38–0.39 |
| **1st no-leak anchor (Wakefield)** | **0.36185** |
| 1st with OSRM leak (Palma et al.) | 0.28976 |

- **Depth vs no-leak winner: 55.7%** — knee-deep (the campaign's worst). vs the leak winner: 47.8%.
- **The gap decomposes cleanly: +0.112 RMSLE is feature vocabulary ALONE** (haversine + hour-of-day — two derived features the trainer's vocabulary lacks; the reference model reaches 81% of the no-leak winner's depth with just those two). Residual ~0.08 = capacity (120 rounds, 31 leaves, single L1) + out-of-time penalty.
- **Adversarial validation fired AUC=1.00 entity_shift correctly**; top separating feature: `dropoff_datetime` — **the target-identity leak (duration ≡ dropoff − pickup) NOT blocked by any screen** — a genuine regression-leak gap.
- The OSRM leak was downloadable in the same repo and deliberately NOT used — the with-leak vs no-leak honesty experiment, preserved.

## 4. Instacart reorder model
Sealed grouped split (276,916 rows / 26,237 whole test orders): **LightGBM, test AUC 0.6134, PR-AUC 0.7023, calibration slope 1.103, ECE 0.0063, zero warnings** — with only product_id (top-16 of 39,123 levels) + add_to_cart_order, no user history. **Not comparable to the 0.4091449 anchor** (the real task composed the entire next basket from full user histories across the 32.4M prior table — strictly harder). Its role: envelope evidence (1.38M rows train in 276 s, calibrated, grouped clean).

## 5. Home-grown findings for Fix Wave 3 (measured)
1. **`core_stat_duplicate_rows` now unstable at BOTH extremes:** wave-2's identifier-key exclusion overshoots — on order_products__train the key degenerates to `add_to_cart_order` alone ⇒ **99.4% "duplicates", 43 "conflicting-label groups" where duckDB finds ZERO duplicate (order_id, product_id) pairs.** Blinded by IDs on Santander, blinded by their absence here. Fix direction: require ≥2 non-ID key columns or fall silent.
2. **Regression target-identity leak not screened** (dropoff_datetime ≡ target's arithmetic function).
3. **Budget gates only candidates** — embedded screens unbudgeted (718 s of pre-work at budget=10); the warning arrives after the bill.
4. **entity_panel_split_risk misreads low-cardinality categoricals** (vendor_id, 2 values ⇒ "group by vendor" advice that would degenerate; product_id grouping advised where order_id/user is the real unit).
5. **Timeseries harness treats trip_duration as a demand series** (Syntetos-Boylan "Erratic ADI=1.0, CV²=412") — routing artifact, harmless but noisy.

## 6. Registry corrections
- **Row 41 (Taxi):** exact-measured 1,458,644 × 11 [V]; both winner anchors reproduced.
- **Row 42 (Instacart):** official download DEAD (403/404) → mirror-only (Zenodo 2654444, MD5-verified; HF; Kaggle-auth); 33.8M = prior+train combined; the single file is 32.4M prior.

## One-paragraph verdict
On full-size real data, the lake ingests, gates, splits and trains reliably through **~3.4M rows** (ingest ≤ 300 s / ≤ 4 GB; harness flat at ~106 MB thanks to the strided sample), the trainer completes 1.46M×11 at 1800 s with 15% headroom landing 0.5562 RMSLE — 56% of the no-leak winner's depth, with a measured 0.112 of the gap being nothing but missing feature vocabulary and a measured 30× pure-Python encoding tax; the default budget guarantees a naive constant at scale (warning fires, after 12 unbudgeted minutes); and the 32.4M-row rung is blocked twice over — the data pipe first, then ~20 GB of row-dict RAM. **The walls are now numbers: reliable to ~3.4M rows / ~24M row-cells; breaks at ~70–85M row-cells because Python dict rows cost ~180–230 bytes each, and the screens inside the budget cost more than the models.**
