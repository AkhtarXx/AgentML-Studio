# KC12 — Criteo Display Advertising Challenge: The Deepest Scale Probe (45.84M × 40)
**Worktree:** `kc4-criteo` · all numbers measured this session · nothing committed (git clean @ 3154ece).
**Session:** ses_d953bb7b7ffdLEdAM7Mtksj2V9 · **Date:** 2026-12-13 · **Machine:** Win11, i5-135U, 15.4 GB RAM (with ~9-10 GB sibling baseline resident).

**VERDICT (scale):** The FULL 45,840,617-row dataset acquired byte-exact, streamed flat at 2–48 MB — **the wall is NOT the ingest: it is the run-card byproduct (`build_run_card → get_rows` materializing ~3.9 KB/row = ~178 GB at full size to hash the version). py-spy-pinned 3× to the exact line.** The version COMMITS first, so `criteo_full` (45.84M×40) is durable in the lake, fully queryable: **full-table aggregates in 15.1 s / 55 MB via DuckDB.**

**VERDICT (task):** Waist-deep — sealed logloss 0.487018 / AUC 0.7536 on the 500k rung (1.1% of data) = **66.1% of the naive→winner distance** (0.5695 → 0.44463), replay-verified, calibrated (ECE 0.0097), zero warnings. The gap = FFM hash interactions + 91× more rows + temporal test.

## The Ingest Ladder
| Rung (rows×40) | Wall | Peak RSS | Outcome |
|---|---|---|---|
| 500k | 225.9 s | 2,137 MB | completes |
| 1M | 406.5 s | 3,934 MB | completes |
| 2M | 757.9 s | 7,760 MB | completes |
| 10M | 2,330 s | system-fatal (94.5%) | **BREAKS** |
| **45.84M** | **9,494.8 s** | **17,814 MB commit** | **BREAKS in run-card pass** |

**The mechanism (py-spy, verbatim):**
```
DataLake._store_version (datalake.py:1318) ← INSIDE the ingest
DataLake._write_run_card (datalake.py:1352)
build_run_card (run_card.py:181) ← rows = lake.get_rows(name, version)
DataLake._read_csv → get_rows (datalake.py:1960) ← the full row-dict list
```
Streamed phases are flat at ANY size. The run-card re-loads every stored row as dicts to hash the version — **this is KC8's unexplained "ingest peak ≈100-150 B/cell" solved: not the loader; the run card.**

## The Trainer Ladder
| Rung | Wall | Outcome |
|---|---|---|
| 2M | 206.8 s (killed) | **BREAKS in row-dict load** (commit 5.6 GB) |
| 1M | 1,076 s (killed) | **BREAKS in matrix builds** (2× 469-col float64 ≈3 GB each on top of row dicts) |
| **500k** | **1,250.9 s** | **COMPLETES — sealed logloss 0.487018, AUC 0.7536, replay byte-identical** |

**Native-categorical on Criteo: NEVER FIRES** — 26 hex-string categorical columns get top-16 one-hot dummies (469-col matrix); the wave-3 integer-code-map path keys on integers only.

## Deep waters
| Model | logloss |
|---|---|
| Naive constant | 0.569534 |
| **Studio trainer @ 500k (1.1%)** | **0.487018** |
| Era LR+hashing @ 45.8M | 0.46881 |
| 3rd (beile) | 0.44610 |
| **Winner "3 Idiots" (FFM)** | **0.44463** |

**Depth: 66.1%** — waist-deep on 1.1% of data. The gap: (1) hash interactions (FFM full-cardinality vs top-16 one-hot); (2) scale (tinrgtu's LINEAR model at full scale reached 0.46881 — scale alone worth ~0.10 to the simplest model); (3) temporal test.

## THE CONSOLIDATED ENVELOPE (KC7+KC8+KC12)
| Path | Reliable through | Breaks at | Mechanism |
|---|---|---|---|
| Streamed ingest | **ANY SIZE — flat 2-48 MB** | never | — |
| **Run-card byproduct** | **2M×40 (7.76 GB)** | **10M: system-fatal; 45.8M: 178 GB extrapolated** | `build_run_card → get_rows` dicts ~3.9 KB/row |
| Harness (strided 50k) | **10M×40: 242 MB flat** | unbounded | — |
| **DuckDB `sql`** | **45.84M×40: 15.1 s / 55 MB** | 2 GB sandbox | parquet sidecar (3.12 GB, 41-min one-time build) |
| **Trainer** | **500k×40: 1,251 s / 2.9 GB** | **1M: matrix OOM; 2M: row-load OOM** | row dicts + 2× float64 matrices |

## Home-grown findings for Fix Wave 7
1. **`build_run_card`'s `get_rows` full materialization (run_card.py:181) is THE ingest wall** — a streaming/chunked content hash makes ingest flat at ANY size. One fix moves 45.8M from "impossible" to "disk-bounded."
2. **Native-categorical blind to hash-STRING categoricals** — string→int code maps would cut matrix memory ~50× AND unlock the interaction signal.
3. **Binary logloss not selectable, not reported** — on the one competition whose metric IS logloss.
4. **`--max-rows` parses the entire file even when capping** — a 45M-row parse to load 10M.
5. **Windows WS-trimming blinds WS-based RAM guards.**
6. **Identifier rule two-sided calibration confirmed** (fires on synthetic near-unique hashes, silent on real repeated hashes).
