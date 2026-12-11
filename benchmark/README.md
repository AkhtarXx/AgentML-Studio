# AgentML Studio — SOTA Benchmarks, Ablation & Real-Data Validation

The `benchmark/` directory houses three evaluation suites for **[AgentML Studio](../README.md)**:

1. **The 213-Dataset Synthetic Industry Benchmark** ([`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md))
2. **The Seeded Ablation Study** (18 failure types × 6 seeds: 108 flawed + 108 clean datasets) ([`ablation_report.md`](./ablation_report.md))
3. **The 28-Dataset Public Data Validation Suite** ([`real_data/REAL_DATA_VALIDATION.md`](./real_data/REAL_DATA_VALIDATION.md))

---

## 1. 213-Dataset Industry Benchmark (`run_benchmark.py`)

The committed reports aggregate **4,523 assertion counts self-reported by the domain suites** in
`results/*.json` (773 recorded passing tests) across **213 hand-built synthetic fixtures** (193 have 20
rows or fewer) modeled on Kaggle competitions (Amex, Home Credit, IEEE-CIS, Santander, Olist, Favorita, M5, Rossmann), UCI benchmarks (German Credit, Diabetes-130, Online Retail II, Enron GL), and enterprise regulatory schemas (IFRS9/Basel ECL, CMS DE-SynPUF, NASA C-MAPSS, HIPAA, SOX/ICFR).

```bash
# Re-aggregate the committed result files and check the scores they report
python benchmark/run_benchmark.py --check --min-routing 0.95 --min-recall 0.80
```

`run_benchmark.py` reads the committed `results/*.json`; it does not re-run the tests (run
`pytest tests` for that) and it rewrites `BENCHMARK_REPORT.md`. The 1.000 scores are measured on the
fixtures the harness fixes were written against, so they show coverage of those cases, not accuracy on
unseen data; see the real-data suite below for that.

| Suite | Datasets | Assertions | Routing | Sub-Domain | Flaw Recall | Detailed Report |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Banking** | 20 | 706 | `1.000` | `1.000` | `1.000` | [`results/banking_report.md`](./results/banking_report.md) |
| **Accounting** | 30 | 511 | `1.000` | `1.000` | `1.000` | [`results/accounting_report.md`](./results/accounting_report.md) |
| **Time-Series** | 20 | 420 | `1.000` | `1.000` | `1.000` | [`results/timeseries_report.md`](./results/timeseries_report.md) |
| **E-Commerce** | 19 | 702 | `1.000` | `1.000` | `1.000` | [`results/ecommerce_report.md`](./results/ecommerce_report.md) |
| **Healthcare** | 26 | 424 | `1.000` | `1.000` | `1.000` | [`results/healthcare_report.md`](./results/healthcare_report.md) |
| **Supply Chain** | 21 | 677 | `1.000` | `1.000` | `1.000` | [`results/supply_chain_report.md`](./results/supply_chain_report.md) |
| **HR** | 17 | 627 | `1.000` | `1.000` | `1.000` | [`results/hr_report.md`](./results/hr_report.md) |
| **Core Edge & Contract** | 60 | 456 | `1.000` | `1.000` | `1.000` | [`results/core_report.md`](./results/core_report.md) |
| **TOTAL** | **213** | **4,523** | **`1.000`** | **`1.000`** | **`1.000`** | [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md) |

---

## 2. The Ablation Proof (`ablation_report.md`)

Reproducible via `pytest tests/test_harness_ablation.py`. Tests 18 literature-cited data-science failure types across 6 seeds (108 flawed + 108 clean synthetic tables of 96–200 rows; the flaws were planted by the detectors' authors), spanning all 7 industry harnesses (banking, healthcare, HR, accounting, e-commerce, supply chain, time-series):
- **AgentML Studio (`Harness ON`):** **100.0% recall (108/108)** · **0.0% false-positive rate** on clean negative controls.
- **`Harness OFF` arm:** **8.3% recall (9/108)**. This is the same tool with its screens switched off, not an external EDA tool.
- **Sensitivity arm (core screens on, domain gates off):** **30.6% (33/108)**.
- **Net Improvement:** **+91.67 percentage points**: 33 flaws come from the core screens and 75 only from domain gates.

Full report: **[`ablation_report.md`](./ablation_report.md)** · Machine-readable output: **[`results/ablation.json`](./results/ablation.json)**

---

## 3. Real-Data Validation Suite (`real_data/`)

Validates the harness against **28 public datasets** (some are row-capped exports, e.g. Chicago and Cincinnati at 100,000 rows; some were also run with headers removed as a test variant) (UCI repositories, municipal vendor payment ledgers, NASA C-MAPSS, USAID SCMS, Olist, Online Retail 541k):

- Master summary: **[`real_data/REAL_DATA_VALIDATION.md`](./real_data/REAL_DATA_VALIDATION.md)**
- Domain validation reports:
  - [`real_data/banking_validation_report.md`](./real_data/banking_validation_report.md)
  - [`real_data/accounting_validation_report.md`](./real_data/accounting_validation_report.md)
  - [`real_data/timeseries_validation_report.md`](./real_data/timeseries_validation_report.md)
  - [`real_data/ecommerce_validation_report.md`](./real_data/ecommerce_validation_report.md)
  - [`real_data/healthcare_validation_report.md`](./real_data/healthcare_validation_report.md)
  - [`real_data/supply_chain_validation_report.md`](./real_data/supply_chain_validation_report.md)
  - [`real_data/hr_validation_report.md`](./real_data/hr_validation_report.md)

> **Note on Raw Dataset Caches:** Raw third-party CSV/ZIP files are downloaded by the per-domain scripts under `real_data/<domain>/` (`runner.py` only provides shared download, parse and measure helpers) and ignored via `.gitignore`. The routing and recall figures in the summary were measured after fixes developed on these same datasets, so they are in-sample. All pre-computed validation JSON results (`*_validation.json`) and markdown reports are tracked in Git.

## Training roadmap smoke checks

The [recorded smoke run](./roadmap_smoke.json) covers a stride-27 sample of UCI Bank Marketing and the first 1,200 records of UCI Beijing PM2.5. It verifies training artifact replay and compares the same deliberately masked readings across imputation baselines. The report pins the source hashes, split manifests, and sample sizes. Bank Marketing uses file order as a chronology proxy. These small checks establish that the workflows execute on public data. They do not estimate field performance.

```sh
python -m benchmark.run_roadmap_smoke --bank benchmark/real_data/banking/data/bank-additional-full.csv --beijing benchmark/real_data/timeseries/data/beijing_pm25.zip
```

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [UCI Beijing PM2.5](https://doi.org/10.24432/C5JS49)
