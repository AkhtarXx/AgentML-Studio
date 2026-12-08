# AgentML Studio — SOTA Benchmarks, Ablation & Real-Data Validation

The `benchmark/` directory houses three distinct, reproducible evaluation suites for **[AgentML Studio](../README.md)**:

1. **The 213-Dataset Synthetic Industry Benchmark** ([`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md))
2. **The Seeded 48-Run Ablation Study** ([`ablation_report.md`](./ablation_report.md))
3. **The 28-Dataset Real-World Public Data Validation Suite** ([`real_data/REAL_DATA_VALIDATION.md`](./real_data/REAL_DATA_VALIDATION.md))

---

## 1. 213-Dataset Industry Benchmark (`run_benchmark.py`)

The committed reports aggregate **4,523 reported assertions** across **213 datasets** modeled on Kaggle competitions (Amex, Home Credit, IEEE-CIS, Santander, Olist, Favorita, M5, Rossmann), UCI benchmarks (German Credit, Diabetes-130, Online Retail II, Enron GL), and enterprise regulatory schemas (IFRS9/Basel ECL, CMS DE-SynPUF, NASA C-MAPSS, HIPAA, SOX/ICFR).

```bash
# Run the CI benchmark aggregator and enforce thresholds
python benchmark/run_benchmark.py --check --min-routing 0.95 --min-recall 0.80
```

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

Reproducible via `pytest tests/test_harness_ablation.py`. Tests 8 literature-cited data-science failure types across 6 seeds ($48$ runs):
- **AgentML Studio (`Harness ON`):** **100.0% recall (48/48)** · **0.0% false-positive rate** on clean negative controls.
- **Generic EDA Baseline (`Harness OFF`):** **18.8% recall (9/48)**.
- **Net Improvement:** **+81.25 percentage points** (21/48 planted flaws are caught exclusively by domain-specific quality gates that generic schema/EDA profilers cannot see).

Full report: **[`ablation_report.md`](./ablation_report.md)** · Machine-readable output: **[`results/ablation.json`](./results/ablation.json)**

---

## 3. Real-Data Validation Suite (`real_data/`)

Validates the harness against **28 unedited public datasets** (UCI repositories, municipal vendor payment ledgers, NASA C-MAPSS, USAID SCMS, Olist, Online Retail 541k):

- Master summary: **[`real_data/REAL_DATA_VALIDATION.md`](./real_data/REAL_DATA_VALIDATION.md)**
- Domain validation reports:
  - [`real_data/banking_validation_report.md`](./real_data/banking_validation_report.md)
  - [`real_data/accounting_validation_report.md`](./real_data/accounting_validation_report.md)
  - [`real_data/timeseries_validation_report.md`](./real_data/timeseries_validation_report.md)
  - [`real_data/ecommerce_validation_report.md`](./real_data/ecommerce_validation_report.md)
  - [`real_data/healthcare_validation_report.md`](./real_data/healthcare_validation_report.md)
  - [`real_data/supply_chain_validation_report.md`](./real_data/supply_chain_validation_report.md)
  - [`real_data/hr_validation_report.md`](./real_data/hr_validation_report.md)

> **Note on Raw Dataset Caches:** Raw third-party CSV/ZIP files are automatically downloaded on demand by `benchmark/real_data/runner.py` and ignored via `.gitignore` to keep the repository lightweight. All pre-computed validation JSON results (`*_validation.json`) and markdown reports are tracked in Git.

## Training roadmap smoke checks

The [recorded smoke run](./roadmap_smoke.json) covers a stride-27 sample of UCI Bank Marketing and the first 1,200 records of UCI Beijing PM2.5. It verifies training artifact replay and compares the same deliberately masked readings across imputation baselines. The report pins the source hashes, split manifests, and sample sizes. Bank Marketing uses file order as a chronology proxy. These small checks establish that the workflows execute on public data. They do not estimate field performance.

```sh
python -m benchmark.run_roadmap_smoke --bank benchmark/real_data/banking/data/bank-additional-full.csv --beijing benchmark/real_data/timeseries/data/beijing_pm25.zip
```

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [UCI Beijing PM2.5](https://doi.org/10.24432/C5JS49)
