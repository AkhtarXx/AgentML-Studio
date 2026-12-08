# Additional lab research implementation map

**Reviewed 4 December 2026.** The first [country review](../country-lab-research/README.md) established the single-table training boundary. This round examines how to prepare linked tables and nested data and how to evaluate forecasts at multiple cutoffs. The implementation below uses deterministic CPU baselines. The papers motivate the checks and comparison protocols.

| Research item | Implemented code | Lab records |
| --- | --- | --- |
| R2-01 Point-in-time features | [Relational join](../../../studio/relational.py) | [Stanford US2-01](usa/stanford-star.md#us2-01-relbench) · [Korea University KR2-01](south-korea/korea-university-idea-lab.md#kr2-01-pearl-and-declared-relationships-between-tables) · [POSTECH KR2-04](south-korea/postech-database-data-mining-lab.md#kr2-04-database-backed-verification-of-natural-language-query-answers) |
| R2-02 Nested JSON projection | [JSON projection](../../../studio/json_projection.py) | [UW US2-03](usa/uw-interactive-data-lab.md#us2-03-sculpin) |
| R2-03 Rolling forecasting | [Forecast benchmark](../../../studio/forecast.py) | [ECNU CN2-01](china/ecnu-decision-intelligence.md#cn2-01-tfb-for-fair-forecasting-comparisons) · [CMU US2-05](usa/cmu-auton-lab.md#us2-05-moment) |
| R2-04 Typed temporal graph audit | [Graph audit](../../../studio/graph_audit.py) | [Zhejiang CN2-03](china/zhejiang-knowledge-engine.md#cn2-03-openbg-for-typed-business-graph-inputs) · [Wuhan CN2-04](china/wuhan-temporal-graphs.md#cn2-04-benchtemp-for-temporal-graph-evaluation) · [KAIST KR2-05](south-korea/kaist-data-mining-lab.md#kr2-05-slade-and-chronological-relationship-features) |

The [CLI guide](../../../studio/docs/05_mcp_cli.md#point-in-time-relational-preparation) covers configuration, replay, and registration. The [automated checks](../../../tests/test_additional_lab_workflows.py) cover data preparation, verification, and rejection of contradictory artifacts through the CLI.

## R2-01 Point-in-time features from related tables

AgentML's current training manifest pins one table and its partitions. An input assembled from multiple tables can still contain a late correction even when its event timestamp looks historical. RelBench supplies per-example seed times and hides future records. Its supplement documents a limitation when values are overwritten after the original record timestamp. PEARL evaluates retrieval over predefined join paths and motivates keeping relationship declarations explicit. For the release semantics, Feast documents separate event and creation timestamps and Azure describes a source-availability delay. A recorded availability timestamp is required for the implementation below. It assumes that the source preserves previous revisions and supplies truthful availability timestamps. [RelBench §3](https://proceedings.neurips.cc/paper_files/paper/2024/file/25cd345233c65fac1fec0ce61d0f7836-Paper-Datasets_and_Benchmarks_Track.pdf) · [RelBench supplement](https://proceedings.neurips.cc/paper_files/paper/2024/file/25cd345233c65fac1fec0ce61d0f7836-Supplemental-Datasets_and_Benchmarks_Track.pdf#page=19) · [PEARL](https://aclanthology.org/2026.emnlp-main.2549/) · [Feast](https://github.com/feast-dev/feast/blob/master/docs/getting-started/concepts/point-in-time-joins.md) · [Azure ML](https://learn.microsoft.com/en-us/azure/machine-learning/offline-retrieval-point-in-time-join-concepts?view=azureml-api-2)

**Build.** Use explicit entity keys, prediction cutoffs, and allowlisted columns from versioned feature tables. At each cutoff use the newest eligible event. Within the same event use the latest available revision. Keep exactly one output row per anchor in the same order. Record source hashes, matched row positions, unmatched reasons, and output digest. Replay against the same versions before importing the output through normal DataLake ingest.

**Acceptance.** Exercise out-of-order inputs, time-zone-equivalent cutoffs, a future event, late correction, stale feature, missing entity, duplicate feature revision, and a column collision. Require future values to have no effect on earlier features, no row fan-out, and rejection when the source or trace changes.

## R2-02 Nested JSON projection with replay

Sculpin records small explicit JSON transformations in a reusable program. Its evaluation is a heuristic analysis and demonstrative use cases. AgentML can reuse the explicitness of the transformation while keeping the first supported recipe deliberately small. [UW Interactive Data Lab and publication](https://idl.uw.edu/papers/sculpin)

**Build.** Describe a single record array and an ordered list of scalar field mappings using explicit path segments. Emit one tabular row per record. Give optional missing fields an auditable null and reject missing required fields, unexpected types, or objects and arrays at scalar destinations. Record source file digest and output digest and provide verified import to DataLake. The output is tabular metadata and scalar data suitable for profiling.

**Acceptance.** Project nested event or media metadata, preserving record count and field order. Demonstrate optional and required absent fields, a changed source file, invalid list indexes, repeated field names, and refusal to flatten a nested array implicitly.

## R2-03 Rolling-origin forecasting benchmark

TFB evaluates alternative forecasting methods under controlled evaluation strategies, including rolling forecasting, and includes statistical as well as deep methods. Its reported comparisons cover its own datasets and evaluation protocol. AgentML's existing chronological holdout and imputation reports address a different task from forecasting a fixed number of future steps at successive cutoffs. [TFB §§4–5](https://www.vldb.org/pvldb/vol17/p2363-hu.pdf)

**Build.** Add a version-pinned benchmark for last value and seasonal naive on a declared fixed cadence. Use the same forecast windows and actuals for both methods. Record per-window history and observed target timestamps, per-horizon errors, skipped windows, and the source digest. An entity column allows independent histories. Aggregate only windows where both baselines have complete required support.

**Acceptance.** Specify expected horizons for a small repeating series, check seasonal and last-value errors, cover gaps and duplicate observations, and perturb a future value to test that earlier predictions remain unchanged. Recompute a saved benchmark from the same source version. Run a public-data smoke case before claiming that inputs beyond fixtures work.

**Public-data result.** On the first 1,200 hourly UCI Beijing PM2.5 observations, the verified run scored **85 of 98 candidate windows**. With a 24-hour season, six forecast hours and a 12-hour stride, last-value MAE was 13.62 at one hour and 35.21 at six hours. Seasonal-naive MAE was 55.76 and 56.32 on the same windows. The 13 omitted windows lacked complete history or actuals. These are local smoke results under one protocol. The input assumes that a measurement is available at its observation timestamp. [Saved run](forecast-smoke.json) · [Reproducible script](../../../benchmark/run_roadmap_smoke.py) · [Dataset documentation](https://doi.org/10.24432/C5JS49)

## R2-04 Typed temporal graph audit

The graph audit checks a registered node table and a versioned edge table against declared relation endpoint types. It records unknown endpoints, relation and type mismatches, duplicate temporal edges, and seen–seen, seen–new, and new–new counts. History requires both event and availability timestamps to precede the cutoff. The implementation uses observed-history membership as its cohort rule and leaves the paper's seeded withheld-node and negative-sampling experiments as separate evaluations. [Graph audit](../../../studio/graph_audit.py) · [BenchTemp CN2-04](china/wuhan-temporal-graphs.md#cn2-04-benchtemp-for-temporal-graph-evaluation) · [OpenBG CN2-03](china/zhejiang-knowledge-engine.md#cn2-03-openbg-for-typed-business-graph-inputs)

## Further research

The lab dossiers retain longer-term candidates for learned relational or multimodal retrieval, temporal graph models, raw image or audio processing, larger forecasting suites, and richer provenance. Each requires a separate evaluation before adoption.
