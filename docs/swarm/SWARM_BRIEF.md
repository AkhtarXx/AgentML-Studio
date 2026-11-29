# SWARM BRIEF — SOTA Dataset Benchmark Mission (Shared Context for All Agents)

## Mission
Make this Multi-Industry AI Agent Data Analysis Harness **state of the art** by benchmarking it against **100+ high-industry datasets** (modeled on real Kaggle competitions, UCI datasets, and enterprise schemas), finding every weakness, and fixing it.

The repo already has SOTA mini-suites (`tests/test_sota_*.py`, ~105 tiny 4-row datasets). Our swarm adds **NEW, richer benchmark datasets** (8+ rows, 8+ realistic columns each), with **ground-truth expectations including flaw-injection detection** (leakage columns, PHI, imbalance, impossible values, etc. — the harness MUST catch them, not just route).

## Architecture (read code before writing tests)
- `libs/harness_core/models.py` — Pydantic v2 contracts: `DatasetProfile`, `AgentHarnessPayload` (fields: `what_is_critical`, `what_to_ignore`, `analysis_angles`, `quality_gates`, `gate_results`, `competition_insights`, `real_data_findings`, `step_by_step_workflow`, `system_prompt_directive`), `GateCheckResult(passed, severity, details, affected_columns)`, `DomainFinding`.
- `libs/harness_core/profiler.py` — `profile_tabular_data(...)` builds `DatasetProfile` from rows.
- `libs/harness_core/base_harness.py` — `BaseIndustryHarness.build_harness_payload()` compiles everything.
- `libs/harness_core/sota_stats.py` — cross-domain statistical findings.
- `services/<domain>_harness/harness.py` + `playbooks.py` — domain logic (affinity, sub-domains, gates, findings).
- `services/router_service/classifier.py` — keyword-affinity domain router.
- `services/orchestrator_service/orchestrator.py` — `HarnessOrchestrator` + `OrchestrationRequest` (fields: `dataset_name`, `industry`, `sub_domain`, `rows`/`sample_rows`, ...). Reference usage: `tests/test_sota_banking_ecommerce_30.py`.
- `docs/research/*.md` — competition playbooks per domain (great source for realistic datasets & gates).

## STRICT OWNERSHIP RULES (prevents agent collisions)
1. You may ONLY edit files inside YOUR assigned domain service directory (`services/<your_domain>_harness/**`) and create YOUR OWN new files:
   - `tests/test_swarm_<your_domain>.py` (new benchmark test file)
   - `benchmark/results/<your_domain>.json` (machine-readable results)
   - `benchmark/results/<your_domain>_report.md` (human report)
2. **NEVER** edit: `libs/**`, `services/router_service/**`, `services/orchestrator_service/**`, other domains' `services/**`, existing tests (`tests/test_*.py`), `pyproject.toml`, `README.md`, `docker-compose.yml`. If a fix requires those, log it under `core_change_requests` in your JSON/report instead.
3. Do NOT run `pip install` anything. Available: Python 3.11, pydantic, fastapi, httpx, numpy, pytest. **NO pandas/scikit** — pure Python dicts/lists (+numpy if needed).
4. Do NOT use git. Do NOT delete others' files.
5. Run ONLY your own test file (avoid cache conflicts): `python -m pytest -p no:cacheprovider -q tests/test_swarm_<your_domain>.py` from `AgentML-Studio`. You may READ anything.

## Benchmark dataset requirements (15 per domain agent)
For each of your 15 datasets:
- **Name** it after the REAL famous dataset/competition it models (e.g., `amex_credit_default`, `m5_walmart_demand`, `ibm_hr_attrition`, `enron_gl_forensic`).
- **Realistic schema**: 8–14 columns, 8–20 rows, plausible values & column names (camelCase/snake_case as in the real dataset).
- **Ground truth**: `expected_industry`, `expected_sub_domain`, plus **expected harness behaviors**:
  - routing: orchestrator must route to your domain (and your harness affinity must beat others),
  - sub-domain detection must match,
  - flaw detection: for datasets with injected flaws, assert the harness ACTUALLY flags it — e.g., leakage column appears in `what_to_ignore` (or a blocker gate fails / `real_data_findings` entry), impossible values trigger the right gate/finding. If the harness misses it → that's a BUG: fix your domain service code; if unfixable without core changes → mark test `@pytest.mark.xfail(reason=...)` and log it.
- Use the orchestrator end-to-end like `tests/test_sota_banking_ecommerce_30.py` does, but with **behavioral assertions**, not just routing (check gates, findings, what_to_ignore matched columns).

## Result JSON schema (`benchmark/results/<your_domain>.json`)
```json
{
  "domain": "<your_domain>",
  "agent": "<your_agent_name>",
  "datasets": [
    {"name": "...", "modeled_after": "...", "rows": 12, "cols": 10,
     "expected_sub_domain": "...", "flaw_injected": "...",
     "expected_detection": "...", "detected": true, "notes": "..."}
  ],
  "totals": {"datasets": 15, "assertions": 0, "passed": 0, "xfail": 0},
  "accuracy": {"routing": 1.0, "sub_domain": 0.93, "flaw_detection_recall": 0.8},
  "bugs_fixed": [{"file": "...", "description": "..."}],
  "core_change_requests": ["..."],
  "remaining_gaps": ["..."],
  "sota_recommendations": ["..."]
}
```

## Quality bar (this is what makes it SOTA)
- Datasets must be **individually distinct** (different sub-domains, different famous sources, different flaw types).
- Flaw coverage per domain (rotate across datasets): target/label leakage, ID/high-cardinality noise, class imbalance, temporal leakage, impossible physiological/physical values, missing-value patterns, unit-of-measure mix, duplicate/entity grouping violations, PII/PHI, censoring, zero-inflation, etc. — whichever apply to your domain.
- Every bug you find: fix it in YOUR domain code (surgical, backward-compatible edits; keep existing tests passing conceptually — your edit must not break the domain's existing test files; you may run them read-only if quick).
- Final message: concise summary (datasets built, assertions, bugs fixed, recall numbers, core requests, top 3 remaining gaps).
