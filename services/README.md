# AgentML Studio — Microservices & Domain Harnesses

The `services/` directory contains the **9 FastAPI Microservices** that power **[AgentML Studio](../README.md)**: **7 Industry Domain Harnesses**, a semantic **Domain Router Service**, and the end-to-end **Orchestrator API Gateway**.

All services share the common Pydantic v2 contract layer and deterministic tabular profiler in **[`libs/harness_core/`](../libs/harness_core)**.

---

## 🔌 Microservice Topology & Ports

| Service | Directory | Host Port | Container Port | Core Domain Scope |
| :--- | :--- | :---: | :---: | :--- |
| **1. Banking Harness** | [`banking_harness/`](./banking_harness) | `8001` | `8001` | Credit risk (PD/LGD/EAD), IFRS9/CECL, fraud/AML, monotonic WoE/IV, PSI drift, ECOA/Reg B fair lending, FinCEN structuring. |
| **2. Accounting Harness** | [`accounting_harness/`](./accounting_harness) | `8002` | `8002` | General Ledger (GL) double-entry tie-out, Segregation of Duties (SoD), SOX ICFR, Nigrini 2-digit Benford MAD, fuzzy duplicate payments, 3-way match. |
| **3. Time-Series Harness** | [`timeseries_harness/`](./timeseries_harness) | `8003` | `8003` | Demand forecasting, M5 wide grids, walk-forward CV plans, pure-Python ADF & KPSS stationarity, hierarchical reconciliation, pinball/WIS metrics. |
| **4. E-Commerce Harness** | [`ecommerce_harness/`](./ecommerce_harness) | `8004` | `8004` | Conversion funnels, multi-arm A/B SRM $\chi^2$ checks, CUPED variance reduction, BG/NBD + Gamma-Gamma CLV, bot 2.0 filtering, net-of-returns GMV. |
| **5. Healthcare Harness** | [`healthcare_harness/`](./healthcare_harness) | `8005` | `8005` | HIPAA Safe Harbor 18-identifier screen, ICU/clinical vital sign plausibility, patient-grouped + temporal splits, Brier/ECE calibration, CMS claims upcoding. |
| **6. Supply Chain Harness** | [`supply_chain_harness/`](./supply_chain_harness) | `8006` | `8006` | Stockout demand censorship, reorder points (ROP), OTIF (`early == miss`), cold-chain $2\text{--}8^\circ\text{C}$ excursions, $C_{pk}$ capability, bullwhip ratio, C-MAPSS RUL. |
| **7. HR & People Harness** | [`hr_harness/`](./hr_harness) | `8007` | `8007` | Attrition survival right-censoring, post-termination leakage blockers, Fisher's exact EEOC Disparate Impact Ratio (DIR), NYC LL144 AEDT audit, EU pay gap. |
| **8. Router Service** | [`router_service/`](./router_service) | `8008` | `8000` | Multi-perspective domain affinity classifier, semantic column-tag scorer, and primary/secondary domain router. |
| **9. Orchestrator Service** | [`orchestrator_service/`](./orchestrator_service) | `8009` | `8080` | Unified API Gateway (`/orchestrate`, `/contract/{industry}`, `/verify`) that profiles tables, queries the router & domain harnesses, and compiles agent system prompts. |

---

## 🚀 Running the Services

### Via Docker Compose (All 9 Services)

```bash
docker compose up --build
```

### In-Process (Zero-Network Direct Python Invocation)

All 9 services can also be invoked directly in-process without spinning up HTTP sockets (used by `studio` and the test suite):

```python
from services.orchestrator_service.orchestrator import HarnessOrchestrator, OrchestrationRequest

engine = HarnessOrchestrator()
response = engine.orchestrate(
    OrchestrationRequest(
        dataset_name="loan_tape",
        rows=[
            {"customer_id": "C01", "fico": 710, "dti": 0.28, "recovery_amount": 0.0, "default_flag": 0},
            {"customer_id": "C02", "fico": 580, "dti": 0.49, "recovery_amount": 1200.0, "default_flag": 1},
        ],
    )
)

print("Routed Domain:", response.routing_decision.primary_industry)
print("Failed Quality Gates:", [g.gate_id for g in response.primary_harness.gate_results if not g.passed])
print("Agent Checklist:", response.primary_harness.agent_checklist)
```

---

## 🔍 Key REST Endpoints

Every service exposes `GET /health`. Beyond that:

- **Domain harnesses (`:8001`–`:8007`):** `POST /detect-affinity` (how well a dataset profile fits the domain), `POST /analyze-profile` (quality gates and findings, returns an `AgentHarnessPayload`), `GET /playbooks`.
- **Router (`:8008`):** `POST /profile` (profile raw rows), `POST /route` (pick the industry), `GET /industries`.
- **Orchestrator (`:8009`):** `POST /orchestrate` (alias `POST /analyze`; profile, route, run the harness end to end), `GET /contract/{industry}` (machine-readable JSON Schema contract), `POST /verify` (checks an agent's analysis and split-procedure claims against recomputed evidence: `VERIFIED`, `REJECTED` or `UNVERIFIABLE`), `GET /harnesses`.

The services have no authentication: run them on a trusted network only.
