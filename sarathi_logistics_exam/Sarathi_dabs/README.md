# Databricks Practice Examination — Paper PE-SL-03 (Sarathi Logistics)

## Candidate Information
- **Candidate Name:** Surajit Mondal
- **Candidate ID:** `CE/2026/07/1382`
- **Unity Catalog Name:** `sarathi_exam` *(parameterized across all notebooks and job definitions)*
- **Business Reference Date:** `2026-11-30 23:59 IST` *(passed as a parameter)*

---

## Models Used
- **Large Language Model (LLM):**
  - `system.ai.meta-llama-3-3-70b-instruct` (via `ai_query()` in Task 7)
  - `databricks-meta-llama-3-3-70b-instruct` (via Foundation Model API / Model Serving in Tasks 8 & 9)
- **Embedding Model:** `databricks-gte-large-en` (Delta Sync Vector Search index in Task 8)

---

## Task-to-File Mapping

| Task | Description | Work & Results Files | Key Outputs / Tables |
|---|---|---|---|
| **Task 1 (R1)** | Landing & Raw Ingestion | `src/Setup.ipynb`, `src/bronze.ipynb` | Schemas (`landing`, `bronze`, `silver`, `gold`, `ops`, `ai`), Volumes, raw Bronze tables, `ops.ingestion_log`, row counts & idempotent replay proof |
| **Task 2 (R2)** | Trusted Shipments & Tracking Events | `src/Silver.ipynb` | `silver.shipments`, `silver.shipment_events`, `silver.shipment_status`, quarantine tables, `ops.shipment_quality`, `ops.event_quality`, reconciliation proofs |
| **Task 3 (R3)** | Driver History (SCD Type 2) | `src/Driver_history.ipynb` | `gold.dim_drivers`, `ops.driver_change_audit`, `gold.shipment_events_driver_versions`, run logs & hub delivery attribution |
| **Task 4 (R4)** | Freight, Delivery Performance & Billing | `src/Gold.ipynb` | Star schema (`dim_customers`, `dim_hubs`, `dim_vehicles`, `dim_dates`, `fact_shipments`, `fact_tracking_events`) with PK/FK constraints, `gold.delivery_performance_measures`, `gold.invoice_reconciliation`, rate overlap check |
| **Task 5 (R5)** | Automation (Databricks Asset Bundle) | `databricks.yml`, `resources/Sarathi_Logistics_Job.job.yml`, `src/Quality_gate_&_audit.ipynb` | Dependent multi-task job with parameters, retries, timeouts, 2% event quality gate, `ops.job_run_audit` across runs 1, 2, 3, and 3 (repeat), and Delta table history |
| **Task 6 (R6)** | Delivery Performance Analysis & AI/BI Dashboard | `src/sql.ipynb`, `dashboard/Sarathi_Delivery_Performance.lvdash.json` | Four analytical SQL queries with results and published AI/BI dashboard definition |
| **Task 7 (R7)** | Delivery Exception Intelligence | `src/GenAI_R7.ipynb` | `ai.delivery_exception_extractions`, `ai.exception_note_eval_results`, MLflow evaluation (overall, per-field, English vs. Hinglish), and Task 9 suitability judgement |
| **Task 8 (R8)** | Contract Knowledge Base | `src/GenAI_R8.ipynb` | `ai.contract_chunks`, Delta Sync Vector Search index (`ai.contract_chunks_index`), grounded Q&A assistant with citations, MLflow evaluation on 20 questions, `ai.contract_terms` & `ai.contract_terms_corrections` |
| **Task 9 (R9)** | Late-Delivery Credit Agent | `src/GenAI_R9.ipynb`, `src/credit_agent.py` | Unity Catalog functions (`get_shipment_facts`, `get_shipment_exceptions`, `get_contract_terms`, `calculate_late_credit`), `ai.credit_claim_decisions`, `ai.credit_claim_reference_decisions`, MLflow evaluation & traces, registered UC model (`ai.late_delivery_credit_agent`), and serving endpoint request/response |

---

## Repository Structure
```text
Sarathi_dabs/
├── README.md
├── databricks.yml
├── pyproject.toml
├── resources/
│   └── Sarathi_Logistics_Job.job.yml
├── dashboard/
│   └── Sarathi_Delivery_Performance.lvdash.json
└── src/
    ├── Setup.ipynb
    ├── bronze.ipynb
    ├── Silver.ipynb
    ├── Driver_history.ipynb
    ├── Gold.ipynb
    ├── Quality_gate_&_audit.ipynb
    ├── sql.ipynb
    ├── GenAI_R7.ipynb
    ├── GenAI_R8.ipynb
    ├── GenAI_R9.ipynb
    └── credit_agent.py