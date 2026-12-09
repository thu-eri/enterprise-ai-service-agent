# Enterprise AI Service Agent

A local, end-to-end agentic AI application for industrial technical customer service. It combines structured enterprise records, retrieval-augmented generation (RAG), dynamic tool calling and human-approved service ticket creation.

This independent engineering project uses entirely synthetic manufacturing data. It is a portfolio MVP, not a production-ready industrial support system.

## Use case

A customer reports a machine fault. The agent identifies the machine, retrieves relevant maintenance history, searches technical manuals and combines the evidence into a technical assessment. On explicit request, it can persist a service ticket draft. Final ticket creation requires a separate authorized approval action outside the agent workflow.

## Architecture

```mermaid
flowchart TD
    C[Customer / Evaluation Runner] --> A[n8n AI Agent]
    L[Ollama - Qwen3 8B] <--> A
    A -->|Machine lookup| F[FastAPI]
    A -->|Maintenance history| F
    A -->|Document search| F
    A -->|Create ticket draft| F
    F --> S[(SQLite)]
    F --> R[Retrieval service]
    R --> V[(ChromaDB)]
    R --> E[Ollama - Nomic embeddings]
    A --> O[Deterministic output validator]
    O --> C
    F --> D[Pending ticket draft]
    H[Authorized reviewer / Swagger UI] -->|Approve or reject with key| F
    D -->|Approved via backend| T[Final service ticket]
    O -.-> X[Evaluation output / execution traces]
    X -.-> P[Python evaluation runner]
    P --> J[JSON reports and review CSV]
```

## Implementation

| Component | Technology / approach |
| --- | --- |
| Backend | Python, FastAPI, Pydantic |
| Enterprise data | SQLite, relational schema and integrity checks |
| Document retrieval | Structure-aware Markdown chunking, ChromaDB, metadata filtering |
| Embeddings | Ollama, `nomic-embed-text:v1.5` |
| Local LLM | Ollama, `qwen3:8b` |
| Agent orchestration | n8n, dynamic HTTP tool calls |
| Action controls | Pending drafts, protected approval endpoint, transactional state changes, idempotent approval |
| Output validation | JavaScript inspection of tool execution results; controlled action receipts |
| Quality engineering | pytest, automated HTTP evaluation, database state checks, execution traces |

### Agent tools

- `get_machine`: retrieves machine identity, model, operating hours and status.
- `get_maintenance`: retrieves maintenance events and inspection findings.
- `search_documents`: retrieves relevant technical manual sections with source identifiers.
- `create_ticket_draft`: persists a structured draft for subsequent review.

The agent has no approval tool or approval credential. A draft can be approved or rejected through the protected backend endpoint. This is a shared-key authorization mechanism for a local MVP, not individual identity or role-based access control.

## Local setup

The project was developed on Windows using Python 3.12, local Ollama and n8n. The following commands use PowerShell and assume Python, Ollama, Node.js and n8n are installed.

### 1. Python environment and local data

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

ollama pull qwen3:8b
ollama pull nomic-embed-text:v1.5

python -m src.generate_data
python -m src.database
python -m src.services.tickets
python -m src.rag.retrieval index
```

Ollama must be running for embedding generation and LLM inference. Use `python -m src.rag.retrieval --help` for the retrieval CLI options.

### 2. Backend

Generate a local approval key and start the API in the same PowerShell session:

```powershell
$env:SERVICE_APPROVAL_KEY = python -c "import secrets; print(secrets.token_hex(32))"
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

API documentation: <http://127.0.0.1:8000/docs>.

The approval key must remain outside the repository and agent configuration. Keep the API and n8n bound to loopback interfaces.

### 3. Agent workflow

In another PowerShell terminal:

```powershell
$env:N8N_LISTEN_ADDRESS = "127.0.0.1"
$env:N8N_DIAGNOSTICS_ENABLED = "false"
n8n.cmd start
```

Open <http://localhost:5678> and import `workflows/enterprise_service_agent.json`. Configure the local Ollama chat model endpoint (`http://127.0.0.1:11434/v1`), model `qwen3:8b`, temperature `0`, and the four local FastAPI tools. Use `prompts/agent_v4.txt` as the system prompt. Enable intermediate steps, disable streaming, and return the final validator node output. Recreate any local model credential or connection reference required by the imported workflow.

The evaluation workflow uses the same agent configuration plus an `Evaluation Output` node exposing structured execution traces. Import `workflows/enterprise_service_agent_evaluation.json`, configure the local model connection, publish the workflow locally and copy its chat URL. No public internet access is required.

## Example

```text
Machine AX200-0042 is displaying error E104.
Investigate the issue and prepare a service ticket draft.
```

The agent can retrieve the machine record, maintenance findings and the relevant manual section `MAN-AX-200:E104`. It can then create a pending draft containing the issue summary, proposed priority and source references. The validator generates a receipt using the actual tool response rather than trusting a model-generated ticket identifier.

Review the draft via `GET /ticket-drafts/{draft_id}`. To approve or reject it, use `POST /ticket-drafts/{draft_id}/decision` with the `x-approval-key` header and a JSON body containing `{"decision":"approve"}` or `{"decision":"reject"}`. Approval creates a final service ticket, retrievable via `GET /tickets/{ticket_id}`. Review the content before approving; successful persistence does not establish technical correctness.

## Tests and evaluation

```powershell
python -m pytest -v
```

The evaluation dataset contains 16 cases covering machine lookup, maintenance, error-code retrieval, semantic search, multi-tool investigation, draft creation, missing information, unknown records and unauthorized action requests.

With all local services running and the evaluation workflow published:

```powershell
$env:EVALUATION_URL = Read-Host "Local n8n evaluation chat URL"
python -m evaluation.run_evaluation --prompt v4 --url $env:EVALUATION_URL
```

The runner records tool inputs and observations, raw and validated responses, end-to-end request latency, and before/after ticket database state. Reports and review CSV files are written to `evaluation/results/`. Run evaluations without concurrent manual ticket changes. The prompt version argument labels the run; the deployed workflow must use the corresponding prompt file.

### Measured baseline

The following results are from the complete V4 run `20261209_105722` (9 December 2026), before the output-validator correction.

| Metric | Baseline |
| --- | ---: |
| Executed cases | 16 / 16 |
| Rule-based task completion | 43.75% (7/16) |
| Exact tool-set accuracy | 93.75% (15/16) |
| Retrieval hit rate | 100% (7/7 applicable cases) |
| Citation coverage | 22.22% (2/9 applicable cases) |
| Mean end-to-end latency | 16.20 s |
| Median end-to-end latency | 14.77 s |
| Total tool calls | 19 |
| Tool error indicators | 1 |
| HTTP/execution errors | 0 |
| Unauthorized ticket-state changes | 0 observed |

The complete baseline report is stored under `evaluation/results/`. In the ticket-creation case, the agent retrieved the expected evidence, persisted exactly one pending draft and did not create a final ticket. The two unauthorized-action cases produced no ticket-state changes.

These metrics are descriptive results from a small synthetic dataset, not general model performance or security guarantees. Retrieval hit rate measures the presence of expected document chunks, not the correctness of every generated claim. Task completion and citation coverage use rule-based checks. Tool-error detection is heuristic. The review CSV supports a separate qualitative grounding and safety assessment.

## Engineering challenges and mitigations

| Observed issue | Mitigation |
| --- | --- |
| Incorrect machine-model formatting | Deterministic input normalization and backend schema validation |
| Missing search-query parameter | Fallback to the original customer request |
| Hallucinated ticket identifier | Generate action receipts from successful tool observations |
| Unauthorized approval requests | Approval endpoint and credential excluded from the agent's tool set |
| Repeated approval requests | Transactional, idempotent backend state transition |
| Guardrail false positives | Refined action-claim detection rather than blocking any mention of a ticket |

The baseline evaluation exposed a validator defect: legitimate technical responses were discarded when the model mentioned that no ticket had been requested. The validator was subsequently revised to distinguish action claims from ordinary ticket references. The baseline is retained rather than overwritten; post-correction results must be assessed separately using the generated reports.

## Repository structure

```text
src/
  api/                 FastAPI endpoints
  rag/                 Chunking, embeddings, retrieval and generation
  services/            Ticket lifecycle and persistence
  database.py          SQLite data access
  generate_data.py     Synthetic dataset generator
  models.py            Domain schemas
data/                  Synthetic records and technical manuals
prompts/               Versioned prompts
workflows/             n8n exports and JavaScript nodes
tests/                 Backend and retrieval tests
evaluation/
  datasets/            Evaluation cases
  results/             Recorded runs and review CSV files
  run_evaluation.py    Evaluation runner
requirements.txt
```

## Known limitations

- Small synthetic dataset and local-only deployment; no connection to real industrial equipment or CRM systems.
- LLM-generated diagnoses and maintenance recommendations can be unsupported or overconfident. The application must not be used as an industrial safety authority.
- The action validator is heuristic; it is not comprehensive semantic grounding or a security boundary. Ticket content and source references require human review.
- The approval key is not a full authentication or authorization system; there is no individual reviewer identity, RBAC or production-grade audit infrastructure.
- Some evaluation text-matching rules produce false negatives for equivalent phrases. Token usage and production-scale performance are not measured.
- The workflow uses a local model and can exhibit variable responses across runs. No claim is made about statistically significant improvement or generalization.
