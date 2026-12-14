# 🛡️ SAFEGUARD AI – Mental Wellness Crisis Response SOP Pipeline

A multi-agent, SOP-driven, human-in-the-loop **workflow demonstration** built with Python, LangGraph, FastAPI, Streamlit, SQLite and local RAG.

> **DEMONSTRATION SYSTEM.** SAFEGUARD AI is not a medical device, diagnostic tool, or approved clinical protocol. It does not diagnose, recommend medication, or contact real people or emergency services. The bundled SOPs are demonstration procedures. Do not enter real personal information.
> If you or someone you know is in immediate danger, contact your local emergency services (e.g. 112 in India/EU, 911 in the US).

## Overview
A simulated message flows through seven agents: it is validated, assessed for safety signals by **deterministic rules (authoritative) plus optional advisory LLM analysis**, matched to SOP sections, mapped to a LOW / MODERATE / HIGH / CRITICAL workflow, answered with a guardrailed supportive message, escalated to a human review queue when needed, and fully audited.

**Mock Mode is ON by default**: no API key, no network, deterministic outputs, simulated escalation only.

## Architecture
```mermaid
flowchart TD
  U[Message] --> I[Intake Agent]
  I --> R[Risk Assessment Agent<br/>rules + advisory LLM]
  R --> S[SOP Retrieval Agent<br/>RAG]
  S --> D[Decision Agent<br/>deterministic policy]
  D -- CRITICAL --> X[Urgent safety step]
  D -- other --> G[Response Agent<br/>guardrails]
  X --> G
  G -- review needed --> E[Human Escalation Agent]
  E --> H[[Human review checkpoint]]
  G -- LOW --> F[Finalize]
  H --> F
  I -. error .-> FB[Conservative fallback]
  R -. error .-> FB
  S -. error .-> FB
  D -. error .-> FB
  G -. error .-> FB
  E -. error .-> FB
  A[(SQLite: cases, reviews, audit, state)]
  I & R & S & D & G & E & F -.-> A
```
Every node persists workflow state to SQLite and writes an audit entry. `backend/services.py` is the shared service layer used by both FastAPI and the Streamlit dashboard. (The dashboard calls it in-process; it does not go through HTTP.)

## Agents
| Agent | Module | Responsibility |
|---|---|---|
| Intake | `agents/intake_agent.py` | Validate/sanitise input, redact emails/phones, case ID `SG-YYYYMMDD-XXXXXXXX`, optional context + consent |
| Risk Assessment | `agents/risk_agent.py` | `safety/rules.py` (authoritative) + LLM advice; structured level/signals/confidence/explanation; ambiguity raises level and flags uncertainty |
| SOP Retrieval | `agents/sop_agent.py` | Semantic search over chunked SOPs with source + section; on failure returns **no** SOP and forces human review |
| Decision | `agents/decision_agent.py` | Policy table per level; uncertainty/LLM failure/SOP failure ⇒ human review, never lower urgency |
| Response | `agents/response_agent.py` | Empathetic reply; CRITICAL uses a fixed safety-first template; other text passes `safety/guardrails.py`; resources only from `data/resources.json` |
| Human Escalation | `agents/escalation_agent.py` | Review cases + state machine (pending → approved/rejected → resolved); simulated notification only |
| Audit | `agents/audit_agent.py` | Per-stage entries (agent, action, reason, status, timestamp, SOP refs); raw message text is never logged |

## Safety design
- **Rules override the LLM.** `merge_levels` lets an LLM raise urgency but never lower it; its confidence score is ignored for that purpose (tested).
- LLM failure ⇒ rules alone decide, uncertainty is flagged, human review is requested.
- Response guardrails block medication terms, diagnosis phrasing, unsupported promises, dismissive wording and any phone number/URL not in the verified resource list; blocked text is replaced with a template.
- The system never contacts anyone externally. In Mock Mode the escalation notification is explicitly labelled `[MOCK]`.
- Privacy: PII redaction at intake; by default only a message **hash and length** are stored (`STORE_MESSAGE_EXCERPT=false`); configurable retention (`RETENTION_DAYS`, purged at start-up; ≤0 disables).
- **Resources:** `data/resources.json` (112, 911, 988, Tele-MANAS 14416, Crisis Text Line) must be re-verified against official sources before any real use.

## Technology stack
Python 3.11+ (developed on 3.12), LangGraph, FastAPI, Pydantic v2, SQLite, Streamlit, NumPy, pytest. Retrieval uses a deterministic offline **hashing embedder** with exact cosine search by default; FAISS (if installed) and `sentence-transformers` (`EMBEDDING_BACKEND=sentence-transformers`) are optional.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional
```

## Configuration (`.env`)
See `.env.example`. Key settings: `MOCK_MODE` (default `true`), `DB_PATH`, `RETENTION_DAYS`, `STORE_MESSAGE_EXCERPT`, `EMBEDDING_BACKEND`, `LLM_API_KEY/LLM_BASE_URL/LLM_MODEL` (optional, any OpenAI-compatible endpoint such as Groq).

## Mock Mode
Default and requires nothing. The dashboard shows a yellow **MOCK MODE** badge on every page. Turning Mock Mode off requires `LLM_API_KEY`; without it the app refuses (API returns 400, dashboard shows an error) rather than silently pretending. Ten synthetic scenarios in `data/scenarios.json` each define an expected level, review requirement and workflow path.

## Running
```bash
streamlit run app.py                         # dashboard  → http://localhost:8501
uvicorn backend.main:app --reload            # API        → http://localhost:8000/docs
python scripts/evaluate.py                   # writes reports/evaluation_report.md
```
Dashboard pages: Dashboard · New Assessment · Risk Analysis · Human Review · Audit Logs · Test Scenarios.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, defaults, disclaimer |
| POST | `/api/assess` | Run workflow. Body: `message` (1–2000 chars), `context?`, `consent_to_review?`, `scenario_id?`, `mock_mode?` |
| GET | `/api/cases` | List cases (`limit`, `level`) |
| GET | `/api/cases/{case_id}` | Case detail + full result + review |
| GET | `/api/reviews/pending` | Pending reviews (most urgent first) |
| POST | `/api/reviews/{case_id}/decision` | `{"action": "approve|reject|resolve", "reviewer_note", "reviewer_id"}`; 404 unknown, 409 invalid transition |
| GET | `/api/audit/{case_id}` | Ordered audit trail |
| GET | `/api/scenarios` | Predefined scenarios |

```bash
curl -X POST localhost:8000/api/assess -H 'content-type: application/json' \
  -d '{"message":"I feel really lonely lately"}'
```

## Tests
```bash
pytest -q
```
86 tests cover: all four categories, critical detection, ambiguity, negation, LLM failure and LLM-says-LOW-on-critical, SOP retrieval failure, node-error fallback, human escalation and state transitions, audit contents (no raw text), Mock Mode isolation (network blocked), determinism, retention, API validation/errors, end-to-end scenarios, and headless Streamlit page rendering.

## Evaluation and limitations
`reports/evaluation_report.md` compares expected vs actual outcomes for the ten scenarios (10/10 in Mock Mode). **This validates software behaviour, not clinical effectiveness.** The scenarios and rules were written together, so passing is expected and no detection accuracy is claimed.

Known limitations: regex rules miss indirect/novel phrasing (a test pins one example) and deliberately over-flag negated phrases; English only; the mock LLM is a simple lexicon; the real LLM provider, sentence-transformers and FAISS paths were not exercised by automated tests; workflow state JSON contains the PII-redacted message (it is purged with the case by retention); resource numbers need periodic verification; not clinically reviewed.

## Sample screenshots
_Not included. Run the dashboard and add captures here (`docs/screenshots/`)._
