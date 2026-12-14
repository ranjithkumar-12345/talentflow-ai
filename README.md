# TalentFlow AI — Stateful Recruitment & Interview Orchestration Agent

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agents-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Google Gemini](https://img.shields.io/badge/Gemini-2.5--Flash-orange.svg)](https://ai.google.dev)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Store-yellow.svg)](https://github.com/facebookresearch/faiss)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A stateful, multi-agent recruitment and talent intelligence system built with **LangGraph**, **FastAPI**, **Google Gemini**, **FAISS**, and **SQLite** checkpointing. Features deterministic Pydantic v2 resume parsing, semantic competency matching, automated HR/DEI compliance auditing, **Human-in-the-Loop (HITL)** interrupts, and tailored STAR interview rubric generation with a **Streamlit Frontend**.

---

## Key Features

- **Stateful LangGraph Orchestration** — Cyclic `StateGraph` workflow across 5 specialized nodes (`intake_parser`, `semantic_matcher`, `compliance_auditor`, `human_review`, `rubric_generator`).
- **Human-in-the-Loop (HITL) Checkpointing** — Uses `SqliteSaver` and `interrupt_before=["human_review"]` to pause execution on low confidence (`< 0.75`) or HR compliance flags, allowing recruiters to inspect state and inject override notes.
- **HR & DEI Compliance Auditor** — Automatically flags age/gender-coded phrasing (e.g., *"digital native"*, *"recent grad only"*) and unnecessary credential inflation against internal fair-hiring policies.
- **FAISS Semantic Matching** — Retrieves internal role competency benchmarks using `gemini-embedding-001` and L2-normalized inner-product similarity (`IndexFlatIP`).
- **Deterministic Pydantic v2 Schemas** — Enforces structured JSON outputs (`CandidateProfile`, `SkillGapReport`, `ComplianceAudit`, `InterviewRubric`) at every LLM boundary.
- **Streamlit Recruiter Dashboard** — Interactive UI displaying real-time match scores, compliance flags, HITL approval controls, and node-by-node execution logs.
- **Automated Pytest Suite** — Verifies conditional edge routing, checkpoint pausing, and state resumption without burning API quota.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                  STREAMLIT FRONTEND                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │ JD/Resume│  │  Scores  │  │   HITL   │  │  STAR    │  │
│  │  Input   │  │ & Audit  │  │ Override │  │  Rubric  │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  │
└─────────────────────────┬───────────────────────────────────┘
                          │ HTTP REST (JSON)
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                    FASTAPI BACKEND                          │
│  ┌──────────────┐   ┌────────────────────┐   ┌──────────┐  │
│  │  /evaluate   │   │/approve/{thread_id}│   │ /health  │  │
│  └──────────────┘   └────────────────────┘   └──────────┘  │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│               LANGGRAPH STATE MACHINE                       │
│                                                             │
│  ┌──────────────┐   ┌──────────────┐   ┌────────────────┐  │
│  │Intake Parser │──▶│Semantic Match│──▶│Compliance Audit│  │
│  └──────────────┘   └──────┬───────┘   └───────┬────────┘  │
│                            │                   │           │
│                            ▼                   ▼           │
│                     ┌─────────────┐     ┌──────────────┐   │
│                     │    FAISS    │     │  HITL Gate   │   │
│                     │(Benchmarks) │     │(<0.75 / Flag)│   │
│                     └─────────────┘     └──────┬───────┘   │
│                                                │           │
│                     ┌─────────────┐     ┌──────▼───────┐   │
│                     │SQLite State │◀───▶│Human Review  │   │
│                     │Checkpointer │     │(Interrupt)   │   │
│                     └─────────────┘     └──────┬───────┘   │
│                                                │           │
│                                                ▼           │
│                                         ┌──────────────┐   │
│                                         │STAR Rubric   │   │
│                                         │Generator     │   │
│                                         └──────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Agent Orchestration** | LangGraph (`StateGraph`, `SqliteSaver`), LangChain Core |
| **LLM & Embeddings** | Google Gemini (`gemini-2.5-flash` / `gemini-3.5-flash-lite`), `gemini-embedding-001` |
| **Vector Store** | FAISS (`IndexFlatIP`), NumPy |
| **Backend & Validation** | FastAPI, Uvicorn, Pydantic v2 |
| **Frontend** | Streamlit |
| **Persistence** | SQLite (LangGraph Checkpoint Store) |
| **Testing** | Pytest (`unittest.mock`) |

---

## Project Structure

```text
talentflow-ai/
├── app/
│   ├── __init__.py
│   ├── config.py                # Environment & path configuration
│   ├── main.py                  # FastAPI entry point & HITL endpoints
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── state.py             # Pydantic v2 models & RecruitmentState
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── nodes.py             # 5 graph nodes with structured Gemini calls
│   │   └── workflow.py          # StateGraph compilation & conditional edges
│   └── rag/
│       ├── __init__.py
│       └── vector_store.py      # FAISS index & role benchmark retrieval
├── ui/
│   └── dashboard.py             # Streamlit recruiter UI & state trace viewer
├── tests/
│   ├── __init__.py
│   └── test_graph_routing.py    # Unit tests for HITL pause & state resume
├── data/                        # Local SQLite checkpoint database (gitignored)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup & Installation

### 1. Clone Repository

```bash
git clone [https://github.com/ranjithkumar-12345/talentflow-ai.git](https://github.com/ranjithkumar-12345/talentflow-ai.git)
cd talentflow-ai
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv

# Windows:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create `.env` file in root:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 5. Run Backend Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Server: `http://127.0.0.1:8000`

### 6. Run Frontend (New Terminal)

```bash
source venv/bin/activate
streamlit run ui/dashboard.py --server.port 8501
```

Frontend: `http://localhost:8501`

---

## API Endpoints

| Method | Endpoint | Description | HITL State |
|--------|----------|-------------|------------|
| GET | `/health` | Service health check | Stateless |
| POST | `/evaluate` | Runs graph for JD + Resume; returns `COMPLETED` or `PAUSED_FOR_HITL` | Creates `thread_id` |
| POST | `/approve/{thread_id}` | Injects recruiter override notes and resumes rubric generation | Resumes checkpoint |

---

## Example Usage

### Start Candidate Evaluation

**Request:**
```json
POST /evaluate
{
  "job_description": "Looking for an AI Engineer (0-2 yrs) skilled in Python, FastAPI, RAG, and LangGraph.",
  "candidate_resume": "Ranjith Kumar — B.Tech Mechanical, MBA HRM. Built Production RAG Assistant (FastAPI, FAISS, Gemini, Docker)."
}
```

**Response (Paused at HITL Gate):**
```json
{
  "thread_id": "a1b2c3d4",
  "status": "PAUSED_FOR_HITL",
  "next_node": ["human_review"],
  "state": {
    "confidence_score": 0.72,
    "requires_human_review": true,
    "compliance_audit": {
      "has_flags": false,
      "flags": [],
      "recommended_remediation": "None"
    }
  }
}
```

### Approve & Resume Checkpoint

**Request:**
```json
POST /approve/a1b2c3d4
{
  "human_override_notes": "Approve candidate; probe LangGraph state persistence and SQL fundamentals."
}
```

---

## Testing

Run all tests:

```bash
python -m pytest -v
```

**Test Results:**
- Verified conditional routing on low-confidence / compliance-flagged states
- Verified `interrupt_before=["human_review"]` SQLite checkpoint persistence
- Verified `update_state()` recruiter override injection and clean graph completion

---

## Frontend (Streamlit)

| Feature | Description |
|---------|-------------|
| **JD & Resume Editor** | Side-by-side input for job requirements and candidate background |
| **Live Metrics** | Displays Semantic Match Score, Compliance Flags count, and HITL trigger status |
| **HITL Override Panel** | Appears automatically when paused, allowing recruiter notes before rubric generation |
| **Execution Trace** | Renders sequential LangGraph node logs for full auditability |

---

## Swagger UI Testing

1. Open `http://127.0.0.1:8000/docs`
2. Run `POST /evaluate` with a sample Job Description and Resume
3. Copy the returned `thread_id`
4. If status is `PAUSED_FOR_HITL`, run `POST /approve/{thread_id}` with recruiter notes to generate the final STAR interview rubric

---

## License

Distributed under the MIT License. See `LICENSE` for more information.

---

## Contact

- **GitHub:** [@ranjithkumar-12345](https://github.com/ranjithkumar-12345)
- **LinkedIn:** [ranjithkumar180205](https://linkedin.com/in/ranjithkumar180205)

---

> **Built using LangGraph, FastAPI, Google Gemini, FAISS, and Streamlit**