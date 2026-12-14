import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="TalentFlow AI", layout="wide")
st.title("TalentFlow AI — Multi-Agent Recruitment Orchestrator")
st.caption("LangGraph Stateful Workflow • HR Compliance Auditor • HITL Checkpointing")

col1, col2 = st.columns(2)
with col1:
    jd_input = st.text_area(
        "Job Description",
        height=220,
        value="Looking for an AI Engineer (0-2 yrs) skilled in Python, FastAPI, RAG, and LangGraph. "
              "Strong system design fundamentals required.",
    )
with col2:
    resume_input = st.text_area(
        "Candidate Resume",
        height=220,
        value="Ranjith Kumar — B.Tech Mechanical, MBA HRM. Built Production RAG Assistant (FastAPI, "
              "FAISS, Gemini, Docker), LLM Evaluation Platform, and DataGuard AI.",
    )

if st.button("Run Agentic Evaluation", type="primary"):
    with st.spinner("Executing LangGraph nodes..."):
        res = requests.post(
            f"{API_URL}/evaluate",
            json={"job_description": jd_input, "candidate_resume": resume_input},
        )
        st.session_state["result"] = res.json()

if "result" in st.session_state:
    data = st.session_state["result"]
    state = data["state"]

    st.divider()
    st.subheader(f"Execution Status: `{data['status']}` (Thread: `{data['thread_id']}`)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Semantic Match Score", f"{state['confidence_score']:.2f}")
    m2.metric("Compliance Flags", len(state["compliance_audit"]["flags"]))
    m3.metric("HITL Required", str(state["requires_human_review"]))

    with st.expander("1. Parsed Candidate Profile & Skill Gap Analysis", expanded=True):
        st.json(state["candidate_profile"])
        st.json(state["skill_gap_report"])

    with st.expander("2. HR Compliance & DEI Audit", expanded=True):
        st.json(state["compliance_audit"])

    if data["status"] == "PAUSED_FOR_HITL":
        st.warning("Graph paused at `interrupt_before=['human_review']`. Recruiter approval required.")
        notes = st.text_input(
            "Recruiter Override / Interview Focus Notes",
            value="Approve candidate; probe LangGraph state management and SQL fundamentals.",
        )
        if st.button("Approve & Generate Interview Rubric"):
            res = requests.post(
                f"{API_URL}/approve/{data['thread_id']}",
                json={"human_override_notes": notes},
            )
            st.session_state["result"] = res.json()
            st.rerun()

    if state.get("interview_rubric"):
        st.success("Tailored STAR Interview Rubric Generated")
        st.json(state["interview_rubric"])

    st.subheader("LangGraph State Execution Trace")
    for log in state["execution_logs"]:
        st.code(log)