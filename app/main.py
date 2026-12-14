import uuid
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.graph.workflow import build_recruitment_graph

app = FastAPI(title="TalentFlow AI — Recruitment Orchestrator")
graph = build_recruitment_graph()


class EvaluationRequest(BaseModel):
    job_description: str
    candidate_resume: str


class ApprovalRequest(BaseModel):
    human_override_notes: Optional[str] = "Approved after manual HR review."


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "TalentFlow AI"}


@app.post("/evaluate")
def start_evaluation(req: EvaluationRequest):
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "thread_id": thread_id,
        "job_description": req.job_description,
        "candidate_resume": req.candidate_resume,
        "candidate_profile": None,
        "skill_gap_report": None,
        "compliance_audit": None,
        "interview_rubric": None,
        "confidence_score": 0.0,
        "requires_human_review": False,
        "human_override_notes": None,
        "is_approved": False,
        "execution_logs": [],
    }

    graph.invoke(initial_state, config=config)
    snapshot = graph.get_state(config)

    status = "PAUSED_FOR_HITL" if snapshot.next else "COMPLETED"
    return {
        "thread_id": thread_id,
        "status": status,
        "next_node": list(snapshot.next),
        "state": snapshot.values,
    }


@app.post("/approve/{thread_id}")
def approve_and_resume(thread_id: str, req: ApprovalRequest):
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)

    if not snapshot.values:
        raise HTTPException(status_code=404, detail="Thread ID not found")
    if not snapshot.next:
        return {"thread_id": thread_id, "status": "ALREADY_COMPLETED", "state": snapshot.values}

    graph.update_state(config, {"human_override_notes": req.human_override_notes})
    graph.invoke(None, config=config)

    final_snapshot = graph.get_state(config)
    return {
        "thread_id": thread_id,
        "status": "COMPLETED",
        "state": final_snapshot.values,
    }