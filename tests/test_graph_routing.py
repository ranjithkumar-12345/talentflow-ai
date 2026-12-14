from unittest.mock import patch
from app.graph.workflow import build_recruitment_graph
from app.schemas.state import (
    CandidateProfile,
    SkillGapReport,
    ComplianceAudit,
    InterviewRubric,
)


def _mock_state():
    return {
        "thread_id": "test_1",
        "job_description": "AI Engineer with Python and FastAPI",
        "candidate_resume": "Python, FastAPI, RAG developer",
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


@patch("app.graph.nodes.rubric_generator_node")
@patch("app.graph.nodes.compliance_auditor_node")
@patch("app.graph.nodes.semantic_matcher_node")
@patch("app.graph.nodes.intake_parser_node")
def test_hitl_interrupt_and_resume(mock_parse, mock_match, mock_audit, mock_rubric, tmp_path):
    mock_parse.return_value = {
        "candidate_profile": CandidateProfile(
            full_name="Test User",
            total_experience_years=1.0,
            core_skills=["Python"],
            education_summary="B.Tech",
            recent_role_impact="Built RAG app",
        ).model_dump(),
        "execution_logs": ["parsed"],
    }
    mock_match.return_value = {
        "skill_gap_report": SkillGapReport(
            match_score=0.60,
            matched_competencies=["Python"],
            missing_skills=["LangGraph"],
            reasoning="Needs agent orchestration experience",
        ).model_dump(),
        "confidence_score": 0.60,
        "execution_logs": ["matched"],
    }
    mock_audit.return_value = {
        "compliance_audit": ComplianceAudit(has_flags=False).model_dump(),
        "requires_human_review": True,
        "execution_logs": ["audited"],
    }
    mock_rubric.return_value = {
        "interview_rubric": InterviewRubric(
            behavioral_questions=["Tell me about a system you debugged."],
            technical_prompts=["Design a stateful agent."],
            scoring_anchors={"Strong Hire": "Clear state design"},
        ).model_dump(),
        "execution_logs": ["rubric_done"],
    }

    db_file = str(tmp_path / "test_checkpoints.db")
    graph = build_recruitment_graph(db_path=db_file)
    config = {"configurable": {"thread_id": "t_hitl"}}

    graph.invoke(_mock_state(), config=config)
    snap = graph.get_state(config)
    assert snap.next == ("human_review",)

    graph.update_state(config, {"human_override_notes": "Proceed to interview"})
    graph.invoke(None, config=config)
    final_snap = graph.get_state(config)
    assert final_snap.next == ()
    assert final_snap.values["is_approved"] is True
    assert final_snap.values["interview_rubric"] is not None