from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.schemas.state import (
    RecruitmentState,
    CandidateProfile,
    SkillGapReport,
    ComplianceAudit,
    InterviewRubric,
)
from app.rag.vector_store import query_role_benchmarks


def get_llm():
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=0.1,
    )


def intake_parser_node(state: RecruitmentState) -> dict:
    llm = get_llm().with_structured_output(CandidateProfile)
    prompt = (
        "Extract a structured candidate profile from the resume below. "
        "Focus on concrete technical/domain skills, experience years, and measurable impact.\n\n"
        f"RESUME:\n{state['candidate_resume']}"
    )
    profile: CandidateProfile = llm.invoke(prompt)
    return {
        "candidate_profile": profile.model_dump(),
        "execution_logs": ["[intake_parser] Extracted structured CandidateProfile."],
    }


def semantic_matcher_node(state: RecruitmentState) -> dict:
    benchmarks = query_role_benchmarks(state["job_description"], k=2)
    llm = get_llm().with_structured_output(SkillGapReport)
    prompt = (
        "Compare the candidate profile against the Job Description and internal HR benchmarks. "
        "Assign an objective match_score (0.0 to 1.0) and list missing critical skills.\n\n"
        f"JOB DESCRIPTION:\n{state['job_description']}\n\n"
        f"INTERNAL BENCHMARKS:\n{benchmarks}\n\n"
        f"CANDIDATE PROFILE:\n{state['candidate_profile']}"
    )
    report: SkillGapReport = llm.invoke(prompt)
    return {
        "skill_gap_report": report.model_dump(),
        "confidence_score": report.match_score,
        "execution_logs": [f"[semantic_matcher] Match score computed: {report.match_score:.2f}"],
    }


def compliance_auditor_node(state: RecruitmentState) -> dict:
    benchmarks = query_role_benchmarks("HR Compliance Fair Hiring Policy DEI", k=1)
    llm = get_llm().with_structured_output(ComplianceAudit)
    prompt = (
        "Audit this Job Description against the HR Compliance Policy below. "
        "Flag biased phrasing, age/gender coding, or unnecessary degree inflation.\n\n"
        f"HR POLICY:\n{benchmarks}\n\n"
        f"JOB DESCRIPTION:\n{state['job_description']}"
    )
    audit: ComplianceAudit = llm.invoke(prompt)
    needs_review = audit.has_flags or (state["confidence_score"] < 0.75)
    return {
        "compliance_audit": audit.model_dump(),
        "requires_human_review": needs_review,
        "execution_logs": [
            f"[compliance_auditor] Flags={audit.has_flags} | HITL Required={needs_review}"
        ],
    }


def human_review_node(state: RecruitmentState) -> dict:
    notes = state.get("human_override_notes") or "Approved by recruiter without edits."
    return {
        "is_approved": True,
        "execution_logs": [f"[human_review] Recruiter decision recorded: {notes}"],
    }


def rubric_generator_node(state: RecruitmentState) -> dict:
    llm = get_llm().with_structured_output(InterviewRubric)
    prompt = (
        "Generate a structured interview rubric tailored to this candidate's skill gaps "
        "and recruiter notes. Include STAR behavioral questions, technical prompts, "
        "and clear scoring anchors ('Strong Hire', 'Hire', 'No Hire').\n\n"
        f"SKILL GAP REPORT:\n{state['skill_gap_report']}\n\n"
        f"RECRUITER NOTES:\n{state.get('human_override_notes', 'None')}"
    )
    rubric: InterviewRubric = llm.invoke(prompt)
    return {
        "interview_rubric": rubric.model_dump(),
        "execution_logs": ["[rubric_generator] Generated tailored STAR interview rubric."],
    }