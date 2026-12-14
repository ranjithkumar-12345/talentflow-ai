from typing import Annotated, List, Optional, TypedDict
import operator
from pydantic import BaseModel, Field


class CandidateProfile(BaseModel):
    full_name: str = Field(description="Candidate's full name")
    total_experience_years: float = Field(description="Total relevant years of experience")
    core_skills: List[str] = Field(description="Extracted technical and domain skills")
    education_summary: str = Field(description="Highest degree and specialization")
    recent_role_impact: str = Field(description="Summary of measurable achievements")


class SkillGapReport(BaseModel):
    match_score: float = Field(ge=0.0, le=1.0, description="Semantic alignment score between 0 and 1")
    matched_competencies: List[str] = Field(description="Skills aligning with JD and role benchmarks")
    missing_skills: List[str] = Field(description="Critical JD skills absent from resume")
    reasoning: str = Field(description="Concise justification for the score")


class ComplianceAudit(BaseModel):
    has_flags: bool = Field(description="True if biased phrasing or credential inflation is detected")
    flags: List[str] = Field(default_factory=list, description="Specific HR/DEI compliance concerns")
    recommended_remediation: str = Field(default="None", description="Suggested adjustment")


class InterviewRubric(BaseModel):
    behavioral_questions: List[str] = Field(description="STAR-method questions targeting gaps")
    technical_prompts: List[str] = Field(description="Role-specific problem-solving scenarios")
    scoring_anchors: dict[str, str] = Field(
        description="Criteria defining 'Strong Hire', 'Hire', and 'No Hire'"
    )


class RecruitmentState(TypedDict):
    thread_id: str
    job_description: str
    candidate_resume: str

    candidate_profile: Optional[dict]
    skill_gap_report: Optional[dict]
    compliance_audit: Optional[dict]
    interview_rubric: Optional[dict]

    confidence_score: float
    requires_human_review: bool
    human_override_notes: Optional[str]
    is_approved: bool

    execution_logs: Annotated[List[str], operator.add]