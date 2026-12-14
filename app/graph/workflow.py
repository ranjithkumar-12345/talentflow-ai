import sqlite3
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import CHECKPOINT_DB
from app.schemas.state import RecruitmentState
from app.graph.nodes import (
    intake_parser_node,
    semantic_matcher_node,
    compliance_auditor_node,
    human_review_node,
    rubric_generator_node,
)


def route_after_audit(state: RecruitmentState) -> str:
    if state.get("requires_human_review", False):
        return "human_review"
    return "rubric_generator"


def build_recruitment_graph(db_path: str = CHECKPOINT_DB):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    workflow = StateGraph(RecruitmentState)
    workflow.add_node("intake_parser", intake_parser_node)
    workflow.add_node("semantic_matcher", semantic_matcher_node)
    workflow.add_node("compliance_auditor", compliance_auditor_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("rubric_generator", rubric_generator_node)

    workflow.add_edge(START, "intake_parser")
    workflow.add_edge("intake_parser", "semantic_matcher")
    workflow.add_edge("semantic_matcher", "compliance_auditor")

    workflow.add_conditional_edges(
        "compliance_auditor",
        route_after_audit,
        {
            "human_review": "human_review",
            "rubric_generator": "rubric_generator",
        },
    )

    workflow.add_edge("human_review", "rubric_generator")
    workflow.add_edge("rubric_generator", END)

    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_review"],
    )