from typing import Literal, NotRequired, TypedDict

from pydantic import BaseModel


class Source(TypedDict):
    id: str
    title: str
    finding: str
    covers: list[str]


StopReason = Literal["answered", "missing_information", "llm_limit", "retrieval_exhausted"]


class ResearchResult(TypedDict):
    status: Literal["completed", "partial", "failed"]
    content: str
    sources: list[Source]
    missing_information: list[str]
    failure_reason: str | None
    stop_reason: StopReason


Style = Literal["standard", "concise", "bullets"]
Action = Literal["approve", "reject", "revise"]


class FeedbackDecision(BaseModel):
    needs_research: bool
    aspects: list[str]
    style: Style


class ReportInput(TypedDict):
    topic: str
    aspects: list[str]


class Draft(TypedDict):
    version: int
    text: str
    sources: list[Source]


class ApprovalRequest(TypedDict):
    request_id: str
    version: int
    text: str
    feedback_error: str | None


class Failure(TypedDict):
    node: str
    reason: str


class ReportState(ReportInput):
    task_key: str
    research_request: list[str]
    research: NotRequired[ResearchResult]
    latest_research: NotRequired[ResearchResult]
    research_runs: int
    revisions: int
    style: Style
    draft: Draft | None
    decision: Action | None
    approved_version: int | None
    feedback: str
    feedback_error: str | None
    failure: Failure | None
    status: Literal["running", "awaiting_approval", "approved", "failed", "rejected", "saved"]
    report_id: NotRequired[str]
