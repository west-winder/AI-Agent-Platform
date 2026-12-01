from typing import Literal, NotRequired, TypedDict


Scenario = Literal[
    "normal", "transient", "exhausted", "invalid", "unknown", "stall",
    "heartbeat", "silent", "timeout_then_success",
]


class ReportInput(TypedDict):
    paper: str
    scenario: NotRequired[Scenario]


class Failure(TypedDict):
    node: str
    exception_type: str
    message: str
    timeout_kind: NotRequired[Literal["idle", "run"]]


class ReportState(ReportInput, total=False):
    title: str
    abstract: str
    draft: str | None
    report: str | None
    failure: Failure | None
    status: Literal["parsed", "completed", "failed"]
