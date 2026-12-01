from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import AIMessageChunk
from langgraph.types import StreamPart

from .state import ReportState
from .workflow import GENERATE


EventKind = Literal[
    "attempt_started", "token_delta", "attempt_failed", "attempt_succeeded", "progress",
]


@dataclass(frozen=True)
class Attempt:
    node: str
    task_id: str
    number: int


@dataclass(frozen=True)
class ReportEvent:
    kind: EventKind
    attempt: Attempt
    text: str = ""
    error_type: str | None = None
    step: int | None = None


def adapt_event(part: StreamPart[ReportState, ReportState]) -> ReportEvent | None:
    if part["type"] == "custom" and isinstance(part["data"], dict) and "m7_event" in part["data"]:
        data = part["data"]
        return ReportEvent(
            kind=data["m7_event"],
            attempt=Attempt(data["node"], data["task_id"], data["attempt"]),
            text=data.get("detail", ""),
            error_type=data.get("error_type"),
            step=data.get("step"),
        )
    if part["type"] == "messages":
        message, metadata = part["data"]
        if (
            metadata.get("langgraph_node") == GENERATE
            and "m7_task_id" in metadata
            and "m7_attempt" in metadata
            and isinstance(message, AIMessageChunk)
            and message.text
        ):
            return ReportEvent(
                kind="token_delta",
                attempt=Attempt(GENERATE, metadata["m7_task_id"], metadata["m7_attempt"]),
                text=message.text,
            )
    return None


@dataclass
class ReportConsumer:
    """One consumer per run of this single-report graph."""

    preview: str = ""
    committed_text: str | None = None
    failures: list[ReportEvent] = field(default_factory=list)
    _active_attempt: Attempt | None = field(default=None, init=False)
    _attempt_succeeded: bool = field(default=False, init=False)

    @property
    def display_text(self) -> str:
        return self.preview if self.committed_text is None else self.committed_text

    def accept(self, part: StreamPart[ReportState, ReportState]) -> ReportEvent | None:
        event = adapt_event(part)
        if event is not None:
            if event.kind == "attempt_started":
                self._active_attempt = event.attempt
                self._attempt_succeeded = False
                self.preview = ""
            elif event.kind == "attempt_failed":
                self.failures.append(event)
                if event.attempt == self._active_attempt:
                    self._active_attempt = None
                    self.preview = ""
            elif event.attempt == self._active_attempt:
                if event.kind == "token_delta":
                    self.preview += event.text
                elif event.kind == "attempt_succeeded":
                    self._attempt_succeeded = True
        elif part["type"] == "values":
            state = part["data"]
            if state.get("status") == "completed" and self._attempt_succeeded:
                self.committed_text = state["report"]
                self.preview = ""
            elif state.get("status") == "failed":
                self.preview = ""
        return event
