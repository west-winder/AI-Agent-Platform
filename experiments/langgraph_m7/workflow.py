import asyncio
from typing import Literal

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeListChatModelError,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, TimeoutPolicy

from .state import Failure, ReportInput, ReportState


GENERATE = "GenerateReport"
FINALIZE = "FinalizeReport"
MAX_ATTEMPTS = 3
PROGRESS_INTERVAL = 0.15
PROGRESS_STEPS = 5
SAMPLE_PAPER = "Graphs\nStable."


class TransientReportError(Exception):
    pass


class InvalidReportRequest(ValueError):
    pass


def parse_paper(state: ReportState) -> ReportState:
    title, _, abstract = state["paper"].partition("\n")
    return {
        "title": title.strip(),
        "abstract": abstract.strip(),
        "draft": None,
        "report": None,
        "failure": None,
        "status": "parsed",
    }


async def generate_report(state: ReportState, runtime: Runtime) -> ReportState:
    info = runtime.execution_info
    assert info is not None
    attempt = info.node_attempt
    identity = {"node": GENERATE, "task_id": info.task_id, "attempt": attempt}
    writer = get_stream_writer()

    def emit(kind: str, **details: str | int) -> None:
        writer({"m7_event": kind, **identity, **details})

    emit("attempt_started")
    scenario = state.get("scenario", "normal")
    try:
        if scenario == "invalid" or not state["title"] or not state["abstract"]:
            raise InvalidReportRequest("A title and abstract are required.")
        if scenario == "unknown":
            raise RuntimeError("Unexpected report generator bug.")

        if scenario == "stall" or (scenario == "timeout_then_success" and attempt == 1):
            await asyncio.Event().wait()
        if scenario in ("heartbeat", "silent"):
            for step in range(1, PROGRESS_STEPS + 1):
                await asyncio.sleep(PROGRESS_INTERVAL)
                if scenario == "heartbeat":
                    runtime.heartbeat()
                emit("progress", step=step)

        failing_stream = scenario == "exhausted" or (scenario == "transient" and attempt == 1)
        text = f"Paper: {state['title']}\nFinding: {state['abstract']}"
        model = FakeListChatModel(
            responses=["Discard this draft." if failing_stream else text],
            error_on_chunk_number=7 if failing_stream else None,
            sleep=0,
        )
        chunks: list[str] = []
        try:
            async for chunk in model.astream(
                "Generate a report from the parsed paper.",
                config={"metadata": {"m7_task_id": info.task_id, "m7_attempt": attempt}},
            ):
                chunks.append(chunk.text)
        except FakeListChatModelError as exc:
            raise TransientReportError("Fake model interrupted the draft stream.") from exc
    except Exception as exc:
        emit("attempt_failed", error_type=type(exc).__name__, detail=str(exc))
        raise

    # This signal precedes the node return and therefore also any state write.
    emit("attempt_succeeded")
    return {"draft": "".join(chunks)}


def finalize_report(state: ReportState) -> ReportState:
    return {"report": state["draft"], "status": "completed"}


def on_generate_error(_state: ReportState, error: NodeError) -> Command[Literal["HandleFailure"]]:
    original = error.error
    if not isinstance(original, (InvalidReportRequest, TransientReportError, NodeTimeoutError)):
        raise original
    failure: Failure = {
        "node": error.node,
        "exception_type": type(original).__name__,
        "message": str(original),
    }
    if isinstance(original, NodeTimeoutError):
        failure["timeout_kind"] = original.kind
    return Command(update={"failure": failure}, goto="HandleFailure")


def handle_failure(state: ReportState) -> ReportState:
    assert state["failure"] is not None
    return {"status": "failed"}


def build_graph(
    *,
    checkpointer: InMemorySaver | None = None,
    timeout: TimeoutPolicy | None = None,
    max_attempts: int = MAX_ATTEMPTS,
):
    retry = RetryPolicy(
        max_attempts=max_attempts,
        initial_interval=0.01,
        jitter=False,
        retry_on=(TransientReportError, NodeTimeoutError),
    )
    return (
        StateGraph(ReportState, input_schema=ReportInput)
        .add_node("ParsePaper", parse_paper)
        .add_node(
            GENERATE, generate_report, retry_policy=retry, timeout=timeout,
            error_handler=on_generate_error,
        )
        .add_node(FINALIZE, finalize_report)
        .add_node("HandleFailure", handle_failure)
        .add_edge(START, "ParsePaper")
        .add_edge("ParsePaper", GENERATE)
        .add_edge(GENERATE, FINALIZE)
        .add_edge(FINALIZE, END)
        .add_edge("HandleFailure", END)
        .compile(checkpointer=checkpointer)
    )
