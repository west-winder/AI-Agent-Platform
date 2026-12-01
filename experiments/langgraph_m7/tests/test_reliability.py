import asyncio
import logging

import pytest
from langgraph.errors import NodeTimeoutError
from langgraph.types import TimeoutPolicy

from experiments.langgraph_m7.workflow import MAX_ATTEMPTS, SAMPLE_PAPER, build_graph


EXPECTED_REPORT = "Paper: Graphs\nFinding: Stable."


async def collect(graph, scenario):
    return [
        part async for part in graph.astream(
            {"paper": SAMPLE_PAPER, "scenario": scenario},
            stream_mode=["updates", "values", "custom", "tasks"],
            version="v2",
        )
    ]


def task_starts(parts):
    return [
        part["data"]["name"] for part in parts
        if part["type"] == "tasks" and "input" in part["data"]
    ]


def final_state(parts):
    return [part["data"] for part in parts if part["type"] == "values"][-1]


def handler_results(parts):
    return [
        part["data"] for part in parts
        if part["type"] == "tasks" and part["data"]["name"] == "__error_handler__GenerateReport"
        and "result" in part["data"]
    ]


def lifecycle(parts):
    return [
        (part["data"]["m7_event"], part["data"]["attempt"])
        for part in parts if part["type"] == "custom"
    ]


def test_a1_normal_execution():
    parts = asyncio.run(collect(build_graph(), "normal"))
    assert task_starts(parts) == ["ParsePaper", "GenerateReport", "FinalizeReport"]
    assert lifecycle(parts) == [("attempt_started", 1), ("attempt_succeeded", 1)]
    assert final_state(parts) == {
        "paper": SAMPLE_PAPER, "scenario": "normal", "title": "Graphs", "abstract": "Stable.",
        "draft": EXPECTED_REPORT, "report": EXPECTED_REPORT, "failure": None,
        "status": "completed",
    }


def test_a2_retry_restarts_generate_without_reparsing():
    parts = asyncio.run(collect(build_graph(), "transient"))
    assert task_starts(parts) == ["ParsePaper", "GenerateReport", "FinalizeReport"]
    assert lifecycle(parts) == [
        ("attempt_started", 1), ("attempt_failed", 1),
        ("attempt_started", 2), ("attempt_succeeded", 2),
    ]
    generated = [
        part["data"]["GenerateReport"] for part in parts
        if part["type"] == "updates" and "GenerateReport" in part["data"]
    ]
    assert generated == [{"draft": EXPECTED_REPORT}]
    state = final_state(parts)
    assert (state["status"], state["draft"], state["report"], state["failure"]) == (
        "completed", EXPECTED_REPORT, EXPECTED_REPORT, None,
    )
    print("A2 lifecycle:", lifecycle(parts), "GenerateReport updates:", generated)


def test_a3_error_handler_runs_once_after_all_attempts():
    parts = asyncio.run(collect(build_graph(), "exhausted"))
    expected = [
        (kind, attempt) for attempt in range(1, MAX_ATTEMPTS + 1)
        for kind in ("attempt_started", "attempt_failed")
    ]
    assert MAX_ATTEMPTS == 3
    assert lifecycle(parts) == expected
    assert task_starts(parts) == ["ParsePaper", "GenerateReport", "HandleFailure"]
    handler, = handler_results(parts)
    assert handler["error"] is None
    last_failure = max(i for i, p in enumerate(parts) if p["type"] == "custom")
    handler_result = next(i for i, p in enumerate(parts) if p["data"] is handler)
    assert last_failure < handler_result
    state = final_state(parts)
    assert state["status"] == "failed"
    assert state["draft"] is None and state["report"] is None
    assert state["failure"] == {
        "node": "GenerateReport", "exception_type": "TransientReportError",
        "message": "Fake model interrupted the draft stream.",
    }
    print("A3 lifecycle:", lifecycle(parts), "tasks:", task_starts(parts), "failure:", state["failure"])


def test_a4_expected_error_is_handled_without_retry():
    parts = asyncio.run(collect(build_graph(), "invalid"))
    assert lifecycle(parts) == [("attempt_started", 1), ("attempt_failed", 1)]
    assert task_starts(parts)[-1] == "HandleFailure"
    assert len(handler_results(parts)) == 1 and handler_results(parts)[0]["error"] is None
    assert final_state(parts)["status"] == "failed"
    assert final_state(parts)["failure"] == {
        "node": "GenerateReport", "exception_type": "InvalidReportRequest",
        "message": "A title and abstract are required.",
    }


def test_a4_unknown_error_passes_through_handler_without_retry():
    async def run():
        parts = []
        with pytest.raises(RuntimeError) as raised:
            async for part in build_graph().astream(
                {"paper": SAMPLE_PAPER, "scenario": "unknown"},
                stream_mode=["custom", "tasks", "values"], version="v2",
            ):
                parts.append(part)
        return parts, raised.value

    parts, original = asyncio.run(run())
    assert str(original) == "Unexpected report generator bug."
    assert lifecycle(parts) == [("attempt_started", 1), ("attempt_failed", 1)]
    assert task_starts(parts) == ["ParsePaper", "GenerateReport"]
    assert len(handler_results(parts)) == 1 and handler_results(parts)[0]["error"] is original
    assert final_state(parts)["status"] == "parsed"
    assert final_state(parts)["failure"] is None


@pytest.mark.parametrize(
    ("timeout", "kind"),
    [(TimeoutPolicy(run_timeout=0.25), "run"), (TimeoutPolicy(idle_timeout=0.25), "idle")],
    ids=["run-timeout", "idle-timeout"],
)
def test_a5_timeout_kind_reaches_node_error(timeout, kind):
    parts = asyncio.run(collect(build_graph(timeout=timeout, max_attempts=1), "stall"))
    assert lifecycle(parts) == [("attempt_started", 1)]
    assert task_starts(parts)[-1] == "HandleFailure"
    assert len(handler_results(parts)) == 1 and handler_results(parts)[0]["error"] is None
    state = final_state(parts)
    assert state["status"] == "failed" and state["report"] is None
    failure = state["failure"]
    assert (failure["node"], failure["exception_type"], failure["timeout_kind"]) == (
        "GenerateReport", "NodeTimeoutError", kind,
    )
    print("A5 terminal timeout:", failure)


def test_a5_heartbeats_reset_idle_deadline_but_not_run_deadline():
    async def run():
        idle = TimeoutPolicy(idle_timeout=0.50, refresh_on="heartbeat")
        capped = TimeoutPolicy(run_timeout=0.50, idle_timeout=0.50, refresh_on="heartbeat")
        return (
            await collect(build_graph(timeout=idle, max_attempts=1), "heartbeat"),
            await collect(build_graph(timeout=idle, max_attempts=1), "silent"),
            await collect(build_graph(timeout=capped, max_attempts=1), "heartbeat"),
        )

    heartbeat, silent, capped = asyncio.run(run())
    progress = [
        part["data"]["step"] for part in heartbeat
        if part["type"] == "custom" and part["data"]["m7_event"] == "progress"
    ]
    assert progress == [1, 2, 3, 4, 5]
    assert final_state(heartbeat)["report"] == EXPECTED_REPORT
    assert ("progress", 1) in lifecycle(silent)
    assert final_state(silent)["failure"]["timeout_kind"] == "idle"
    assert ("progress", 1) in lifecycle(capped)
    assert final_state(capped)["failure"]["timeout_kind"] == "run"
    print("A5 heartbeats:", progress, "completed; same schedule without heartbeat:",
          final_state(silent)["failure"], "hard cap with heartbeat:", final_state(capped)["failure"])


def test_a5_timed_out_attempt_retries_and_graph_completes(caplog):
    with caplog.at_level(logging.INFO, logger="langgraph.pregel._retry"):
        parts = asyncio.run(collect(
            build_graph(timeout=TimeoutPolicy(run_timeout=0.25), max_attempts=2),
            "timeout_then_success",
        ))
    timeouts = [
        record.exc_info[1] for record in caplog.records
        if record.exc_info and isinstance(record.exc_info[1], NodeTimeoutError)
    ]
    assert len(timeouts) == 1 and timeouts[0].kind == "run"
    assert lifecycle(parts) == [("attempt_started", 1), ("attempt_started", 2), ("attempt_succeeded", 2)]
    assert task_starts(parts) == ["ParsePaper", "GenerateReport", "FinalizeReport"]
    assert final_state(parts)["report"] == EXPECTED_REPORT
    print("A5 retry after timeout:", str(timeouts[0]), "lifecycle:", lifecycle(parts),
          "final status:", final_state(parts)["status"])
