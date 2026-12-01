import asyncio

import pytest
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver

from experiments.langgraph_m7.event_adapter import ReportConsumer
from experiments.langgraph_m7.workflow import SAMPLE_PAPER, TransientReportError, build_graph


EXPECTED_REPORT = "Paper: Graphs\nFinding: Stable."


async def collect(graph, modes, scenario="normal", config=None):
    return [
        part async for part in graph.astream(
            {"paper": SAMPLE_PAPER, "scenario": scenario}, config,
            stream_mode=modes, version="v2", durability="sync" if config is not None else None,
        )
    ]


def test_b1_updates_are_node_patches_values_are_full_state():
    parts = asyncio.run(collect(build_graph(), ["updates", "values"]))
    assert all(part["ns"] == () for part in parts)
    updates = [part["data"] for part in parts if part["type"] == "updates"]
    values = [part["data"] for part in parts if part["type"] == "values"]
    assert [next(iter(update)) for update in updates] == ["ParsePaper", "GenerateReport", "FinalizeReport"]
    assert updates[1:] == [
        {"GenerateReport": {"draft": EXPECTED_REPORT}},
        {"FinalizeReport": {"report": EXPECTED_REPORT, "status": "completed"}},
    ]
    assert values[0] == {"paper": SAMPLE_PAPER, "scenario": "normal"}
    assert len(values) == 4 and all(value["paper"] == SAMPLE_PAPER for value in values)
    assert values[1]["draft"] is None
    assert values[2]["draft"] == EXPECTED_REPORT and values[2]["report"] is None
    assert values[3]["report"] == EXPECTED_REPORT and values[3]["status"] == "completed"


def test_b2_native_messages_carry_chunks_and_node_metadata_alongside_custom():
    parts = asyncio.run(collect(build_graph(), ["messages", "custom", "tasks"]))
    messages = [part["data"] for part in parts if part["type"] == "messages"]
    custom = [part["data"] for part in parts if part["type"] == "custom"]
    generate_task = next(
        part["data"] for part in parts if part["type"] == "tasks"
        and part["data"]["name"] == "GenerateReport" and "input" in part["data"]
    )
    assert len(messages) > 1 and all(isinstance(chunk, AIMessageChunk) for chunk, _ in messages)
    assert "".join(chunk.text for chunk, _ in messages) == EXPECTED_REPORT
    assert {meta["langgraph_node"] for _, meta in messages} == {"GenerateReport"}
    assert {meta["m7_task_id"] for _, meta in messages} == {generate_task["id"]}
    assert {meta["m7_attempt"] for _, meta in messages} == {1}
    assert custom == [
        {"m7_event": kind, "node": "GenerateReport", "task_id": generate_task["id"], "attempt": 1}
        for kind in ("attempt_started", "attempt_succeeded")
    ]


def test_b3_failed_tokens_are_visible_then_discarded_before_commit():
    async def run():
        graph = build_graph(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "b3-retry"}}
        consumer = ReportConsumer()
        timeline = []
        async for part in graph.astream(
            {"paper": SAMPLE_PAPER, "scenario": "transient"}, config,
            stream_mode=["messages", "custom", "values", "updates", "tasks"],
            version="v2", durability="sync",
        ):
            event = consumer.accept(part)
            timeline.append((part, event, consumer.display_text, consumer.committed_text))
        return timeline, consumer, graph.get_state(config)

    timeline, consumer, snapshot = asyncio.run(run())
    events = [(part, event, display, commit) for part, event, display, commit in timeline if event]
    task_ids = {event.attempt.task_id for _, event, _, _ in events}
    assert len(task_ids) == 1
    assert {part["data"]["id"] for part, _, _, _ in timeline
            if part["type"] == "tasks" and part["data"]["name"] == "GenerateReport"} == task_ids
    assert [(event.attempt.number, event.kind) for _, event, _, _ in events] == [
        (1, "attempt_started"), *[(1, "token_delta")] * len("Discard"), (1, "attempt_failed"),
        (2, "attempt_started"), *[(2, "token_delta")] * len(EXPECTED_REPORT), (2, "attempt_succeeded"),
    ]

    expected_by_attempt = {1: "Discard", 2: EXPECTED_REPORT}
    for number, expected in expected_by_attempt.items():
        deltas = [row for row in events if row[1].attempt.number == number and row[1].kind == "token_delta"]
        assert all(part["type"] == "messages" for part, _, _, _ in deltas)
        assert "".join(event.text for _, event, _, _ in deltas) == expected
        assert [display for _, _, display, _ in deltas] == [expected[:i] for i in range(1, len(expected) + 1)]
    assert all(not display for _, event, display, _ in events
               if event.kind in ("attempt_started", "attempt_failed"))
    success_signal = next(
        i for i, (_, event, _, _) in enumerate(timeline) if event and event.kind == "attempt_succeeded"
    )
    draft_update = next(
        i for i, (part, _, _, _) in enumerate(timeline)
        if part["type"] == "updates" and "GenerateReport" in part["data"]
    )
    draft_in_state = next(
        i for i, (part, _, _, _) in enumerate(timeline)
        if part["type"] == "values" and part["data"].get("draft") == EXPECTED_REPORT
    )
    assert success_signal < draft_update < draft_in_state < len(timeline) - 1
    assert timeline[draft_in_state][0]["data"]["report"] is None
    assert all(commit is None for _, _, _, commit in timeline[:-1])
    part, _, display, commit = timeline[-1]
    assert part["type"] == "values" and part["data"]["status"] == "completed"
    assert display == commit == part["data"]["report"] == snapshot.values["report"] == EXPECTED_REPORT
    assert consumer.preview == "" and consumer.display_text == EXPECTED_REPORT
    failure, = consumer.failures
    assert failure.attempt.number == 1 and failure.error_type == "TransientReportError"
    assert failure.text == "Fake model interrupted the draft stream."


@pytest.mark.parametrize("scenario", ["transient", "exhausted"])
def test_b4_snapshots_and_native_tasks_keep_failed_drafts_out_of_state(scenario):
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": f"b4-{scenario}"}}
    parts = asyncio.run(collect(graph, ["tasks", "messages"], scenario, config))
    latest = graph.get_state(config)
    history = list(graph.get_state_history(config))
    assert latest.config == history[0].config and latest.values == history[0].values
    assert latest.next == ()
    before = next(snapshot for snapshot in history if "GenerateReport" in snapshot.next)
    assert before.values["draft"] is None and before.values["report"] is None
    assert before.values["failure"] is None

    generate_tasks = [part["data"] for part in parts
                      if part["type"] == "tasks" and part["data"]["name"] == "GenerateReport"]
    start, result = generate_tasks
    assert "input" in start and "result" in result
    assert start["id"] == result["id"] == before.tasks[0].id
    failed_chunks = [chunk.text for part in parts if part["type"] == "messages"
                     for chunk, metadata in (part["data"],) if metadata["m7_attempt"] == 1]
    assert "".join(failed_chunks) == "Discard"
    if scenario == "transient":
        assert latest.values["status"] == "completed" and latest.values["failure"] is None
        assert result["error"] is None and result["result"] == {"draft": EXPECTED_REPORT}
        assert any(s.values.get("draft") == EXPECTED_REPORT and s.values["report"] is None for s in history)
    else:
        assert latest.values["status"] == "failed" and latest.values["report"] is None
        assert isinstance(result["error"], TransientReportError) and result["result"] == {}
        assert "TransientReportError" in before.tasks[0].error and before.tasks[0].result is None
        assert latest.values["failure"]["node"] == "GenerateReport"
    allowed = (None, EXPECTED_REPORT) if scenario == "transient" else (None,)
    assert all(s.values.get("draft") in allowed and s.values.get("report") in allowed for s in history)
    print("B4", scenario, "task:", result["id"], "error:", repr(result["error"]), "history:", [
        (s.metadata["step"], s.next, s.values.get("draft"), s.values.get("report")) for s in history
    ])
