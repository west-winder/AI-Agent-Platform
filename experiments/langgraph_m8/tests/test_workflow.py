from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from experiments.langgraph_m8.demo import FlakyReportModel, response, thread_config
from experiments.langgraph_m8.fakes import OfflineModel, OfflineRetriever, SAMPLE_TOPIC, TransientResearchError
from experiments.langgraph_m8.report_store import IdempotencyConflict, SQLiteReportStore
from experiments.langgraph_m8.streaming import ReportView
from experiments.langgraph_m8.workflow import build_graph


TASK = {"topic": SAMPLE_TOPIC, "aspects": ["概况", "效果"]}


@pytest.fixture
def store(tmp_path):
    store = SQLiteReportStore(tmp_path / "reports.sqlite")
    store.setup()
    return store


def setup_graph(store, **kwargs):
    return build_graph(InMemorySaver(), store, **kwargs), thread_config(uuid4().hex)


def approval(graph, config):
    return graph.get_state(config).interrupts[0].value


def stream(graph, config, data):
    return graph.stream(data, config, stream_mode=["custom", "values"], subgraphs=True,
                        version="v2", durability="sync")


def test_t1_normal_approval_and_save(store):
    graph, config = setup_graph(store)
    pending = graph.invoke(TASK, config)
    assert pending["research"]["status"] == "completed"
    assert [source["id"] for source in pending["research"]["sources"]] == ["PV-01", "PV-02"]
    assert pending["status"] == "awaiting_approval"
    assert store.records() == []
    request = approval(graph, config)
    assert request["version"] == 1 and request["text"] == pending["draft"]["text"]

    final = graph.invoke(response(request, "approve"), config)
    record, = store.records()
    assert final["status"] == "saved"
    assert record["version"] == final["approved_version"] == 1
    assert record["report_id"] == final["report_id"]
    assert record["task_key"] == final["task_key"]
    assert record["payload"] == {"topic": TASK["topic"], **final["draft"]}


def test_t2_child_has_private_state_and_fresh_history(store):
    graph, config = setup_graph(store)
    first = list(stream(graph, config, TASK))
    second = list(stream(graph, config, response(approval(graph, config), "revise", "补充资料：成本")))
    forbidden = {"messages", "llm_rounds", "retrieval_error", "result"}
    for snapshot in graph.get_state_history(config):
        assert not forbidden.intersection(snapshot.values)
    for parts, sizes in [(first, [1, 3, 5]), (second, [1, 3])]:
        turns = [part for part in parts if part["type"] == "custom" and part["data"]["kind"] == "research_turn"]
        assert [part["data"]["history_size"] for part in turns] == sizes
        assert [part["data"]["round"] for part in turns] == list(range(1, len(sizes) + 1))
        for part in parts:
            if part["type"] == "values" and not part["ns"]:
                assert not forbidden.intersection(part["data"])
    namespaces = [
        {part["ns"] for part in parts if part["ns"]}
        for parts in (first, second)
    ]
    assert all(len(group) == 1 for group in namespaces) and namespaces[0].isdisjoint(namespaces[1])
    child_path, = namespaces[1]
    child_config = {"configurable": {**config["configurable"], "checkpoint_ns": child_path[0]}}
    child_values = [saved.checkpoint["channel_values"] for saved in graph.checkpointer.list(child_config)]
    assert any([type(message).__name__ for message in value.get("messages", [])]
               == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"] for value in child_values)


@pytest.mark.parametrize("aspects,status,missing", [
    (["概况", "寿命"], "partial", ["寿命"]),
    (["寿命"], "failed", ["寿命"]),
])
def test_t3_partial_and_failed_routes(store, aspects, status, missing):
    graph, config = setup_graph(store)
    result = graph.invoke({**TASK, "aspects": aspects}, config)
    assert result["latest_research"]["status"] == status
    assert result["latest_research"]["missing_information"] == missing
    assert result["latest_research"]["stop_reason"] == "missing_information"
    assert store.records() == []
    if status == "partial":
        assert "资料缺失：寿命" in approval(graph, config)["text"]
    else:
        assert result["status"] == "failed" and result["failure"]["node"] == "ResearchAgent"
        assert result["draft"] is None and graph.get_state(config).interrupts == ()


def test_t4_wording_only_and_reject(store):
    graph, config = setup_graph(store)
    first = graph.invoke(TASK, config)
    parts = list(stream(graph, config, response(approval(graph, config), "revise", "请精简摘要")))
    second = graph.get_state(config).values
    assert not any(part["ns"] for part in parts)
    assert first["research"] == second["research"] and second["research_runs"] == 1
    assert second["draft"]["version"] == 2 and "｜摘要" in second["draft"]["text"]
    final = graph.invoke(response(approval(graph, config), "reject", "停止评审"), config)
    assert final["status"] == "rejected" and final["feedback"] == "停止评审"
    assert store.records() == []


def test_t5_supplement_merges_and_old_approval_is_expired(store):
    graph, config = setup_graph(store)
    first = graph.invoke(TASK, config)
    request1 = approval(graph, config)
    second = graph.invoke(response(request1, "revise", "补充资料：成本；请分点"), config)
    request2 = approval(graph, config)
    assert second["research_runs"] == 2 and second["revisions"] == 1
    assert request1["request_id"] != request2["request_id"]
    assert request2["version"] == 2 and second["approved_version"] is None
    assert [source["id"] for source in second["draft"]["sources"]] == ["PV-01", "PV-02", "PV-03"]
    assert second["draft"]["text"].count("[PV-01]") == 1
    assert "[PV-03]" not in first["draft"]["text"] and "- 示范预算表" in second["draft"]["text"]

    waiting = graph.invoke(response(request1, "approve"), config)
    reissued = approval(graph, config)
    assert waiting["status"] == "awaiting_approval" and waiting["approved_version"] is None
    assert reissued["request_id"] == request2["request_id"] and "过期" in reissued["feedback_error"]
    assert store.records() == []
    assert graph.invoke(response(reissued, "approve"), config)["status"] == "saved"
    assert [record["version"] for record in store.records()] == [2]


def test_missing_information_is_resolved_when_later_found(store):
    class DelayedCost(OfflineRetriever):
        cost_calls = 0

        def search(self, topic, aspect):
            if aspect == "成本":
                self.cost_calls += 1
                if self.cost_calls == 1:
                    return []
            return super().search(topic, aspect)

    graph, config = setup_graph(store, retriever=DelayedCost())
    first = graph.invoke({**TASK, "aspects": ["概况", "成本", "寿命"]}, config)
    assert first["research"]["missing_information"] == ["成本", "寿命"]
    final = graph.invoke(response(approval(graph, config), "revise", "补充资料：成本"), config)
    assert final["research"]["status"] == "partial"
    assert final["research"]["missing_information"] == ["寿命"]
    assert "资料缺失：寿命" in final["draft"]["text"] and "[PV-03]" in final["draft"]["text"]


def test_failed_supplement_preserves_draft_and_valid_evidence(store):
    graph, config = setup_graph(store)
    initial = graph.invoke(TASK, config)
    final = graph.invoke(response(approval(graph, config), "revise", "补充资料：寿命"), config)
    assert final["status"] == "failed" and final["latest_research"]["status"] == "failed"
    assert final["research"] == initial["research"] and final["draft"] == initial["draft"]
    assert graph.get_state(config).interrupts == () and store.records() == []


@pytest.mark.parametrize("failures,expected_attempts", [(1, 2), (10, 3)])
def test_t6_failed_preview_cleared_before_retry(store, failures, expected_attempts):
    graph, config = setup_graph(store, model=FlakyReportModel(failures))
    view = ReportView()
    started = []
    for part in stream(graph, config, TASK):
        view.accept(part)
        if part["type"] == "custom" and part["data"]["kind"] == "preview_started":
            started.append((part["data"]["task_id"], part["data"]["attempt"]))
        if part["type"] == "custom" and part["data"]["kind"] == "preview_failed":
            assert view.preview == "" and view.draft is None and view.report_id is None
    assert [attempt for _, attempt in started] == list(range(1, expected_attempts + 1))
    assert len({task_id for task_id, _ in started}) == 1
    state = graph.get_state(config).values
    assert view.preview == "" and store.records() == []
    if failures == 1:
        assert state["status"] == "awaiting_approval" and view.draft == state["draft"]
        assert "随后丢弃" not in view.draft["text"]
        assert len(view.failures) == 1 and view.failures[0]["error"] == "TransientReportError"
    else:
        assert state["status"] == "failed" and state["failure"]["node"] == "GenerateReport"
        assert view.draft is None and len(view.failures) == 3


def test_revision_stream_failure_keeps_last_submitted_draft(store):
    model = FlakyReportModel(0)
    graph, config = setup_graph(store, model=model)
    view = ReportView()
    for part in stream(graph, config, TASK):
        view.accept(part)
    original = view.draft
    model.failures = 3
    for part in stream(graph, config, response(approval(graph, config), "revise", "请分点")):
        view.accept(part)
    final = graph.get_state(config).values
    assert final["status"] == "failed" and final["failure"]["node"] == "ReviseReport"
    assert view.preview == "" and view.draft == final["draft"] == original
    assert len(view.failures) == 3 and store.records() == []


@pytest.mark.parametrize("failures,expected", [(2, "completed"), (3, "failed")])
def test_retrieval_retry_is_local_and_bounded(store, failures, expected):
    class FlakyRetriever(OfflineRetriever):
        calls = 0

        def search(self, topic, aspect):
            self.calls += 1
            if self.calls <= failures:
                raise TransientResearchError("索引暂不可用")
            return super().search(topic, aspect)

    retriever = FlakyRetriever()
    graph, config = setup_graph(store, retriever=retriever)
    final = graph.invoke({**TASK, "aspects": ["概况"]}, config)
    assert retriever.calls == 3 and final["research_runs"] == 1
    assert final["latest_research"]["status"] == expected
    if expected == "failed":
        assert final["latest_research"]["stop_reason"] == "retrieval_exhausted"
        assert final["failure"]["reason"] == "概况：索引暂不可用"


@pytest.mark.parametrize("aspects,looked_up,status,stop_reason,gaps", [
    (["概况", "效果"], ["效果"], "partial", "retrieval_exhausted", ["概况"]),
    (["概况", "成本"], ["成本"], "completed", "answered", []),
    (["概况", "效果", "未知1", "未知2", "未知3"], ["效果", "未知1", "未知2"],
     "partial", "llm_limit", ["概况", "未知1", "未知2", "未知3"]),
], ids=["partial", "covered-by-later-source", "llm-limit"])
def test_research_continues_after_one_lookup_exhausts_retries(store, aspects, looked_up, status, stop_reason, gaps):
    class FirstAspectUnavailable(OfflineRetriever):
        def __init__(self):
            self.calls = []

        def search(self, topic, aspect):
            self.calls.append(aspect)
            if aspect == "概况":
                raise TransientResearchError("索引暂不可用")
            return super().search(topic, aspect)

    retriever = FirstAspectUnavailable()
    graph, config = setup_graph(store, retriever=retriever)
    final = graph.invoke({**TASK, "aspects": aspects}, config)
    result = final["latest_research"]
    assert retriever.calls == ["概况"] * 3 + looked_up
    assert result["status"] == status and result["stop_reason"] == stop_reason
    assert result["missing_information"] == gaps
    assert result["failure_reason"] == "概况：索引暂不可用"
    assert result["sources"] and final["status"] == "awaiting_approval"
    if gaps:
        assert f"资料缺失：{'、'.join(gaps)}" in approval(graph, config)["text"]


def test_llm_and_revision_budgets(store):
    graph, config = setup_graph(store)
    aspects = ["概况", "未知1", "未知2", "未知3", "未知4", "未知5"]
    parts = list(stream(graph, config, {**TASK, "aspects": aspects}))
    events = [part["data"] for part in parts if part["type"] == "custom"]
    assert [event["round"] for event in events if event["kind"] == "research_turn"] == [1, 2, 3, 4, 5]
    assert [event["aspect"] for event in events if event["kind"] == "research_lookup"] == aspects[:4]
    research = graph.get_state(config).values["research"]
    assert research["status"] == "partial" and research["stop_reason"] == "llm_limit"
    assert research["missing_information"] == aspects[1:]
    for version in range(1, 4):
        request = approval(graph, config)
        assert request["version"] == version
        graph.invoke(response(request, "revise", "请简洁"), config)
    request = approval(graph, config)
    state = graph.invoke(response(request, "revise", "请简洁"), config)
    assert state["revisions"] == 3 and state["draft"]["version"] == 4 and state["research_runs"] == 1
    assert "修订上限" in approval(graph, config)["feedback_error"] and store.records() == []
    assert graph.invoke(response(approval(graph, config), "approve"), config)["status"] == "saved"


@pytest.mark.parametrize("fault", ["research", "report"])
def test_unknown_program_errors_propagate_without_retry(store, fault):
    class BadRetriever(OfflineRetriever):
        def search(self, topic, aspect):
            raise RuntimeError("unexpected research bug")

    class BadModel(OfflineModel):
        def stream_report(self, topic, research, style, previous):
            yield "discarded"
            raise RuntimeError("unexpected report bug")

    graph, config = setup_graph(store, retriever=BadRetriever() if fault == "research" else None,
                                model=BadModel() if fault == "report" else None)
    seen = []
    view = ReportView()
    with pytest.raises(RuntimeError, match=f"unexpected {fault} bug"):
        for part in stream(graph, config, TASK):
            view.accept(part)
            if part["type"] == "custom":
                seen.append(part["data"]["kind"])
    assert seen.count("research_lookup" if fault == "research" else "preview_started") == 1
    assert view.preview == "" and store.records() == []
    assert graph.get_state(config).values["failure"] is None


def test_invalid_input_and_malformed_approval(store):
    graph, config = setup_graph(store)
    assert graph.invoke({**TASK, "topic": " "}, config)["failure"]["node"] == "InitializeTask"
    graph, config = setup_graph(store)
    graph.invoke(TASK, config)
    request = approval(graph, config)
    state = graph.invoke(Command(resume={**request, "version": True, "action": "approve"}), config)
    assert state["approved_version"] is None and approval(graph, config)["feedback_error"]
    assert store.records() == []


def test_store_idempotency_under_concurrent_calls_and_payload_conflict(store):
    draft = {"version": 1, "text": "Approved report", "sources": []}
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: store.save("same-key", SAMPLE_TOPIC, draft), range(4)))
    assert len({report_id for report_id, _ in results}) == 1
    assert sorted(outcome for _, outcome in results) == ["inserted", "replayed", "replayed", "replayed"]
    with pytest.raises(IdempotencyConflict):
        store.save("same-key", SAMPLE_TOPIC, {**draft, "version": 2})
    assert len(store.records()) == 1 and store.records()[0]["version"] == 1


def test_save_rechecks_approved_version_before_sqlite_write(store):
    graph, config = setup_graph(store)
    graph.invoke(TASK, config)
    graph.invoke(response(approval(graph, config), "approve"), config, interrupt_before=["SaveReport"])
    graph.update_state(config, {"approved_version": None}, as_node="HumanApproval")
    with pytest.raises(ValueError, match="必须批准当前草稿版本"):
        graph.invoke(None, config)
    assert store.records() == []
