from collections.abc import Callable
from typing import Literal
from uuid import uuid4

from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer, Command, RetryPolicy, interrupt

from .fakes import OfflineModel, OfflineRetriever, TransientReportError
from .report_store import SQLiteReportStore
from .research import MAX_ATTEMPTS, build_research_agent, merge_research
from .state import Action, ApprovalRequest, Draft, FeedbackDecision, ReportState, ReportInput


MAX_REVISIONS = 3
AfterSave = Callable[[str, Literal["inserted", "replayed"]], None]


def initialize_task(state: ReportInput) -> dict:
    topic = state["topic"].strip()
    aspects = list(dict.fromkeys(aspect.strip() for aspect in state["aspects"] if aspect.strip()))
    return {
        "topic": topic, "aspects": aspects, "research_request": aspects,
        "task_key": f"m8-report:{uuid4().hex}", "draft": None, "research_runs": 0, "revisions": 0,
        "style": "standard", "decision": None, "feedback": "", "feedback_error": None,
        "approved_version": None, "status": "running",
        "failure": None if topic and aspects else {"node": "InitializeTask", "reason": "请输入主题和调研事项"},
    }


def approval_request(state: ReportState) -> ApprovalRequest:
    draft = state["draft"]
    assert draft is not None
    return {
        "request_id": f"{state['task_key']}/draft/{draft['version']}",
        "version": draft["version"], "text": draft["text"], "feedback_error": state["feedback_error"],
    }


def validate_approval(request: ApprovalRequest, response: object) -> tuple[Action, str]:
    if not isinstance(response, dict):
        raise ValueError("审批反馈须为对象")
    action = response.get("action")
    if action not in ("approve", "reject", "revise"):
        raise ValueError("审批动作须为 approve、reject 或 revise")
    version = response.get("version")
    if type(version) is not int or version != request["version"] or response.get("request_id") != request["request_id"]:
        raise ValueError("审批已过期或不属于当前报告版本")
    feedback = response.get("feedback", "")
    if not isinstance(feedback, str) or (action != "approve" and not feedback.strip()):
        raise ValueError("拒绝或修订时须填写反馈")
    return action, feedback.strip()


def human_approval(state: ReportState) -> dict:
    request = approval_request(state)
    response = interrupt(request)
    try:
        action, feedback = validate_approval(request, response)
        if action == "revise" and state["revisions"] >= MAX_REVISIONS:
            raise ValueError(f"已达到 {MAX_REVISIONS} 次修订上限，请批准或拒绝当前版本")
    except ValueError as error:
        # 结束本次节点后重新进入 HumanApproval，使无效反馈不会被再次消费。
        return {"feedback_error": str(error), "decision": None, "approved_version": None}
    return {
        "decision": action, "feedback": feedback, "feedback_error": None,
        "approved_version": request["version"] if action == "approve" else None,
        "status": "approved" if action == "approve" else "running",
    }


def route_approval(state: ReportState) -> Literal["SaveReport", "RejectReport", "AnalyzeFeedback", "HumanApproval"]:
    return {
        "approve": "SaveReport", "reject": "RejectReport",
        "revise": "AnalyzeFeedback", None: "HumanApproval",
    }[state["decision"]]


def build_graph(
    checkpointer: Checkpointer, store: SQLiteReportStore, *,
    model: OfflineModel | None = None, retriever: OfflineRetriever | None = None,
    after_save: AfterSave | None = None,
):
    model = model if model is not None else OfflineModel()
    retriever = retriever if retriever is not None else OfflineRetriever()
    child = build_research_agent(model, retriever)
    parse_feedback = PydanticToolsParser(tools=[FeedbackDecision], first_tool_only=True)

    def research_agent(state: ReportState) -> dict:
        # 不显式传 config，继承当前父节点的 checkpointer 和任务命名空间。
        result = child.invoke({"topic": state["topic"], "aspects": state["research_request"]})["result"]
        return {"latest_research": result, "research_runs": state["research_runs"] + 1}

    def route_research(state: ReportState) -> dict:
        result = state["latest_research"]
        if result["status"] == "failed":
            return {"failure": {"node": "ResearchAgent", "reason": result["failure_reason"]}}
        previous = state.get("research")
        return {"research": merge_research(previous, result) if previous else result}

    def analyze_feedback(state: ReportState) -> dict:
        plan = parse_feedback.invoke(model.feedback(state["feedback"], state["style"]))
        if not isinstance(plan, FeedbackDecision) or plan.needs_research != bool(plan.aspects):
            raise ValueError("修订决策必须包含与补充调研标志一致的调研事项")
        return {
            "style": plan.style, "research_request": plan.aspects,
            "revisions": state["revisions"] + 1,
        }

    def generate(state: ReportState, runtime: Runtime, node: str) -> dict:
        info = runtime.execution_info
        assert info is not None
        previous = state["draft"]
        version = previous["version"] + 1 if previous else 1
        identity = {"node": node, "task_id": info.task_id, "attempt": info.node_attempt, "version": version}
        writer = get_stream_writer()
        writer({"kind": "preview_started", **identity})
        chunks = []
        try:
            for chunk in model.stream_report(state["topic"], state["research"], state["style"], previous):
                chunks.append(chunk)
                writer({"kind": "preview_delta", **identity, "text": chunk})
        except Exception as error:
            writer({"kind": "preview_failed", **identity, "error": type(error).__name__, "detail": str(error)})
            if isinstance(error, TransientReportError) and info.node_attempt == MAX_ATTEMPTS:
                return {"failure": {"node": node, "reason": str(error)}}
            raise
        writer({"kind": "preview_finished", **identity})
        draft: Draft = {"version": version, "text": "".join(chunks), "sources": state["research"]["sources"]}
        return {"draft": draft, "status": "awaiting_approval", "approved_version": None, "decision": None}

    def generate_report(state: ReportState, runtime: Runtime) -> dict:
        return generate(state, runtime, "GenerateReport")

    def revise_report(state: ReportState, runtime: Runtime) -> dict:
        return generate(state, runtime, "ReviseReport")

    def route_report(state: ReportState) -> Literal["HandleFailure", "HumanApproval"]:
        return "HandleFailure" if state["failure"] else "HumanApproval"

    def save_report(state: ReportState) -> dict:
        draft = state["draft"]
        if (
            draft is None or state["status"] != "approved" or state["decision"] != "approve"
            or state["approved_version"] != draft["version"]
        ):
            raise ValueError("保存前必须批准当前草稿版本")
        report_id, outcome = store.save(state["task_key"], state["topic"], draft)
        # SQLite 事务已提交，父图的 SaveReport 状态更新还未发生。
        if after_save is not None:
            after_save(report_id, outcome)
        get_stream_writer()({"kind": "report_saved", "report_id": report_id, "outcome": outcome})
        return {"report_id": report_id, "status": "saved"}

    retry = RetryPolicy(max_attempts=MAX_ATTEMPTS, initial_interval=0.01, jitter=False,
                        retry_on=TransientReportError)
    return (
        StateGraph(ReportState, input_schema=ReportInput)
        .add_node("InitializeTask", initialize_task)
        .add_node("ResearchAgent", research_agent)
        .add_node("RouteResearch", route_research)
        .add_node("GenerateReport", generate_report, retry_policy=retry)
        .add_node("ReviseReport", revise_report, retry_policy=retry)
        .add_node("HumanApproval", human_approval)
        .add_node("AnalyzeFeedback", analyze_feedback)
        .add_node("SaveReport", save_report)
        .add_node("RejectReport", lambda _: {"status": "rejected"})
        .add_node("HandleFailure", lambda _: {"status": "failed"})
        .add_edge(START, "InitializeTask")
        .add_conditional_edges("InitializeTask", lambda s: "HandleFailure" if s["failure"] else "ResearchAgent",
                               ["HandleFailure", "ResearchAgent"])
        .add_edge("ResearchAgent", "RouteResearch")
        .add_conditional_edges("RouteResearch", lambda s: "HandleFailure" if s["failure"] else "GenerateReport",
                               ["HandleFailure", "GenerateReport"])
        .add_conditional_edges("GenerateReport", route_report)
        .add_conditional_edges("ReviseReport", route_report)
        .add_conditional_edges("HumanApproval", route_approval)
        .add_conditional_edges("AnalyzeFeedback", lambda s: "ResearchAgent" if s["research_request"] else "ReviseReport",
                               ["ResearchAgent", "ReviseReport"])
        .add_edge("SaveReport", END)
        .add_edge("RejectReport", END)
        .add_edge("HandleFailure", END)
        .compile(checkpointer=checkpointer)
    )
