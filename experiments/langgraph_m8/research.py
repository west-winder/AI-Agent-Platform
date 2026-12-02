from collections.abc import Callable
from typing import Annotated, Literal, TypedDict, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, RetryPolicy

from .fakes import OfflineModel, OfflineRetriever, TransientResearchError
from .state import ReportInput, ResearchResult, Source, StopReason


MAX_LLM_ROUNDS = 5
MAX_ATTEMPTS = 3


class ResearchOutput(TypedDict):
    result: ResearchResult


class ResearchState(ReportInput):
    messages: Annotated[list[AnyMessage], add_messages]
    result: ResearchResult
    llm_rounds: int


def missing(aspects: list[str], sources: list[Source]) -> list[str]:
    covered = {aspect for source in sources for aspect in source["covers"]}
    return [aspect for aspect in aspects if aspect not in covered]


def unique_sources(sources: list[Source]) -> list[Source]:
    # 同一资料 ID 优先保留首次检索的有效快照。
    by_id: dict[str, Source] = {}
    for source in sources:
        by_id.setdefault(source["id"], source)
    return list(by_id.values())


def evidence_summary(sources: list[Source]) -> str:
    return "\n".join(f"{source['finding']} [{source['id']}]" for source in sources)


def merge_research(previous: ResearchResult, latest: ResearchResult) -> ResearchResult:
    if latest["status"] == "failed":
        raise ValueError("Failed research must be routed before merging")
    sources = unique_sources(previous["sources"] + latest["sources"])
    outstanding = list(dict.fromkeys(previous["missing_information"] + latest["missing_information"]))
    gaps = missing(outstanding, sources)
    return {
        **latest, "sources": sources, "content": evidence_summary(sources),
        "missing_information": gaps, "status": "partial" if gaps else "completed",
    }


def build_research_agent(model: OfflineModel, retriever: OfflineRetriever):
    @tool(response_format="content_and_artifact")
    def search_sources(topic: str, aspect: str) -> tuple[str, dict]:
        """Look up fixture sources covering an aspect of the research topic."""
        get_stream_writer()({"kind": "research_lookup", "aspect": aspect})
        sources = retriever.search(topic, aspect)
        return evidence_summary(sources) or "未找到资料。", {"aspect": aspect, "sources": sources}

    def start(state: ResearchState) -> dict:
        return {
            "messages": [HumanMessage(content=f"{state['topic']}：{'、'.join(state['aspects'])}")],
            "llm_rounds": 0,
        }

    def lookups(state: ResearchState) -> list[tuple[str, ToolMessage]]:
        # 用原工具调用 ID 关联事项，失败回执也计入已尝试的检索。
        aspects_by_call = {
            call["id"]: call["args"]["aspect"]
            for msg in state["messages"] if isinstance(msg, AIMessage)
            for call in msg.tool_calls
        }
        return [
            (aspects_by_call[msg.tool_call_id], msg) for msg in state["messages"] if isinstance(msg, ToolMessage)
        ]

    def llm(state: ResearchState) -> dict:
        found = lookups(state)
        covered_sources = [
            source for _, msg in found if msg.status == "success" for source in msg.artifact["sources"]
        ]
        searched = {aspect for aspect, _ in found}
        pending = [aspect for aspect in missing(state["aspects"], covered_sources) if aspect not in searched]
        turn = state["llm_rounds"] + 1
        get_stream_writer()({"kind": "research_turn", "round": turn, "history_size": len(state["messages"])})
        return {"messages": [model.research_turn(state["topic"], pending, turn)], "llm_rounds": turn}

    def route_turn(state: ResearchState) -> Literal["ToolNode", "Finish"]:
        reply = cast(AIMessage, state["messages"][-1])
        if reply.tool_calls and state["llm_rounds"] < MAX_LLM_ROUNDS:
            return "ToolNode"
        return "Finish"

    def finish(state: ResearchState) -> dict[str, ResearchResult]:
        found = lookups(state)
        sources = unique_sources([
            source for _, msg in found if msg.status == "success" for source in msg.artifact["sources"]
        ])
        failures = {aspect: str(msg.text) for aspect, msg in found if msg.status == "error"}
        diagnostics = "；".join(f"{aspect}：{error}" for aspect, error in failures.items())
        gaps = missing(state["aspects"], sources)
        last = state["messages"][-1]
        stop_reason: StopReason
        if isinstance(last, AIMessage) and last.tool_calls:
            stop_reason = "llm_limit"
        elif any(aspect in failures for aspect in gaps):
            stop_reason = "retrieval_exhausted"
        elif gaps:
            stop_reason = "missing_information"
        else:
            stop_reason = "answered"
        result: ResearchResult = {
            "status": ("partial" if sources else "failed") if gaps else "completed",
            "content": evidence_summary(sources),
            "sources": sources,
            "missing_information": gaps,
            "failure_reason": diagnostics or ("未找到可用资料" if not sources else None),
            "stop_reason": stop_reason,
        }
        return {"result": result}

    def lookup_with_retry_limit(
        request: ToolCallRequest, execute: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        try:
            return execute(request)
        except TransientResearchError as error:
            info = request.runtime.execution_info
            # Policy 调度前两次重试。最终尝试才将预期失败转为业务结果，
            # 其他异常留在原 ToolNode 的待执行任务中，供父图恢复。
            if info is None or info.node_attempt < MAX_ATTEMPTS:
                raise
            call = request.tool_call
            return ToolMessage(content=str(error), name=call["name"], tool_call_id=call["id"], status="error")

    retry = RetryPolicy(max_attempts=MAX_ATTEMPTS, initial_interval=0.01, jitter=False,
                        retry_on=TransientResearchError)
    # 默认 compile() 在父节点任务作用域内继承 saver，每次调用有独立命名空间。
    return (
        StateGraph(ResearchState, input_schema=ReportInput, output_schema=ResearchOutput)
        .add_node("StartResearch", start)
        .add_node("LLM", llm)
        .add_node("ToolNode", ToolNode([search_sources], handle_tool_errors=False,
                                      wrap_tool_call=lookup_with_retry_limit), retry_policy=retry)
        .add_node("Finish", finish)
        .add_edge(START, "StartResearch")
        .add_edge("StartResearch", "LLM")
        .add_conditional_edges("LLM", route_turn)
        .add_edge("ToolNode", "LLM")
        .add_edge("Finish", END)
        .compile()
    )
