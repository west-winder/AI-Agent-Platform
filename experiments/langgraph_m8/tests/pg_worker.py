"""Independent process entry for PostgreSQL recovery tests."""

import argparse
import os
from pathlib import Path

from langsmith import tracing_context

from experiments.langgraph_m5_persistence.postgres_lab import open_postgres_saver
from experiments.langgraph_m8.demo import print_json, response, thread_config
from experiments.langgraph_m8.fakes import OfflineRetriever, SAMPLE_TOPIC
from experiments.langgraph_m8.report_store import SQLiteReportStore
from experiments.langgraph_m8.workflow import build_graph


CRASH_EXIT = 86
TASK = {"topic": SAMPLE_TOPIC, "aspects": ["概况", "效果"]}


class InjectedResearchError(RuntimeError):
    pass


class BrokenRetriever(OfflineRetriever):
    def search(self, topic, aspect):
        if aspect == "效果":
            raise InjectedResearchError("模拟 ToolNode 未知执行故障")
        return super().search(topic, aspect)


def stop_after_sqlite_commit(report_id, outcome):
    print_json({"kind": "after_sqlite_commit", "report_id": report_id, "outcome": outcome, "pid": os.getpid()})
    os._exit(CRASH_EXIT)


def describe(snapshot) -> dict:
    checkpoint = snapshot.config["configurable"]
    result = {
        "checkpoint_id": checkpoint.get("checkpoint_id"),
        "next": list(snapshot.next),
        "status": snapshot.values.get("status"),
        "keys": sorted(snapshot.values),
        "task_key": snapshot.values.get("task_key"),
        "version": (snapshot.values.get("draft") or {}).get("version"),
        "approved_version": snapshot.values.get("approved_version"),
        "report_id": snapshot.values.get("report_id"),
        "approval": [pause.value for pause in snapshot.interrupts],
    }
    for task in snapshot.tasks:
        if task.state is not None and task.name == "ResearchAgent":
            child = task.state
            result["child"] = {
                "namespace": child.config["configurable"]["checkpoint_ns"],
                "checkpoint_id": child.config["configurable"]["checkpoint_id"],
                "next": list(child.next),
                "round": child.values["llm_rounds"],
                "history": [type(message).__name__ for message in child.values["messages"]],
                "errors": [failed.error for failed in child.tasks if failed.error],
            }
    return result


def run(phase: str, thread_id: str, database: Path) -> None:
    config = thread_config(thread_id)
    store = SQLiteReportStore(database)
    with tracing_context(enabled=False), open_postgres_saver() as saver:
        graph = build_graph(
            saver, store,
            retriever=BrokenRetriever() if phase == "research-fault" else None,
            after_save=stop_after_sqlite_commit if phase == "crash-save" else None,
        )
        before = graph.get_state(config, subgraphs=True)
        print_json({"kind": "before", "phase": phase, "pid": os.getpid(), "thread_id": thread_id,
                    "state": describe(before), "rows": len(store.records())})
        data = None
        if phase in ("research-fault", "start"):
            data = TASK
        elif phase in ("approve", "crash-save"):
            data = response(before.interrupts[0].value, "approve")
        try:
            for part in graph.stream(data, config, stream_mode="custom", subgraphs=True,
                                     durability="sync", version="v2"):
                event = part["data"]
                if event["kind"] in {"research_turn", "research_lookup", "report_saved"}:
                    print_json({**event, "ns": part["ns"]})
        except InjectedResearchError as error:
            if phase != "research-fault":
                raise
            print_json({"kind": "injected_exception", "type": type(error).__name__, "message": str(error)})
        after = graph.get_state(config, subgraphs=True)
        print_json({"kind": "after", "state": describe(after), "rows": len(store.records())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["research-fault", "continue-research", "start", "approve",
                                          "crash-save", "resume-save"])
    parser.add_argument("thread_id")
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    run(args.phase, args.thread_id, args.database)
