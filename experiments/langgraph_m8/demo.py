import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langsmith import tracing_context

from .fakes import OfflineModel, SAMPLE_TOPIC, TransientReportError
from .report_store import SQLiteReportStore
from .streaming import ReportView
from .workflow import build_graph


class FlakyReportModel(OfflineModel):
    """Fail after emitting a prefix on a configurable number of fixture attempts."""

    def __init__(self, failures: int = 1):
        self.failures = failures

    def stream_report(self, topic, research, style, previous):
        if self.failures:
            self.failures -= 1
            yield "临时预览（随后丢弃）"
            raise TransientReportError("模拟报告流中断")
        yield from super().stream_report(topic, research, style, previous)


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def response(request: dict, action: str, feedback: str = "") -> Command:
    return Command(resume={
        "request_id": request["request_id"], "version": request["version"],
        "action": action, "feedback": feedback,
    })


def print_json(record: dict) -> None:
    print(json.dumps(record, ensure_ascii=False), flush=True)


def run_demo(database: Path, retry_stream: bool) -> None:
    store = SQLiteReportStore(database)
    store.setup()
    graph = build_graph(InMemorySaver(), store, model=FlakyReportModel() if retry_stream else None)
    config = thread_config(f"m8-demo-{uuid4().hex}")
    view = ReportView()

    def run_step(data):
        for part in graph.stream(data, config, stream_mode=["custom", "values"], subgraphs=True,
                                 version="v2", durability="sync"):
            previous = view.draft
            view.accept(part)
            if part["type"] == "custom":
                print_json({**part["data"], "ns": part["ns"], "preview": view.preview,
                            "draft_version": view.draft["version"] if view.draft else None})
            elif view.draft is not None and view.draft != previous:
                print_json({"kind": "draft_submitted", "version": view.draft["version"], "preview": view.preview})
        snapshot = graph.get_state(config)
        return snapshot

    # 第一版只用现有证据，下一轮用审批反馈主动补充成本。
    data = {"topic": SAMPLE_TOPIC, "aspects": ["概况", "效果"]}
    for action, feedback in [("revise", "补充资料：成本；请分点"), ("approve", "")]:
        snapshot = run_step(data)
        request = snapshot.interrupts[0].value
        print_json({"kind": "approval_requested", "request": request, "next": snapshot.next,
                    "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"]})
        data = response(request, action, feedback)
    final = run_step(data).values
    record = next(row for row in store.records() if row["report_id"] == final["report_id"])
    print_json({"kind": "saved", "status": final["status"], "record": record})


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline M8 Research Report Agent")
    parser.add_argument("--database", type=Path, help="Keep the SQLite business database at this path")
    parser.add_argument("--retry-stream", action="store_true", help="Simulate a failed preview and retry")
    args = parser.parse_args()
    with tracing_context(enabled=False), TemporaryDirectory(prefix="m8-demo-") as directory:
        run_demo(args.database or Path(directory) / "reports.sqlite", args.retry_stream)


if __name__ == "__main__":
    main()
