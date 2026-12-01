import asyncio
import json
import os
from dataclasses import asdict

from langgraph.checkpoint.memory import InMemorySaver

from .event_adapter import ReportConsumer
from .workflow import SAMPLE_PAPER, build_graph


async def main() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "m7-streaming-demo"}}
    consumer = ReportConsumer()
    async for part in graph.astream(
        {"paper": SAMPLE_PAPER, "scenario": "transient"}, config,
        stream_mode=["messages", "custom", "tasks", "updates", "values"],
        version="v2", durability="sync",
    ):
        event = consumer.accept(part)
        if event is not None:
            row = {"event": asdict(event), "display": consumer.display_text,
                   "committed": consumer.committed_text}
        elif part["type"] in ("updates", "values"):
            row = {"state": part["data"], "committed": consumer.committed_text}
        elif part["type"] == "tasks":
            task = part["data"]
            row = {"task": task["name"], "task_id": task["id"],
                   "phase": "start" if "input" in task else "result"}
        else:
            continue
        print(json.dumps({"source": part["type"], **row}, ensure_ascii=False))

    snapshot = graph.get_state(config)
    print(json.dumps({"final_display": consumer.display_text, "final_state": snapshot.values,
                      "retained_failures": [asdict(event) for event in consumer.failures]}))
    for snapshot in graph.get_state_history(config):
        print(json.dumps({"checkpoint_step": snapshot.metadata["step"],
                          "next": snapshot.next, "state": snapshot.values}))


if __name__ == "__main__":
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2"):
        os.environ[name] = "false"
    asyncio.run(main())
