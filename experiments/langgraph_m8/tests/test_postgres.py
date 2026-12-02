import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from experiments.langgraph_m5_persistence.postgres_lab import open_postgres_saver
from experiments.langgraph_m8.report_store import SQLiteReportStore
from experiments.langgraph_m8.tests.pg_worker import CRASH_EXIT


REPO = Path(__file__).resolve().parents[3]
pytestmark = [pytest.mark.postgres, pytest.mark.cross_process]


@pytest.fixture
def lab(tmp_path):
    if not os.environ.get("M5_POSTGRES_URI"):
        pytest.skip("未配置本机实验库 M5_POSTGRES_URI")
    thread_id = f"m8-pg-{uuid4().hex}"
    database = SQLiteReportStore(tmp_path / "reports.sqlite")
    database.setup()
    with open_postgres_saver() as saver:
        saver.setup()
        try:
            yield thread_id, database
        finally:
            saver.delete_thread(thread_id)


def worker(phase, thread_id, database, expected_exit=0):
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "experiments.langgraph_m8.tests.pg_worker",
         phase, thread_id, str(database.path)],
        cwd=REPO, capture_output=True, encoding="utf-8", timeout=45,
    )
    assert run.returncode == expected_exit, (run.returncode, run.stdout, run.stderr)
    records = [json.loads(line) for line in run.stdout.splitlines()]
    for record in records:
        print(json.dumps({"phase": phase, "exit": run.returncode, **record}, ensure_ascii=False))
    return records


def test_t7_postgres_child_failure_and_approval_resume_across_processes(lab):
    thread_id, database = lab
    fault = worker("research-fault", thread_id, database)
    failed = fault[-1]["state"]
    assert failed["next"] == ["ResearchAgent"] and "latest_research" not in failed["keys"]
    assert "messages" not in failed["keys"] and "llm_rounds" not in failed["keys"]
    assert len([row for row in fault if row["kind"] == "injected_exception"]) == 1
    assert [row["aspect"] for row in fault if row["kind"] == "research_lookup"] == ["概况", "效果"]
    child = failed["child"]
    assert child["next"] == ["ToolNode"] and child["round"] == 2
    assert child["history"] == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert len(child["errors"]) == 1 and "InjectedResearchError" in child["errors"][0]

    continued = worker("continue-research", thread_id, database)
    assert continued[0]["state"] == failed
    replay = [row for row in continued if row["kind"] in {"research_turn", "research_lookup"}]
    assert [row["kind"] for row in replay] == ["research_lookup", "research_turn"]
    assert replay[0]["aspect"] == "效果" and replay[1]["round"] == 3 and replay[1]["history_size"] == 5
    assert [row["ns"] for row in replay] == [[child["namespace"]], [child["namespace"]]]
    waiting = continued[-1]["state"]
    assert waiting["next"] == ["HumanApproval"] and waiting["status"] == "awaiting_approval"
    assert waiting["approval"][0]["version"] == 1 and continued[-1]["rows"] == 0
    assert failed["task_key"] == waiting["task_key"]
    assert waiting["checkpoint_id"] != failed["checkpoint_id"]

    approval = worker("approve", thread_id, database)
    assert approval[0]["state"] == waiting
    assert len({fault[0]["pid"], continued[0]["pid"], approval[0]["pid"]}) == 3
    assert approval[-1]["state"]["next"] == [] and approval[-1]["state"]["status"] == "saved"
    record, = database.records()
    assert record["report_id"] == approval[-1]["state"]["report_id"]
    assert [source["id"] for source in record["payload"]["sources"]] == ["PV-01", "PV-02"]
    assert record["payload"]["text"] == waiting["approval"][0]["text"]


def test_t8_postgres_replays_sqlite_save_after_process_exit(lab):
    thread_id, database = lab
    start = worker("start", thread_id, database)
    waiting = start[-1]["state"]
    assert start[-1]["rows"] == 0 and waiting["next"] == ["HumanApproval"]
    crash = worker("crash-save", thread_id, database, expected_exit=CRASH_EXIT)
    assert crash[0]["state"] == waiting
    assert crash[-1]["kind"] == "after_sqlite_commit" and crash[-1]["outcome"] == "inserted"
    inserted, = database.records()
    assert inserted["report_id"] == crash[-1]["report_id"] and inserted["task_key"] == waiting["task_key"]

    resumed = worker("resume-save", thread_id, database)
    before = resumed[0]["state"]
    assert before["status"] == "approved" and before["next"] == ["SaveReport"]
    assert before["report_id"] is None and before["approved_version"] == before["version"] == 1
    assert before["checkpoint_id"] != waiting["checkpoint_id"] and resumed[0]["rows"] == 1
    save_event, = [row for row in resumed if row["kind"] == "report_saved"]
    assert save_event["outcome"] == "replayed" and save_event["report_id"] == inserted["report_id"]
    assert resumed[-1]["state"]["status"] == "saved" and resumed[-1]["state"]["next"] == []
    assert database.records() == [inserted] and resumed[-1]["rows"] == 1
    assert len({start[0]["pid"], crash[0]["pid"], resumed[0]["pid"]}) == 3
