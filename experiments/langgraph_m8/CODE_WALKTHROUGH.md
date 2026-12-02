# M8-2 代码阅读指南

1. [state.py](state.py) 定义边界。父图的 `ReportState` 只有任务、结构化调研结果、草稿、审批和保存凭据。查看 `ResearchResult` 的六个字段和 `Source.covers`，后者决定合并后还缺哪些资料。
2. [research.py](research.py) 定义子图。先看 `start` 和 `llm`，再读 `route_turn → ToolNode → LLM`。ToolNode 用原工具调用 ID 回传成功结果或重试耗尽的错误。LLM 将两种回执关联到原事项，只选择尚未尝试且仍有缺口的事项。 `finish` 根据实际证据计算 `completed`、`partial` 或 `failed`，并汇总失败诊断。第五轮仍请求工具时记录 `llm_limit`。自然结束且仍缺重试耗尽的事项时记录 `retrieval_exhausted`。后来找到的来源补齐全部缺口时，记录 `answered` 并保留之前的失败诊断。
3. [workflow.py](workflow.py) 的 `research_agent` 显式传递输入并接收子图结果。 `latest_research` 保存本次结果， `research` 是累计有效证据。`route_research` 用本次状态决定继续生成或失败。 `merge_research` 用两轮结果的未覆盖项计算剩余缺口，并保留同一来源 ID 的首次快照。
4. [workflow.py](workflow.py) 的 `human_approval` 用 `interrupt` 暂停，恢复时重新基于草稿构造请求。 `analyze_feedback` 用 `PydanticToolsParser` 解析模拟模型的工具式结构化输出。只有补充资料分支重新进入子图。两条修订路径均写入新版本并暂停审批。
5. [streaming.py](streaming.py) 将 `preview_started`、`preview_delta`、`preview_failed` 归到一次生成尝试。在修订预览期间，`draft` 仍指向上次提交的版本。预期的流异常达到尝试上限时写入业务失败状态，其余异常抛出。已知检索异常采用相同的尝试上限，由实际 ToolNode 调度重试。
6. [report_store.py](report_store.py) 与 `SaveReport` 在两个持久化边界完成各自的写入。先核对版本，再提交 SQLite 事务，最后把正式报告 ID 写回图状态。`after_save` 测试钩子位于 SQLite 提交与图状态更新之间，`os._exit(86)` 验证这个窗口内的进程退出。
7. [test_workflow.py](tests/test_workflow.py) 覆盖离线路由和边界。[test_postgres.py](tests/test_postgres.py) 启动独立的 [pg_worker.py](tests/pg_worker.py) 进程，串联故障、审批暂停和恢复。在 [pytest 原始输出](evidence/pytest.txt) 中按 `phase` 对照以下字段。

| 恢复场景 | 证据字段 |
| --- | --- |
| 子图工具执行故障 | 父图 `next=ResearchAgent`，子图 `next=ToolNode`，以及子图命名空间、轮次、消息类型和异常 |
| 子图恢复与审批 | 相同子图命名空间，只重做故障查询，随后的 LLM 轮次继续递增。第二个父图检查点停在 `HumanApproval` |
| 审批跨进程恢复 | 新 PID 读取相同的审批检查点和版本并提交批准，SQLite 新增正式记录 |
| SQLite 提交后崩溃 | 退出码 86，SQLite 已有一条记录，图检查点仍显示 `next=SaveReport` 且未记录报告 ID |
| 保存节点重放 | `outcome=replayed`，报告 ID 等于崩溃前 SQLite 的记录，恢复结束后仍为一条记录 |
