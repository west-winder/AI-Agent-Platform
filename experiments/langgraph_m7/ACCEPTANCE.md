# M7-4 实验验收记录

ChatGPT Code Review 已通过，未发现需要修复的问题。2026-12-01 正式复跑 A1～A5、B1～B4 和相关离线回归。Stage 4 进度更新为 **M7 COMPLETE / FROZEN**、**M8 NEXT**。

M7 实测环境为 Windows、Python 3.12.9、LangGraph 1.2.22、LangChain Core 1.8.1、LangGraph Checkpoint 4.3.2 和 pytest 9.2.0。 [运行环境记录](evidence/environment.txt)

## 正式验收结果

| 范围 | 实测 |
| --- | --- |
| M7-4 全量 | 14 项通过，0 失败、0 跳过，3.60 秒。 |
| M5 离线回归 | 12 项通过，0.82 秒。筛除 7 项 PostgreSQL 用例。 |
| M6 离线回归 | 17 项通过，0.84 秒。筛除 3 项 PostgreSQL 用例。 |
| M4-8 离线回归 | 9 项通过，8.76 秒。保留 1 条既有的 `MCPAdapter` Beta 警告。 |
| 依赖检查 | M5 共享环境和 M4-6 测试环境的 `pip check` 均通过。 |

[正式复跑原始输出](evidence/pytest_final.txt)

## A · Reliability

| 项目 | 结果 | 观察与断言 |
| --- | --- | --- |
| A1 正常执行 | 通过 | 原生 `tasks` 依次启动 `ParsePaper`、`GenerateReport`、`FinalizeReport`。最终 State 包含已解析的标题、摘要、完整 `draft` 和 `report`，`status=completed`，`failure=None`。 |
| A2 临时故障 | 通过 | `ParsePaper` 只运行一次。`GenerateReport` 从入口发出两次 `attempt_started`，编号为 1、2。第一次失败，第二次完成，原生 `updates` 只有一条 `GenerateReport` 写入，内容为第二次的完整草稿。 |
| A3 重试耗尽 | 通过 | `max_attempts=3` 时共执行三次，含首次。第三次失败后出现一次原生 handler 的任务结果，接着进入 `HandleFailure`。handler 读取 `NodeError.node` 和 `NodeError.error`，用 `Command` 写入节点名、异常类型、错误信息并路由。最终 `status=failed`，草稿和报告均为空。 |
| A4 不可重试异常 | 通过 | `InvalidReportRequest` 执行一次，经 handler 转成业务失败。未知 `RuntimeError` 执行一次，同一个异常对象经 handler 向调用者传播。调用者收到原始类型和消息，`HandleFailure` 未被调度。 |
| A5 节点超时 | 通过 | 对异步等待分别触发 `run`、`idle` 两类 `NodeTimeoutError`。0.50 秒 `idle_timeout` 下，五个间隔 0.15 秒的心跳允许节点完成。同一等待序列只发 `progress` 时触发 `idle`，有心跳但同时设置 0.50 秒 `run_timeout` 时触发 `run`。另一个场景在首次尝试超时后由原生重试启动第二次，随后完成 `FinalizeReport`。断言检查超时种类、重试日志、进展序列和最终状态。 |

## B · Streaming / Debug

| 项目 | 结果 | 观察与断言 |
| --- | --- | --- |
| B1 Updates / Values | 通过 | 真实 `astream(version="v2")` 产生 3 个按节点命名的 `updates` 和 4 个 `values`，包括输入快照。`GenerateReport` 更新只带 `draft`，完整快照继续包含论文输入、字段和状态。 |
| B2 Messages / Custom | 通过 | `FakeListChatModel.astream` 产生可拼接成完整报告的 `AIMessageChunk`，原生消息 metadata 中节点为 `GenerateReport`。任务 ID 与原生 `tasks` 一致。`get_stream_writer()` 发出的开始和成功事件通过 `custom` 收到。 |
| B3 流式重试与隔离 | 通过 | 首次 7 个原生片段形成 `Discard`，提交前已在临时预览可见。消费者收到 `attempt_failed` 时清空预览并保留失败详情。第二次同任务 ID、不同尝试编号的第一个片段把空预览变为 `P`。成功信号、草稿增量、已合并草稿、报告终态依次可见，最终展示与检查点报告完全相同。 |
| B4 Debug / Checkpoint | 通过 | 用 `InMemorySaver`、`tasks`、`get_state()`、`get_state_history()` 对照两个场景。重试成功时，任务结果只有完整草稿，检查点先保存草稿再保存报告。耗尽重试时，任务结果保留异常且结果增量为空，检查点 Step 2 的下一节点为 `HandleFailure`，历史和终态的 `draft`、`report` 均为空。 |

### B3 演示证据

同一个 `GenerateReport` 任务的两次尝试共享 ID `64f4922b-f422-1d90-0008-ace64a09038f`。

| JSONL 行 | 实际事件与消费者状态 |
| --- | --- |
| 7–15 | 尝试 1 开始，`messages` 逐字形成 `Discard`。失败事件记录 `TransientReportError` 后，预览清空。 |
| 16–46 | 尝试 2 从空预览开始，收到 `P` 后继续累积为完整报告。 |
| 47–50 | `attempt_succeeded` 先到达，随后收到 `GenerateReport` 增量和合并草稿后的 `values`，此时消费者的 `committed` 仍为空。 |
| 52–55 | `FinalizeReport` 产出报告增量，终态 `values` 到达后消费者提交 `Paper: Graphs\nFinding: Stable.`。最终 State 和展示文本相同，首试失败仍保存在诊断列表。 |

[逐事件 Demo 原始输出](evidence/stream_retry.jsonl)

## Code Review 前的测试证据

| 范围 | 实测 |
| --- | --- |
| M7-4 | 14 通过，0 失败、0 跳过。 [pytest 原始输出](evidence/pytest_m7.txt) |
| M5 离线回归 | 12 通过，7 项 PostgreSQL 用例被筛除。 [pytest 原始输出](evidence/pytest_m5_offline.txt) |
| M6 离线回归 | 17 通过，3 项 PostgreSQL 用例被筛除。 [pytest 原始输出](evidence/pytest_m6_offline.txt) |
| 依赖检查 | 复用仓库现有 M5 虚拟环境，`pip check` 通过。 [环境输出](evidence/environment.txt) |

## 边界

- 本实验的消费者按顺序消费单次报告任务的流。展示层负责丢弃旧预览，失败诊断保留在消费者实例中。`tasks` 按任务报告结果，单次尝试从应用事件观察。运行时超时在节点外形成，A5 通过原生异常和重试日志观察该路径。
- 超时依赖异步协作取消。A5 用分段等待覆盖心跳和硬上限，耗时只作为日志证据。Windows 沙箱阻止了 Python 异步循环的本机套接字初始化，本轮实测在允许本机环回的执行环境中完成。
- 检查点只保存在本地进程内存，B4 验证 State 和任务写入的边界。模型使用固定文本，无真实模型、数据库或外部应用集成。
- 正式交付范围为 `experiments/langgraph_m7/` 和根目录 `README.md` 中的 Stage 4 进度更新。
