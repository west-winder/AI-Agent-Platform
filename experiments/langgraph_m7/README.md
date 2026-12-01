# Stage 4 · M7-4 Reliability & Streaming

用一篇模拟论文观察 LangGraph 如何重试单个节点、处理节点超时，以及如何在流式重试后提交一份完整报告。实验运行在 Python 3.12 和 LangGraph 1.2.22 上，模型、输入及检查点均在本地。

```text
START → ParsePaper → GenerateReport ─────────→ FinalizeReport → END
                            │
                            └─ Error Handler → HandleFailure ──→ END
```

| 代码 | 职责 |
| --- | --- |
| `state.py` | 定义模拟论文输入、报告 State 和结构化业务失败。 |
| `workflow.py` | 解析标题与摘要，调用流式 `FakeListChatModel`，配置原生重试和超时。错误处理器读取 `NodeError`，预期错误用 `Command` 写入 State 并路由到 `HandleFailure`，未知异常原样向上传播。 |
| `event_adapter.py` | 将真实 `messages` 和 `custom` 流转换为应用事件。模拟消费者维护临时预览、已提交文本及失败记录。 |
| `demo.py` | 跑一次部分输出后重试成功的任务，逐条打印流事件、消费者状态和检查点历史。 |
| `tests/`、`evidence/` | A1～A5、B1～B4 的实际 Runtime 测试、原始输出及回归记录。 |

## 运行

以下命令从仓库根目录执行。已有 M5 虚拟环境时，可以直接复用其已安装的对应版本。全新环境可以使用实验内的依赖清单安装。已经安装依赖后，Demo 和测试均可离线执行，无需 API Key 或数据库。Windows 上 Python 的异步事件循环需能打开本机环回套接字。

```powershell
# 已有 M5 环境
$m7Python = './experiments/langgraph_m5_persistence/.venv/Scripts/python.exe'

# 或创建独立环境
# python -m venv experiments/langgraph_m7/.venv
# $m7Python = './experiments/langgraph_m7/.venv/Scripts/python.exe'
# & $m7Python -m pip install -r experiments/langgraph_m7/requirements.txt

& $m7Python -m experiments.langgraph_m7.demo
& $m7Python -m pytest -v -s experiments/langgraph_m7/tests
```

每次实验使用新的消费者。需要观察检查点时，使用 `InMemorySaver`、新的 `thread_id` 和 `durability="sync"`。`scenario` 默认是 `normal`。可选 `transient`、`exhausted`、`invalid` 或 `unknown` 验证不同错误路径。超时场景由 A5 测试传入 `TimeoutPolicy`，其中 `stall` 会一直等待运行时取消。Demo 和测试禁用远程追踪。

## 代码阅读顺序

1. 从 [Workflow](workflow.py) 的 `build_graph` 进入 `generate_report`，对照 [A1～A4 测试](tests/test_reliability.py)。每次尝试在节点入口拿到框架的 `task_id` 和从 1 开始的 `node_attempt`。重试只覆盖 `TransientReportError` 与 `NodeTimeoutError`，默认最多执行 3 次，含首次。普通错误由节点抛出，原生 handler 接管符合业务约定的异常。
2. 看 A5 的相同等待序列如何在 `refresh_on="heartbeat"` 下运行。只有 `runtime.heartbeat()` 刷新空闲计时器，`progress` 事件仍可独立发出。硬上限在有心跳时也会触发。单次尝试超时后，新的尝试与后续节点仍可完成。 [LangGraph Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
3. 从 [Demo](demo.py) 跟进 [Event Adapter](event_adapter.py)。`messages` 的片段和 `langgraph_node` 来自 LangGraph，`m7_task_id` 与 `m7_attempt` 由节点把原生运行时字段传入模型 metadata。`token_delta` 是适配后的应用事件，`attempt_started`、`attempt_failed`、`attempt_succeeded` 和 `progress` 是通过 `get_stream_writer()` 放入原生 `custom` 流的应用事件。
4. 跟进 [B1～B4 测试](tests/test_streaming.py)。第一次尝试的片段已经送达消费者。失败时清空临时预览并保留诊断，第二次尝试从空预览开始。`attempt_succeeded` 在节点返回前发出，随后的 `updates` 会显示节点写入的增量，`values` 才展示合并后的 State。消费者只在收到 `status=completed` 的 `values` 后采用正式 `report`。用 `tasks`、`get_state()` 和 `get_state_history()` 对照任务结束与状态提交。 [LangGraph Streaming](https://docs.langchain.com/oss/python/langgraph/streaming) · [LangGraph Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

`tasks` 在本版本以任务为单位，两次尝试可以共享一个任务 ID。已发出的片段由应用消费者清除。运行时超时的 `NodeTimeoutError` 在节点外形成，节点内的 `attempt_failed` 只描述节点捕获并重新抛出的普通异常。超时重试通过下一次 `attempt_started` 和测试中的原生重试日志观察。完整实测与边界见 [验收记录](ACCEPTANCE.md)。
