# Stage 4 M8-2 · Research Report Agent

这个独立实验用一个工作流管理调研报告的生成、修订、审批和保存。调研子图使用确定性模拟模型和本地资料语料，Demo 和模型推理均可离线运行。正式报告保存到独立的 SQLite 文件。跨进程专项使用 PostgreSQL 保存图检查点。

## 运行

从仓库根目录运行以下 PowerShell 命令。已有 M5 实验环境可直接复用，依赖版本见 [requirements.txt](requirements.txt) 和 [M5 锁文件](../langgraph_m5_persistence/requirements.lock.txt)。

```powershell
$m8Python = 'experiments/langgraph_m5_persistence/.venv/Scripts/python.exe'
& $m8Python -X utf8 -m experiments.langgraph_m8.demo
& $m8Python -X utf8 -m experiments.langgraph_m8.demo --retry-stream
& $m8Python -X utf8 -m pytest experiments/langgraph_m8 -v -m 'not postgres'
```

也可以创建独立的 Python 3.12 环境，再用该环境的解释器运行上述命令。

```powershell
python -m venv experiments/langgraph_m8/.venv
$m8Python = 'experiments/langgraph_m8/.venv/Scripts/python.exe'
& $m8Python -m pip install -r experiments/langgraph_m5_persistence/requirements.lock.txt
```

Demo 用 `InMemorySaver` 运行一轮版本 1 审批，提交「补充资料：成本；请分点」，再批准并保存版本 2。审批由 Demo 调用方通过 `Command(resume=…)` 提交。用 `--database .\m8-reports.sqlite` 可保留 SQLite 文件。默认文件随 Demo 退出清理。

模拟资料主题为「校园屋顶光伏」，已知事项包括「概况」「效果」和「成本」。报告支持「简洁」「精简」「分点」「要点」等表达反馈。补充调研使用「补充资料：事项甲、事项乙；表达要求」。检索到的资料和报告引用均来自实验固定语料。

## 执行路径

```mermaid
flowchart TD
    START --> InitializeTask --> ResearchAgent --> RouteResearch
    InitializeTask -->|输入无效| HandleFailure
    RouteResearch -->|completed 或 partial| GenerateReport --> HumanApproval
    RouteResearch -->|failed| HandleFailure
    GenerateReport -->|重试耗尽| HandleFailure
    HumanApproval -->|approve| SaveReport --> END
    HumanApproval -->|reject| RejectReport --> END
    HumanApproval -->|revise| AnalyzeFeedback
    HumanApproval -->|审批无效或修订额度耗尽| HumanApproval
    AnalyzeFeedback -->|补充资料| ResearchAgent
    AnalyzeFeedback -->|调整表达| ReviseReport --> HumanApproval
    ReviseReport -->|重试耗尽| HandleFailure --> END
```

- **父子图通信**。父图 `ResearchAgent` 是普通包装节点，传入主题和本轮事项，只取结构化 `ResearchResult`。子图用 `HumanMessage → AIMessage → ToolMessage → AIMessage` 执行检索循环。父图通过 `RouteResearch` 读取结果，把有效资料按 ID 合并并重新计算缺口。首次调研没有可用资料，或补充调研完全失败，均会进入失败分支。补充失败时保留已提交草稿和此前有效资料。
- **父子图持久化**。父图按 `thread_id` 保存任务和审批进度。调用方为每份任务分配独立线程。子图默认 `compile()`，从父调用继承 saver。每次新调研创建自己的任务命名空间并从一条 HumanMessage 开始。故障恢复复用同一次调研的命名空间。子图私有消息仍保存在自己的检查点，父图状态只持有结构化结果。[LangGraph Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)
- **可靠执行**。子图每次至多 5 轮 LLM，在第 5 轮仍请求工具时结束，共可执行至多 4 次逻辑检索。已知瞬时检索故障由子图 ToolNode 重试，已知流式报告故障由生成节点重试，每个节点任务最多 3 次尝试。单个事项重试耗尽后，ToolNode 返回包含诊断的错误回执，LLM 在剩余预算内选择其他事项。未知异常继续抛出，原节点保留待恢复状态。每份报告最多修订 3 次，达到上限后仍能批准或拒绝当前版本。
- **预览与审批**。临时文本归属于 `task_id + attempt`，流失败即清空本次预览并保留诊断。成功的流事件只表示生成完成。流消费端从父图 `values` 读取已提交草稿，从审批暂停的快照读取版本和请求 ID。旧版本审批或格式无效的反馈会收到当前版本的新暂停。
- **业务幂等**。`InitializeTask` 生成一次任务键并随检查点持久化。`SaveReport` 再次核对批准版本。SQLite 以任务键为主键，用 `BEGIN IMMEDIATE` 保护查询和插入。相同键与完整相同的已批准载荷返回原报告 ID，同键异载荷抛出冲突。SQLite 事务提交后可以安全重放尚未完成的图节点。调用入口使用 `durability="sync"`，因此进入保存节点前，审批状态已持久化。

## PostgreSQL 专项

复用 M5 的 `open_postgres_saver()`、`M5_POSTGRES_URI` 和 `agent_platform_m5_lab` 库名约定。连接须指向本机回环地址。测试夹具调用 `PostgresSaver.setup()`，为每个用例分配独立线程，结束时只删除本用例的检查点。

```powershell
$env:M5_POSTGRES_URI = Read-Host -MaskInput '输入本机 M5 实验库连接字符串'
& $m8Python -X utf8 -m pytest experiments/langgraph_m8 -v
& $m8Python -X utf8 -m pytest experiments/langgraph_m8 -v -s -m cross_process
Remove-Item Env:M5_POSTGRES_URI
```

如果未配置连接，PostgreSQL 用例会显示跳过。T7 和 T8 都要求在新的 Python 进程中重开同一线程。相关断言、PID、检查点和流事件见 [验收记录](ACCEPTANCE.md)。源码阅读顺序见 [代码阅读指南](CODE_WALKTHROUGH.md)。
