# Stage 4 核心专业知识复习手册

适用项目为 AI Agent Platform。依据 2026-12-02 的仓库收口记录，面向知识复习、架构讨论与面试。当前阶段状态见 [Stage 4 状态记录](stage4_status.md)，自研运行时的背景见 [Stage 3 复习手册](stage3_knowledge_review.md)。

## 1. 一页总览

```text
LangChain 组件    Prompt → ChatModel → Parser
LangGraph 编排    State → Node → 更新 State → Edge 决定下一步
Agent 决策        模型请求工具 → 程序调用工具 → 结果反馈模型 → 继续或结束
可靠执行          Checkpointer 保存图进度 → 同一 Thread 恢复
业务提交          当前版本审批 → 业务事务 → 按幂等键返回同一结果
```

**【实验】** 表示仓库有实现和证据，**【理论】** 表示本阶段作为概念复习。M1～M2 依据阶段学习结论收口，仓库中的独立实验从 M3 起可追溯。下文引用的框架行为以实验锁定版本为准，核心为 Python 3.12.9、LangChain Core 1.8.1、LangGraph 1.2.22、LangGraph Checkpoint 4.3.2、PostgresSaver 3.2.1 和 LangGraph Prebuilt 1.1.2。具体适配器版本按实验分别锁定。 [M4 基础锁文件](../experiments/langchain_m4_foundations/requirements.lock.txt) · [M5 锁文件](../experiments/langgraph_m5_persistence/requirements.lock.txt) · [M8 运行环境](../experiments/langgraph_m8/evidence/environment.txt)

| 复习层次 | 要回答的问题 | 仓库落点 |
| --- | --- | --- |
| 调用组件 | 模型怎样接收消息、表达工具请求和结构化决策？ | M4-2 / M4-3 |
| 执行编排 | 哪些节点能一起跑，结果何时合并，下一步由谁决定？ | M3 / M4-4 |
| 外部能力 | 资料、远程工具、用户记忆怎样进入决策？ | M4-5～M4-8 |
| 可恢复执行 | 进程退出后，哪些工作能复用，哪些任务要重做？ | M5～M8 |
| 正式业务结果 | 审批、预览和数据库提交各以什么为准？ | M6～M8 |

框架提供任务调度、状态合并、检查点、暂停恢复和事件接口。应用负责定义任务目标、允许的工具、业务终态、审批有效性和外部写入的幂等性。选型和排错时，先确定当前问题属于哪一层。

## 2. LangChain 组件与模型接口

| 概念 | 解决的问题与运行方式 | 工程注意事项 |
| --- | --- | --- |
| Runnable | 给可执行组件统一入口。用 `invoke` 或 `ainvoke` 处理单输入，用 `batch` 或 `abatch` 处理多输入，用 `stream` 或 `astream` 消费输出。普通函数可用 `RunnableLambda` 包装。 | 异步、批量与流式能力由具体组件实现。串行链前面的转换或缓冲会影响后面何时产出片段。 |
| LCEL | 用 `\|` 把有输入输出契约的组件组装成序列。前一步输出直接成为下一步输入。 | 组合前检查类型、错误和取消边界。需要跨节点状态、循环或人工暂停时，可以把 LCEL 链作为图节点内部实现。 |
| ChatModel | 接收带角色的消息，输出 `AIMessage`，也可以分次输出 `AIMessageChunk`。消息承载文本、工具调用和元数据。 | 保留 System、Human、AI、Tool 的角色。流中还可能出现只有元数据的片段。文本解析器会缩窄输出契约，工具回路通常保留完整消息对象。 |
| Structured Output | 让模型输出可交给程序的字段。可由供应商响应格式、工具式 Schema 或解析器配合实现。 | 区分服务端格式约束、客户端类型校验、业务规则。字段通过 Pydantic 校验后，仍需验证版本、来源或其他业务条件。 |
| Tool Calling | 把工具的名称、说明和参数 Schema 提供给模型。模型返回调用请求，程序实际执行，再按原 ID 回传结果。 | `bind_tools` 负责声明工具。执行、参数语义、授予权限和副作用控制由执行层负责。 |

【实验】M4-2 的 E1 是 `prompt | model | StrOutputParser()`。E2 将 `split_words` 与 `summarize_words` 两个真实函数串接，验证类型从 `str` 经 `list[str]` 到字典。E6 使用 `with_structured_output(PaperDecision, method="json_mode", include_raw=True)` 同时观察原消息、解析结果和错误，严格布尔字段拒绝字符串 `"yes"`。离线验收 22 项通过，4 项联网用例在默认运行中跳过，独立开启的 DeepSeek Smoke Test 4 项通过。DeepSeek 适配器 1.2.0 的真实结构化输出验证采用 JSON mode，结构化 Function Calling 是离线契约验证。 [M4-2 源码和证据](../experiments/langchain_m4_foundations/README.md) · [Runnable 官方参考](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable) · [ChatModel 官方文档](https://docs.langchain.com/oss/python/langchain/models)

## 3. LangGraph 基础与控制流

**State** 是图执行中的共享数据契约。可以为输入、内部状态和输出设置不同的 Schema。**Node** 用状态快照、配置或运行时上下文完成一项工作，返回需要更新的字段。**Edge** 描述调度关系。**Graph** 把这些关系编译成可调用对象。**Runtime** 调度实际任务，应用字段合并规则，并按配置连接流和持久化。节点里注入的 `Runtime` 对象还可以提供执行信息、流写入器和心跳等能力。把草稿、来源和决策放进 State，把服务句柄和连接交给运行时依赖，保存的状态才容易检查和重放。 [Graph API 官方文档](https://docs.langchain.com/oss/python/langgraph/graph-api) · [M8 状态契约](../experiments/langgraph_m8/state.py)

| 控制流 | 什么时候用 | 实验落点 |
| --- | --- | --- |
| 普通边 | 节点完成后按固定拓扑进入下一步。 | M4-5 先检索再回答。 |
| 条件边 | 节点返回状态增量，由路由函数基于更新后的状态选分支。 | M8 用审批动作进入保存、拒绝、分析反馈或重新暂停。 |
| `Command(update=..., goto=...)` | 同一处需要返回状态更新并指定后继。 | M7 已知异常的 handler 写入诊断并跳到 `HandleFailure`。若同一节点还有静态出边，静态出边也能被调度，设计时应明确谁负责路由。 |
| 反馈循环 | 执行结果成为下一次决策输入。 | M4 的工具结果回到 LLM，M8 的修订回到审批。各有独立业务终止和预算。 |

`Command(resume=...)` 从调用方补送人审响应，和节点返回的 `update/goto` 用途不同。框架的 `recursion_limit` 约束图的 super-step 数量，应用仍要定义模型轮次、检索次数、修订次数和业务终态。 [官方控制流](https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow) · [M8 工作流](../experiments/langgraph_m8/workflow.py)

## 4. 并行执行与状态合并

把 **Super-step** 理解为一次调度批次。框架先选出当前可执行的任务，各任务使用当步可见输入。并行任务完成后，Runtime 应用其更新，下一步才读取新的合并状态。节点返回后，观察者可能先收到这个节点的 `updates`。M3 实验用事件让 C 阻塞，确证 B 的更新已经可见、D 仍未开始，解除阻塞后 D 读到 B、C 两份结果。 [M3 Super-step 实验](../experiments/langgraph_m3/superstep_demo.py) · [Graph API 官方文档](https://docs.langchain.com/oss/python/langgraph/graph-api)

- **Reducer** 是字段级合并规则。默认更新替换单个字段的先前值。同一步有多个任务写入同一个普通字段时，需要合适的 Reducer 或拆分字段。M3 用 `Annotated[list[Result], operator.add]` 累加各 worker 返回的单元素列表。应用决定稳定顺序和去重规则，M3 按 `chapter_id` 排序。消息历史用 `add_messages` 时按消息 ID 合并，用新 ID 追加，同 ID 更新原记录。
- **Send** 在路由时创建带独立输入的任务。M3 的 `send_chapters` 为每个章节分别生成分析和引用检查任务，Python 循环构造 `Send`，真正调度由 Runtime 执行。测试验证 1、3、5 个章节分别启动 2、6、10 个 worker。
- **汇聚** 是拓扑和结果契约共同定义的。M3 两类 worker 同处一个父图 super-step，引用 wrapper 等子图返回后才完成，报告下一步只触发一次。面对深度不同或带循环的分支，应明确汇合条件和预期结果标识，再验证并发、缺失和重复场景。

【实验】M3 正式记录 12 项通过，覆盖真正并发、阻塞分支、空输入和任务汇聚。 [论文图源代码](../experiments/langgraph_m3/paper_review.py) · [实验说明和证据](../experiments/langgraph_m3/README.md)

## 5. Agent Loop、RAG、MCP 与 Memory

一轮 Agent Loop 可以拆成三步。模型发出带名称、参数和 ID 的 `AIMessage.tool_calls`。工具节点调用相应处理器并生成带原 `tool_call_id` 的 `ToolMessage`。模型读取结果后继续选工具或给出最终回答。M4-4 用脚本消息验证真实 ToolNode 调用和 ID 配对，离线验收 7 项通过。M4-8 业务预算最多 3 次 Agent LLM 调用，末轮仍请求工具时，为每个未执行的请求补上对应说明。记忆提取模型是独立调用。 [M4-4 Agent Loop](../experiments/langgraph_m4_agent_loop/README.md) · [M4-8 Agent 图](../experiments/langgraph_m4_integrated_agent/agent_graph.py)

| 能力 | 解决什么问题 | 【实验】项目落点及边界 |
| --- | --- | --- |
| RAG | 请求时检索相关资料，将正文和出处送给模型。 | M4-5 用固定检索节点先供给资料。M4-8 允许模型选择 `retrieve_knowledge`，复用 Stage 2 的检索契约，使用 Fake Retriever 和真实的 `RagRetrievedChunk` 结构。空命中传递空结果，执行异常传播。资料相关性、检索权限、引用准确性由应用验证。 |
| MCP | 用标准协议发现和调用外部工具。 | M4-6 / M4-8 使用适配器把本地 stdio Server 工具交给 ToolNode，实际验证协议往返，网页正文来自 Fixture。连接上下文覆盖整次调用。工具业务错误可成为反馈消息，断连异常继续传播。会话生命周期和边界转换由 Host 或适配层负责。 |
| Memory | 跨请求读写用户相关信息。 | M4-7 / M4-8 从按用户隔离的 Fake 服务读偏好并注入上下文，回答后根据本轮用户原话提取候选，校验通过才写回。当前 State、提交给模型的 Context、长期用户记忆各有不同的作用域。 |

M4-8 这套集成离线验收 9 项通过并保留一条 MCPAdapter Beta 提示。实际验证了消息、预算、适配和错误边界。脚本模型与预置资料使这些断言可重复。 [RAG 集成](../experiments/langgraph_m4_rag_integration/README.md) · [MCP 集成](../experiments/langgraph_m4_mcp_integration/README.md) · [Memory 集成](../experiments/langgraph_m4_memory_integration/README.md) · [集成验收](../experiments/langgraph_m4_integrated_agent/README.md)

## 6. Persistence 与跨进程恢复

**Checkpointer** 保存可继续执行的图状态。**Thread** 用 `configurable.thread_id` 组织同一条执行历史。**Checkpoint** 是其中一个步骤边界。用 `get_state` 查看 `StateSnapshot`，主要读 `values`、`next`、`tasks`、`interrupts` 和检查点配置。历史查询可按 `checkpoint_id` 定位某次快照。M5 同时验证了同 Thread 状态延续、独立 Thread 隔离和新 Saver 读回记录。 `InMemorySaver` 支持同进程实验，跨进程恢复用共享的 `PostgresSaver`。 [M5 实验](../experiments/langgraph_m5_persistence/README.md) · [Checkpointers 官方文档](https://docs.langchain.com/oss/python/langgraph/checkpointers)

**Pending Writes** 解决同一个 super-step 中有成功任务、也有失败任务的情况。在 M5 B2，`AnalyzeContent` 返回成功，但 `CheckReferences` 抛错，完整 `values` 仍未合并两路结果。成功分析已作为任务写入单独保存。新进程从同一 Thread 用 `graph.invoke(None, config=config, durability="sync")` 继续，只补跑引用检查，再合并并生成报告。完整快照与单项成功写入可以处在不同的持久化边界。 [M5 跨进程输出](../experiments/langgraph_m5_persistence/evidence/cross_process_part_b.txt)

| Durability | 保存时机 | 选型关注 |
| --- | --- | --- |
| `sync` | 等待本步检查点持久化后，再进入下一步。 | M5、M6、M8 的硬退出实验使用该模式，确保进入保存节点前所需的任务键或审批状态已落库。 |
| `async` | 持久化与下一步执行重叠，是锁定版本的默认模式。 | 减少等待，进程突然退出时，最近尚未写完的检查点可能丢失。 |
| `exit` | 把持久化集中到本次执行退出时。 | 适用于接受中途缺少持久化步骤边界的任务。 |

【实验】M5 全量 19 项通过。对照实验中，业务事务提交后、保存节点返回前中断，重执行会再次进入保存节点。没有幂等保护的对照表出现两条记录，受保护的表只留一条并返回原订单 ID。框架负责恢复可调度的工作，业务数据库负责副作用去重。 [M5 全量输出](../experiments/langgraph_m5_persistence/evidence/pytest_part_b.txt) · [官方持久化文档](https://docs.langchain.com/oss/python/langgraph/checkpointers)

## 7. 人工审批与业务幂等

**Interrupt / Resume** 把同步节点中的人审决策分成两次调用。 `interrupt(request)` 暂停并暴露请求，调用方使用同一 Thread 的 `Command(resume=response)` 提交回应。恢复时，人审节点从入口重新执行，到同一 `interrupt` 位置取得回应。因此，中断前适合构造确定性的请求，有副作用的操作放在通过校验后的独立节点。待人回复用 `Command(resume=...)`，执行故障恢复通常用 `invoke(None, ...)` 继续已有任务。 [Interrupts 官方文档](https://docs.langchain.com/oss/python/langgraph/interrupts) · [M6 审批实现](../experiments/langgraph_m6/workflow.py)

**审批版本绑定** 由业务定义。M6 邮件和 M8 报告把请求 ID 与草稿版本关联，比较回应的版本和请求 ID。修订产出新版本并清空旧批准。最终发送或保存时再校验执行确实针对已批准的当前版本。过期反馈重新展示当前审批请求，拒绝结束流程。 [M6 正式验收](../experiments/langgraph_m6/ACCEPTANCE.md) · [M8 审批实现](../experiments/langgraph_m8/workflow.py)

**业务幂等** 用稳定标识约束同一次正式业务操作。保存前把任务键随图状态持久化，业务库用唯一约束和事务完成查重与写入。同键同载荷返回同一结果，同键异载荷报告冲突。数据库提交到节点结果持久化之间仍有崩溃窗口。M6 的模拟发送中，两个进程用同一键发起两次请求，只形成一条发送记录。M8 对 SQLite 报告做了同样的硬退出验证。 [M6 模拟邮件存储](../experiments/langgraph_m6/mail_store.py) · [M8 SQLite 存储](../experiments/langgraph_m8/report_store.py)

## 8. Reliability 与 Streaming

### 8.1 失败如何进入控制流

- **Retry** 在相同节点任务上做有限尝试。M7 的 `RetryPolicy` 只接纳指定的瞬时错误和超时，`max_attempts=3` 含首次。给同一故障选定重试层，避免父节点和子节点叠加尝试次数。还要考虑调用本身是否允许重复。
- **Timeout** 限制一次节点尝试。运行超时限制总时间，空闲超时限制无进展持续时间。M7 的异步节点实测了两种 `NodeTimeoutError`。在 `refresh_on="heartbeat"` 下，显式心跳可以延长空闲时限，普通进度事件无此作用，运行总时限仍有效。异步超时依赖协作取消。外部请求应同时有合适的客户端超时。
- **Error Handler** 是恢复或失败路由的一个位置。M7 在策略耗尽后用原始 `NodeError` 生成诊断并跳转。可预期的不可重试输入错误一次即进入失败分支，未知异常继续向调用方传播。M8 的 ToolNode 在第三次已知瞬时故障时才把它转成反馈消息，随后可研究其他事项。未知故障直接抛出并保留待恢复的原工具任务。

【实验】M7 共 14 项通过，覆盖重试耗尽、未知异常、运行与空闲超时、心跳和流。故障分类、是否允许部分结果以及补偿方式由业务定义。 [M7 正式验收](../experiments/langgraph_m7/ACCEPTANCE.md) · [M7 代码](../experiments/langgraph_m7/workflow.py) · [Fault Tolerance 官方文档](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

### 8.2 看见片段和提交状态的区别

在实验使用的 `stream/astream(version="v2")` 中，一条流记录有 `type`、`ns` 和 `data`。 `messages` 提供模型消息块和元数据，`custom` 承载应用事件，`updates` 提供节点增量，`values` 提供合并后的状态视图，`tasks` 可辅助定位运行任务。子图事件可用命名空间区分。 [Streaming 官方文档](https://docs.langchain.com/oss/python/langgraph/streaming)

M7 把模型块和尝试事件关联到任务 ID 与尝试编号。第一次曾流出 `Discard`，失败事件一到，消费者清空这次预览并保留诊断。第二次结果完成后先形成状态草稿，终态才展示报告。M8 进一步把三种状态分开。预览属于一次尝试，`values` 中的草稿属于图状态，正式报告则以经过审批的 SQLite 提交为准。收到成功流事件时，应根据消费目标继续检查相应的提交或状态证据。 [M7 逐事件日志](../experiments/langgraph_m7/evidence/stream_retry.jsonl) · [M8 预览和保存日志](../experiments/langgraph_m8/evidence/stream.jsonl)

## 9. Subgraph 与架构选型

**Subgraph** 将独立决策或工作流封成可调用的图。共享状态字段时可以把编译后的子图直接作为节点使用。字段不同或需要保护内部历史时，用普通节点包装调用并显式映射输入、输出。M3 的引用检查和 M8 的调研都采用后者。调用方应基于稳定字段做路由，子图内部 Prompt、消息和计数可以在契约内独立演进。 [Subgraphs 官方文档](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)

M8 的子图默认 `compile()`，在有 saver 的父图内继承持久化，并按调用创建独立命名空间。每次新调研从新历史开始。恢复同一个失败调用时继续使用原命名空间，私有消息留在子图检查点，父图只收到调研结果。跨调用确实要保留子图记忆时，框架另有按 Thread 的持久化模式，需要单独明确它的生命周期和并发语义。关闭子图持久化时，应用应接受该图内部无法用检查点续跑。 [M8 父子图测试](../experiments/langgraph_m8/tests/test_workflow.py) · [跨进程专项](../experiments/langgraph_m8/tests/test_postgres.py) · [Subgraphs 官方文档](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)

| 架构 | 决策权 | 适用情形与代价 |
| --- | --- | --- |
| Workflow | 代码规定步骤和允许的分支，可以用模型产出供条件边消费的字段。 | 步骤和约束明确，易做审计与复现。路径变化大时，规则会逐渐复杂。 |
| Agent | 模型在允许的工具和预算内决定下一步，运行时执行并反馈。 | 任务路径依赖观察结果，探索性高。需要更多边界测试和退出控制。 |
| 混合 | 业务工作流管理权限、审批、错误归属和正式提交，Agent 处理不确定的局部决策。 | 可在审批要求明确的前提下保留调研灵活性。需要稳定的数据契约和故障边界。 |

选型时先问哪一步必须遵循确定规则，哪一步需要观察结果再判断。M8 将调研选择放在子图，将版本、正式保存和拒绝放在父图。结构化输出可以给 Workflow 提供判断依据，由代码校验并落实分支。 [Workflows and Agents 官方文档](https://docs.langchain.com/oss/python/langgraph/workflows-agents) · [M8 架构](../experiments/langgraph_m8/README.md)

## 10. ReAct、Plan-and-Execute 与 Reflection

| 模式 | 核心循环 | 取舍与验证范围 |
| --- | --- | --- |
| ReAct | 交替开展推理、行动与观察，再根据观察决定下一步。 | 适合步骤依赖环境反馈的任务，代价是更多模型往返和循环控制。M4、M8 实现了 ReAct 风格的工具反馈闭环，使用脚本模型验证工程行为。原论文的提示和基准效果属于理论参考。 |
| Plan-and-Execute | 规划器先产生任务序列，执行器完成子任务并回传结果，必要时重规划。 | 步骤明确后便于分派、估计成本和跟踪进展。初始计划可能失效，需管理依赖和重规划预算。【理论】本阶段没有独立的规划器、执行器与重规划闭环验收。 |
| Reflection | 根据评价信号检查产物或行动路径，形成反馈后再修订或尝试。 | 可以改善迭代质量，效果取决于评价信号。应限制轮次并区分评价与执行。【理论】本阶段没有自动反思闭环验收。M8 接收的是人工反馈，解析的是修订范围。 |

面试中可用同一个报告任务说明三者差异。ReAct 每次检索后再决定查什么，Plan-and-Execute 先列出待核实事项并按结果调整计划，Reflection 检查已产出的报告是否遗漏关键证据并提出修订。三种方式可用在同一系统的不同层。 [ReAct 原论文](https://arxiv.org/abs/2210.03629) · [LangChain 的 Plan-and-Execute 说明](https://www.langchain.com/blog/planning-agents) · [Reflexion 原论文](https://arxiv.org/abs/2303.11366)

## 11. Stage 3 自研 AgentRuntime 与 Stage 4 LangGraph

| 对照项 | Stage 3 自研实现 | Stage 4 图实验 |
| --- | --- | --- |
| 执行控制 | `AgentRuntime._run_loop` 维护迭代，调用 `LLMPort`，同轮工具按顺序分发。 | 用节点、条件边和图 Runtime 表达循环，可独立配置并行任务、重试和暂停。 |
| 消息与上下文 | Runtime 保留完整 History，`ContextBuilder` 按预算生成每一轮 Context，Adapter 转换供应商协议。 | State、Reducer、消息类型管理图内数据和合并。发送给模型的上下文、裁剪及资料筛选仍由应用控制。 |
| 工具与资源 | Registry/Dispatcher 查找并校验工具，MCP Host 处理注册、会话租约和生命周期。 | ToolNode 执行绑定工具并将结果关联到调用 ID。M4 的 MCP 由适配层维护连接，图不会取代 Host 的产品级责任。 |
| 进度与恢复 | 单次 Run 管理内存历史、重试、超时、取消和观测，平台另有业务持久化。 | Checkpointer 记录线程和图任务进度，Interrupt 可跨进程恢复。两阶段提交边界的副作用由业务负责幂等。 |
| 可观测性与评估 | Observer 产生结构化事件，配合进程内指标和离线评估。 | 图流可观察任务、状态和检查点，应用事件补充尝试和业务语义。流事件仍需要清晰的指标与评估口径。 |

两阶段复用相同的决策、执行、反馈思想。差别在于谁维护控制流与执行状态，以及何时需要独立恢复。Stage 4 以隔离实验验证框架机制，Stage 3 的正式 Runtime 与旧应用入口维持各自既有边界。 [AgentRuntime](../backend/agent_runtime/runtime.py) · [ContextBuilder](../backend/agent_runtime/context_builder.py) · [Dispatcher](../backend/tools/infrastructure/dispatcher.py) · [Stage 3 状态记录](stage3_status.md)

## 12. M8 Research Report Agent 综合实验

```text
初始化 → 调研子图 → 处理调研结果 → 生成草稿 → 人工审批
                                              ├─ 批准 → 保存
                                              ├─ 拒绝 → 结束
                                              └─ 修订 → 分析反馈
                                                        ├─ 补资料 → 调研子图
                                                        └─ 改表达 → 修订草稿 → 重新审批
```

**两个图各负责什么。** 子图用 `LLM → ToolNode → LLM` 选择待查事项。主图 wrapper 传入主题和事项，接收 `ResearchResult`，用 `latest_research` 记录本轮、用 `research` 保存累计有效资料。 `partial` 报告会明确列出缺项，本轮调研 `failed` 时进入失败分支。补充调研按来源 ID 去重并重新计算缺口，表达修订复用已有资料。 [M8 子图](../experiments/langgraph_m8/research.py) · [M8 父图](../experiments/langgraph_m8/workflow.py)

**失败何时终止。** 单项检索最多 3 次尝试。P2-01 修复后，耗尽的事项通过原调用 ID 变为已尝试的错误回执，子图在剩余预算内继续查其他事项。最多 5 轮模型决策。后续资料补齐缺口可得到 `completed/answered`，先前错误仍留在诊断中。缺项未补齐可得到 `partial/retrieval_exhausted`，仍请求工具而轮次已耗尽时用 `llm_limit` 表示停止原因。父图最多允许 3 次修订。 [P2-01 回归与停止原因](../experiments/langgraph_m8/ACCEPTANCE.md)

**何时算真正保存。** 父图通过 PostgresSaver 保留调研、草稿和审批进度。业务 SQLite 用 `task_key` 主键和 `BEGIN IMMEDIATE` 保护查重与插入。节点先核验批准版本，再提交 SQLite，最后把 ID 写回图状态。T7 三个独立进程分别触发未知工具故障、从子图原检查点继续、从父图审批暂停继续。T8 在 SQLite 提交后以退出码 86 硬退出，恢复后返回同一报告 ID，记录数仍为 1。正式证据为 24 项通过，包含两项真实 PostgreSQL 跨进程实验。调研与报告内容使用确定性模型和语料。 [M8 验收](../experiments/langgraph_m8/ACCEPTANCE.md) · [pytest 原始证据](../experiments/langgraph_m8/evidence/pytest.txt)

## 13. 面试自测

| 问题 | 回答时应覆盖的事实 |
| --- | --- |
| 模型选了工具，谁保证它真的被安全地执行？ | 模型给出请求，执行层解析、校验和调用，程序按 ID 反馈结果，应用判断授权与副作用。 |
| 并行 B 已发出流，为什么下游 D 还没开始？ | 更新可先被观察，同一 super-step 的合并和下一步调度仍要等待边界。可引用 M3 阻塞 C 的证据。 |
| 同一批任务有一个成功、一个失败，重启后怎样继续？ | 已持久化的 Pending Writes 可被复用，恢复执行未完成任务。说明什么时候能看到完整 `values`。 |
| 人工批准后进程退出，重启后会不会重复发信或保存？ | 找到同一 Thread 的已批准检查点，节点可能重跑。靠已持久化的幂等键和业务库约束保证一次业务效果。 |
| 流式输出失败的半段文字怎么处理？ | 用任务和尝试编号找到本次预览，清除片段保留诊断，从图状态或业务回执确认最终结果。 |
| 为什么同时使用 Agent、Workflow 和 Subgraph？ | 局部路径依赖观察，适合 Agent。在审批和提交层有明确规则，适合 Workflow。子图使局部历史与父图状态隔离，并保留可检查的调用边界。 |
