# M8-2 验收记录 · 2026-12-02

P2-01 修复后，全量 pytest **24 项通过，耗时 10.81 秒**，包含 22 项离线用例和 2 项 PostgreSQL 跨进程用例，均已执行。使用 Python 3.12.9、LangGraph 1.2.22、LangChain Core 1.8.1、PostgresSaver 3.2.1 和 PostgreSQL 18.4。专项目标为本机临时 PostgreSQL 实例中的 `agent_platform_m5_lab`，沿用 M5 的回环连接和数据库校验。测试完成后，三张 PostgreSQL 检查点数据表均为 0 行。[pytest 原始输出](evidence/pytest.txt) · [运行环境与 pip check](evidence/environment.txt) · [PostgreSQL 验证](evidence/postgres.txt)

## 核心场景

| 编号 | 结果 | 实际检查 |
| --- | --- | --- |
| T1 | 通过 | 两份来源生成版本 1，人工批准前 SQLite 为零行，保存后为一行且载荷与批准草稿一致 |
| T2 | 通过 | 父图快照和流式父状态中没有私有消息字段。调研两次分别从一条 HumanMessage 开始，子图检查点各有独立命名空间 |
| T3 | 通过 | 有部分来源时报告列出明确缺项。无可用来源时失败，补查彻底失败时保留上一草稿与有效资料 |
| T4 | 通过 | 精简表达生成新版本，调研计数仍为 1，无第二次子图事件。拒绝后 SQLite 为零行 |
| T5 | 通过 | 补查预算材料后按 ID 合并三份来源，旧版本批准被拒绝，版本 2 重新审批后保存。额外验证已补齐的缺项会移除 |
| T6 | 通过 | 第一次流发出文本后失败，预览清空并记下异常。第二次提交版本 1。连续三次失败时无新草稿，修订失败时保留旧草稿 |
| T7 | 通过 | 三个独立进程依次注入 ToolNode 故障、从子图检查点完成调研、从父图审批暂停批准和保存 |
| T8 | 通过 | 保存进程在 SQLite 提交后以退出码 86 中止。新进程从 `SaveReport` 重放并取回同一报告 ID，SQLite 行数保持为 1 |

边界用例还覆盖 5 轮 LLM 上限、3 次修订上限、检索与报告节点最多 3 次尝试、未知研究和报告异常直接传播、无效输入、审批版本类型校验、保存节点二次核验版本、并发幂等写入和同键异载荷冲突。

## P2-01 回归

修复前，新增 `partial` 用例复现了「概况」尝试三次后直接结束，遗漏「效果」检索。修复后，子图按工具调用 ID 记录失败事项，继续查询其他事项并累计失败诊断。

| 场景 | 修复后结果 |
| --- | --- |
| 「概况」耗尽重试，「效果」检索成功 | `partial / retrieval_exhausted`。草稿说明缺少「概况」 |
| 「概况」耗尽重试，「成本」返回覆盖两项的资料 | `completed / answered`。缺口为空，保留「概况」的失败诊断 |
| 仍有事项待检索时耗尽 5 轮 LLM 预算 | `partial / llm_limit`。保留失败诊断和所有未覆盖事项 |

[三个新增用例的 pytest 输出](evidence/pytest.txt#L50)

## 故障恢复及流式证据

- **T7**。PID 24032 在子图第 2 轮请求「效果」时抛出注入异常。子图检查点 `1f1ee271-287c-6b3d-8004-073cf7c69242` 保留 4 条私有消息，下一节点为 `ToolNode`。PID 26840 在同一命名空间只重做「效果」，随后进入第 3 轮，父图停在审批检查点 `1f1ee271-352f-673e-8004-2bc653407071`。PID 18368 从该检查点批准版本 1 并写入一条 SQLite 记录。[跨进程记录](evidence/pytest.txt#L9)
- **T8**。PID 2964 在 SQLite 插入并提交后退出。PID 2732 读取的 PostgreSQL 检查点 `1f1ee271-5d75-618e-8005-8662ac667c12` 保留已批准版本 1，下一节点为 `SaveReport`，父图尚无报告 ID。重放事件为 `replayed`，SQLite 中的一条记录继续使用 `e598046943284dd3820e419f7d64e514`。[跨进程记录](evidence/pytest.txt#L24)
- **首次验收的 Demo 流式记录**。版本 1 第一次尝试含临时文本，`preview_failed` 后预览为空。第二次尝试成功后出现 `draft_submitted`。补充成本后提交并审批版本 2，最后出现 SQLite 插入事件。[JSONL](evidence/stream.jsonl)

## 冻结模块离线回归

| 套件 | 结果 |
| --- | --- |
| M4-8 集成 Agent | 9 通过，1 条既有 MCPAdapter Beta 导入提示 |
| M5 持久化 | 12 通过，7 项 PostgreSQL 用例按离线筛选排除 |
| M6 人工审批与业务副作用 | 17 通过，3 项 PostgreSQL 用例按离线筛选排除 |
| M7 可靠执行与流式输出 | 14 通过 |

首次验收共 52 项通过。本次复核针对 M8 全量测试。[回归原始输出](evidence/regression.txt)

## 依赖及差异检查

- `pip check` 返回 0，输出 `No broken requirements found.`。[依赖检查](evidence/environment.txt)
- `git diff --check` 返回 0。另用临时 Git 索引将未跟踪的 M8 文件纳入相同检查，返回 0。[差异检查](evidence/git-diff-check.txt)

## 变更清单

| 路径 | 内容 |
| --- | --- |
| `state.py`、`research.py`、`fakes.py` | 父子契约、调研循环、确定性模型和语料 |
| `workflow.py`、`streaming.py`、`report_store.py` | 父工作流、流式消费、SQLite 正式报告存储 |
| `demo.py`、`requirements.txt`、`pytest.ini` | 运行入口、版本声明、pytest 配置 |
| `tests/` | 离线测试、PostgreSQL 专项和独立进程入口 |
| `README.md`、`CODE_WALKTHROUGH.md`、`ACCEPTANCE.md`、`evidence/` | 使用指南、源码导航、验收及原始记录 |
