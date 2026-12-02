# Stage 4 状态记录

更新于 2026-12-02（Asia/Shanghai）。Stage 4 — LangGraph + Agent Workflow **COMPLETE / FROZEN**，覆盖 M1～M8。当前项目版本沿用 **v0.5**。Stage 4 的交付是隔离的学习实验与复习资料。

| 范围 | 状态 | 主要成果和证据 |
| --- | --- | --- |
| M1～M2 | COMPLETE / FROZEN | 基础学习已完成。仓库的独立 Stage 4 实验从 M3 开始。 |
| M3 | COMPLETE / FROZEN | 最小 Runtime、Super-step、Send、Reducer、并行汇聚和子图。12 项通过。 [M3 实验](../experiments/langgraph_m3/README.md) |
| M4 | COMPLETE / FROZEN | LangChain 基础、LLM 节点、Agent Loop 和 RAG／MCP／Memory 集成。M4-8 离线集成 9 项通过。 [M4 基础](../experiments/langchain_m4_foundations/README.md) · [M4-8 集成验收](../experiments/langgraph_m4_integrated_agent/README.md) |
| M5 | COMPLETE / FROZEN | Checkpointer、Pending Writes、跨进程恢复、Durability 与订单幂等。全量 19 项通过。 [M5 实验](../experiments/langgraph_m5_persistence/README.md) |
| M6 | COMPLETE / FROZEN | 人工审批、版本绑定、跨进程恢复和模拟发送幂等。全量 20 项通过。 [M6 验收](../experiments/langgraph_m6/ACCEPTANCE.md) |
| M7 | COMPLETE / FROZEN | 节点重试、超时、错误路由和流式预览恢复。全量 14 项通过。 [M7 验收](../experiments/langgraph_m7/ACCEPTANCE.md) |
| M8 | COMPLETE / FROZEN | Research Report Agent 集成调研、修订、审批和正式保存。P2-01 修复后的全量 24 项通过，含 2 项真实 PostgreSQL 跨进程用例。 [M8 验收](../experiments/langgraph_m8/ACCEPTANCE.md) |

M8-2 实验与验收证据由提交 `416afaf` 收口。M8-3 交付 [Stage 4 知识复习手册](stage4_knowledge_review.md)，按阶段决定跳过额外的 M8 源码阅读环节。上表是各实验的既有验收记录，本轮核对文档和 Git 交付。

Stage 5 为 **NEXT**，方向是 Agent 核心知识体系、架构设计与面试准备。后续以收集到的真实面经为主要规划依据，具体模块划分待定。 [项目路线图](../README.md#current-stage)
