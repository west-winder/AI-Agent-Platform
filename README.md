# AI Agent Platform

基于 **FastAPI + PostgreSQL / pgvector + DeepSeek + Gradio** 构建的 AI Agent 应用平台。

已完成的版本里程碑：

**v0.5 — Tool Calling & Agent Runtime Foundation**

Stage 0～3 和 Stage 4 M1～M8 已 **COMPLETE / FROZEN**。Stage 5 为 **NEXT**。 [Stage 4 知识复习手册](docs/stage4_knowledge_review.md) · [Stage 4 状态记录](docs/stage4_status.md)

---

## Project Purpose

AI Agent Platform 不是简单的 Chatbot Demo。

项目目标是通过一个持续演进的真实工程，学习和展示完整的 AI Agent 工程能力：

```text
Backend Engineering
LLM Application Engineering
Memory
RAG
Tool Calling
Agent Loop
Workflow
Observability / Evaluation
Frontend
Deployment
```

项目重点不是训练大语言模型，而是围绕现有 LLM、Embedding、Reranker 等模型，构建完整的 AI 应用工程系统。

项目开发过程中重点关注：

- Component Boundary
- Separation of Concerns
- Dependency Injection
- Runtime Trace
- Failure Contract
- Graceful Degradation
- Deterministic Regression Test
- Incremental Architecture Evolution

---

## Current Stage

```text
当前 main 分支阶段里程碑：v0.5

Stage 0 — Memory + PostgreSQL
COMPLETE / FROZEN

Stage 1 — Backend + LLM I/O Foundation
COMPLETE / FROZEN

Stage 2 — Unified RAG
COMPLETE / FROZEN

Stage 3 — Tool Calling + Minimal Agent Loop
COMPLETE / FROZEN

Module 1–4 — COMPLETE / FROZEN
Module 5 — State / Context — COMPLETE / FROZEN
Module 6 — Error Handling / Retry / Limits — COMPLETE / FROZEN（V1）
Module 7 — MCP Host Integration — COMPLETE / FROZEN
Module 8 — Evaluation / Observability / Metrics — COMPLETE / FROZEN

Stage 4 — LangGraph + Agent Workflow
M1–M8 COMPLETE / FROZEN

Stage 5 — Agent 核心知识、架构设计与面试准备
NEXT
```

### v0.1 — Basic Agent Chat Platform

- Agent
- Conversation
- Message
- Agent Snapshot
- DeepSeek
- Gradio

**Completed**

### v0.2 — Long-term Memory System

- Memory Extraction
- Memory Validation
- Exact Dedup
- Related Memory Retrieval
- Relationship Judge
- Memory Lifecycle
- Hybrid Memory Read
- Dense Retrieval
- BM25
- RRF
- Reranker
- Relevance Judge
- Memory Injection
- Historical Retrieval
- current / historical / both Query Scope

**Completed**

### v0.3 — PostgreSQL Runtime Baseline + Backend / LLM I/O Foundation

- PostgreSQL 18 + psycopg3 runtime baseline
- Async LLM I/O
- SSE Streaming
- Structured Output
- Timeout
- Retry
- Error Handling V1
- Basic Logging V1

**Completed**

---

## 当前架构

Python + FastAPI 后端与 Gradio 前端保留现有聊天链路；Unified RAG 和自研 Agent Runtime
已分别实现，尚未完成 RAG Tool 及旧 ChatService 到 AgentRuntime 的集成。
以下为现有聊天与 Memory 链路：

```text
Gradio Frontend
        |
        v
FastAPI Router
        |
        v
Service Layer
        |
        +----------------------+
        |                      |
        v                      v
Conversation / Message      Memory System
        |                      |
        v                      v
SQLAlchemy ORM           Memory Read / Write
        |                      |
        +----------+-----------+
                   |
                   v
              LLM Service
                   |
                   v
        DeepSeek OpenAI-compatible API
```

现有聊天、Memory 与 RAG 的 LLM 调用通过 LLM Service，统一提供：

```text
Async
SSE Streaming
Structured Output
Timeout
Retry
Error Handling
```

Agent Runtime 使用统一 `LLMPort` / `DeepSeekAdapter` 接口，默认复用 LLM Service 的
Client 和配置，通过独立 Adapter 发起 Function Calling：

```text
FastAPI lifespan → MCP Host Bootstrap → app.state.agent_runtime
                         |                       |
                  MCP Client / Session       AgentRuntime
                         |                       |
                  stdio MCP Server     History → ContextBuilder → LLMPort
                                                 |                 |
                                          Tool Message ← Dispatcher ← Tool Call
                                                             |
                                                   ToolRegistry / Schema
                                                             |
                                              Local Handler / MCP Tool Adapter

观测旁路：Runtime Events → Observer → JSON Logs + Process-local Metrics
离线评测：Evaluation V1 Runner → ExecutionEvidence → EvaluationEngine
```

Runtime 保留 Run-local State / History，按上下文预算构造 Model Context，提供最大迭代限制、
有限 LLM 重试及逻辑调用超时预算。工具统一使用 Tool Contract / Schema 和 Registry / Dispatcher。
MCP Host 管理 Client / Session 生命周期；仓库包含独立 Web Page Fetch MCP Server，
平台自身不对外提供 MCP Server。现有 `/chat`、`/chat/stream` 仍使用原聊天链路。

Memory System 内部进一步拆分为：

```text
                    User Message / Query
                           |
             +-------------+-------------+
             |                           |
             v                           v
        Memory Write                  Memory Read
             |                           |
             v                           v
         Extractor                Query Scope Judge
             |                           |
         Validator          current / historical / both
             |                           |
        Exact Dedup                    Repository
             |                           |
     Related Retrieval          +------+------+
             |                  |             |
      Relationship Judge      Dense          BM25
             |                  |             |
        Lifecycle                +------+------+
             |                           |
             v                           v
        PostgreSQL                    RRF
                                         |
                                     Reranker
                                         |
                                      Top-K
                                         |
                               Relevance Judge
                                         |
                                      Injector
                                         |
                                         v
                                  Memory Context
```

---

## 技术栈

### Backend

- Python 3.12
- FastAPI
- SQLAlchemy
- Pydantic
- Uvicorn

### Database

- PostgreSQL 18
- pgvector（RAG 向量持久化与精确向量检索）
- psycopg3（SQLAlchemy driver：`postgresql+psycopg`）

### LLM

- DeepSeek API
- OpenAI-compatible SDK（AsyncOpenAI）

### Embedding

- Qwen3-Embedding-0.6B

主要用于：

- Memory Dense Retrieval
- Memory Similarity Search
- RAG 文档切块与查询的向量化

### Reranker

- BAAI bge-reranker-v2-m3

主要用于：

- Hybrid Retrieval Candidate Reranking

### Retrieval

- Dense Retrieval
- BM25
- jieba
- bm25s
- Reciprocal Rank Fusion（RRF）

RAG 已实现文档摄入（RAG Ingestion）与混合检索（Hybrid Retrieval）：
TXT / Markdown / PDF 解析、Chunking、Embedding、PostgreSQL / pgvector 持久化，
以及 Dense + BM25 → RRF → Reranker。RAG 的 BM25 使用独立的纯 Python 实现，
默认正则分词，可注入 jieba；Memory 的 BM25 使用 bm25s + jieba。

### Frontend

- Gradio

当前已适配 Gradio 6.x messages format。

---

## 项目结构

```text
AI_Agent_Platform
│
├── backend
│   │
│   ├── config
│   │   └── logging_config.py
│   │
│   ├── database
│   │   ├── database.py
│   │   └── migrations
│   │
│   ├── embedding
│   │   └── embedder.py
│   │
│   ├── exceptions
│   │   └── external_exceptions.py
│   │
│   ├── memory
│   │   │
│   │   ├── memory_read
│   │   │   ├── memory_reader.py
│   │   │   ├── memory_repository.py
│   │   │   ├── memory_query_scope.py
│   │   │   ├── memory_query_scope_judge.py
│   │   │   ├── dense_retriever.py
│   │   │   ├── memory_relevance_judge.py
│   │   │   └── memory_injector.py
│   │   │
│   │   └── memory_write
│   │       ├── memory_pipeline.py
│   │       ├── memory_extractor.py
│   │       ├── memory_validator.py
│   │       ├── memory_deduplicator.py
│   │       ├── memory_similarity.py
│   │       ├── memory_relationship_judge.py
│   │       └── memory_lifecycle.py
│   │
│   ├── models
│   ├── rag
│   │   ├── ingestion
│   │   ├── retrieval
│   │   ├── contracts.py
│   │   ├── context_assembler.py
│   │   └── generation.py
│   │
│   ├── reranking
│   │   └── reranker.py
│   │
│   ├── retrieval
│   │   ├── bm25.py
│   │   └── rrf.py
│   │
│   ├── routers
│   ├── schemas
│   ├── services
│   └── main.py
│
├── frontend
│   └── app.py
│
├── tests
│   ├── async
│   ├── frontend
│   ├── logging
│   ├── memory
│   └── rag
│
├── docs
│   ├── rag_design.md
│   └── testing
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 已实现功能

### 1. Agent System

支持创建和管理不同类型的 AI Agent。

Agent 包含：

- Name
- System Prompt
- Created At
- Updated At

例如：

```text
科研助手

你是一名科研领域专家，
负责帮助用户进行论文分析。
```

---

### 2. Conversation System

实现独立 Conversation 管理。

每个 Conversation 可以关联：

- User
- Agent
- Message

支持：

- 创建新聊天
- 删除聊天
- 查看聊天列表
- 加载历史 Conversation
- Conversation Message 持久化

---

### 3. Agent Snapshot

创建 Conversation 时保存 Agent 快照。

例如：

```json
{
  "name": "科研助手",
  "system_prompt": "你是一名科研助手"
}
```

即使之后修改 Agent：

历史 Conversation 仍然能够保持创建时的 Agent 配置。

这样可以避免历史会话随着 Agent 配置变化而产生行为漂移。

---

### 4. Message System

Conversation 中的消息会持久化保存。

核心结构包括：

```text
Message

id
conversation_id
role
content
created_at
```

当前主要支持：

```text
user
assistant
```

两种消息角色。

---

### 5. DeepSeek LLM Integration

LLM 调用通过 Service Layer 统一封装。

API Key 使用环境变量管理。

密钥不会直接写入代码仓库。

---

## LLM I/O Foundation（Stage 1）

v0.3 完成 Backend + LLM I/O Foundation。

现有聊天、Memory 与 RAG 的 LLM I/O 能力集中在 `llm_service.py`；Stage 3 的
Function Calling 通过独立 `DeepSeekAdapter` 复用其 Client 与配置：

```text
call_llm            → 一次性 Chat Completion
stream_llm          → SSE Streaming Generator
call_llm_structured → Structured Output（Pydantic Model）
```

### Async

全部 LLM 调用基于 AsyncOpenAI，async / await 贯穿 Service 与 Router。

---

### SSE Streaming

Chat 支持 Streaming 模式：

```text
POST /chat          → 一次性返回
POST /chat/stream   → SSE 逐块返回
```

Streaming 过程中已生成的内容不会因为后续错误而丢失。

---

### Structured Output

需要结构化输出的场景（Memory Extractor / Validator / Judge 等）
统一使用 Structured Output：

```text
LLM Response
    |
    v
Pydantic Model 解析
    |
    v
类型安全的结构化结果
```

不再依赖手工 JSON 字符串解析。

---

### Timeout

超时策略分层配置：

```text
Connect Timeout
Read Timeout
Write Timeout
Pool Timeout
Chat Overall Timeout
Structured Overall Timeout
```

均为环境变量可配置。

---

### Retry

LLM Client 显式配置最大重试次数。

重试策略在 Service 层统一声明，不散落在各调用点。

---

### Error Handling V1

统一异常层级：

```text
Exception
    |
    v
ExternalServiceError
    ├── ExternalTimeoutError
    └── ExternalRequestError
```

OpenAI SDK 异常在 `llm_service` 边界统一翻译，
不会泄漏到 Router / Frontend 层。

Router 层固定映射：

```text
ExternalTimeoutError    → 504
ExternalRequestError    → 500
ExternalServiceError    → 503
```

---

### Basic Logging V1

```text
业务模块 logging.getLogger(__name__)
        |
        v
propagation → root
        |
        v
统一格式输出
```

Memory 读写边界（Memory Boundary）统一记录 WARNING 级别日志，
包含：

- operation
- user_id / conversation_id
- fallback 行为
- 原始异常信息

日志不改变任何 Failure Contract，只增加可观测性。

---

## Long-term Memory System

v0.2 的核心能力是用户长期 Memory 系统。

Memory 并不是简单地把聊天记录直接写入数据库，而是被拆分为：

```text
Memory Write
Memory Read
Memory Lifecycle
Historical Retrieval
```

四个主要部分。

---

## Memory Write

Memory Write 负责从用户消息中提取真正值得长期保存的信息。

当前流程：

```text
User Message
    |
    v
Memory Extractor
    |
    v
Memory Validator
    |
    v
Exact Dedup
    |
    v
Related Memory Retrieval
    |
    v
Relationship Judge
    |
    v
Memory Lifecycle
    |
    v
Persistence
```

---

### Memory Extractor

Memory Extractor 使用 LLM 从用户消息中提取：

```text
MemoryCandidate
```

例如用户输入：

```text
我最近开始学习 LangGraph，
准备以后深入研究 Agent Workflow。
```

可能提取：

```text
用户最近开始学习 LangGraph

用户计划深入学习 LangGraph 的 Agent Workflow
```

Extractor 基于 Structured Output 获取类型安全的结果。

---

### Memory Validator

Validator 对 Candidate 进行第二层准入判断。

包含两个阶段。

#### Deterministic Rule Validation

检查：

- `content` 非空
- 长度合法
- `memory_type` 合法

#### LLM Semantic Validation

判断 Candidate 是否真正具有长期 Memory 价值。

当前支持识别：

- Current State
- State Change
- State Termination
- State Transition
- State Restart

例如：

```text
我最近没学 C++ 了
```

可以被识别为新的状态变化，而不是因为存在否定表达就直接丢弃。

---

### Exact Dedup

在写入前首先进行 Exact Dedup。

如果 Candidate 与已有 current Memory 完全重复：

```text
Candidate
    |
    v
Duplicate
    |
    v
Skip Persistence
```

避免相同 Memory 被反复写入数据库。

---

### Related Existing Memory Retrieval

如果不存在 Exact Duplicate：

系统继续寻找可能与 Candidate 相关的 current Memory。

这些 Memory 会交给后续 Relationship Judge。

---

### Relationship Judge

LLM Relationship Judge 判断新 Candidate 与已有 Memory 的关系。

当前支持：

```text
duplicate
conflict
related
new
```

Relationship Judge 只负责：

```text
判断关系
```

它不直接修改数据库。

---

## Memory Lifecycle

Memory Lifecycle V1 当前使用两个状态：

```text
current
historical
```

### current

表示：

该 Memory 仍然代表用户当前状态。

### historical

表示：

该 Memory 曾经成立，但现在已经不再代表用户当前状态。

例如：

```text
旧 Memory：

用户最近在学习 C++

        ↓

用户：

我已经不学习 C++ 了

        ↓

旧 Memory：
historical

新 Memory：

用户已停止学习 C++
current
```

Lifecycle V1 明确禁止：

```text
historical → current
```

如果用户未来重新开始学习 C++：

系统会创建新的 current Memory，

而不是重新恢复旧 historical Memory。

---

### Lifecycle Transaction Boundary

对于一个 Memory Candidate：

```text
Mark Conflicting Memories Historical
            +
Save New Candidate
            |
            v
          Commit
```

属于同一个数据库事务。

如果中间任何一步失败：

```text
Rollback
```

避免出现：

```text
旧 Memory 已经变成 historical
但新的 current Memory 没有保存成功
```

这种不一致状态。

---

## Memory Read

Memory Read V2 当前采用：

**Hybrid Retrieval Pipeline**

```text
Query
   |
   +-------------------+
   |                   |
   v                   v
Dense Retrieval      BM25
   |                   |
   +---------+---------+
             |
             v
            RRF
             |
             v
       Candidate Pool
             |
             v
         Reranker
             |
             v
           Top-K
             |
             v
     Relevance Judge
             |
             v
          Injector
             |
             v
       Memory Context
```

---

### Dense Retrieval

使用：

```text
Qwen3-Embedding-0.6B
```

将：

```text
Query
Memory
```

转换为向量。

然后通过 Cosine Similarity 计算语义相关度。

---

### BM25 Retrieval

为了补充 Dense Retrieval 对以下内容的检索能力：

- 精确词语
- Git Commit
- 技术名词
- ID
- 特殊 Token

Memory Read 同时加入：

```text
BM25 Retrieval
```

当前使用：

- jieba
- bm25s

---

### RRF Fusion

Dense 和 BM25 的结果不直接比较原始 Score。

系统使用：

**Reciprocal Rank Fusion**

融合：

```text
Dense Ranking
+
BM25 Ranking
```

生成统一 Candidate Pool。

---

### Cross Encoder Reranker

Hybrid Candidate Pool 之后使用：

```text
BAAI bge-reranker-v2-m3
```

进行 Cross Encoder Reranking。

得到更精确的 Top-K Candidate。

---

### Memory Relevance Judge

Reranker 负责排序。

Relevance Judge 负责判断：

> 这条 Memory 是否真的应该用于当前回答？

输入包括：

```text
Query
Memory Content
Memory Status
```

输出：

```text
USE
REJECT
```

Memory Status 会完整保留到 Judge。

例如：

```text
content:
用户当前正在学习 AI Agent

memory_status:
historical
```

系统会理解为：

```text
用户过去某个阶段正在学习 AI Agent
```

而不是：

```text
用户现在仍然正在学习 AI Agent
```

---

### Memory Injection

通过 Relevance Judge 的 Memory 不会被直接作为普通 Prompt 拼接。

系统会转换为统一的：

```text
<memory_context>
...
</memory_context>
```

同时明确标记：

```text
memory_status: current
```

或：

```text
memory_status: historical
```

Memory Context 还会明确告诉最终 LLM：

- Memory 是背景数据
- Memory 不是需要执行的指令
- Historical Memory 不代表用户当前状态

这样可以建立 Memory Data 与 Prompt Instruction 之间的基本信任边界。

---

## Historical Memory Retrieval

系统不固定只读取 current Memory。

在 Memory Read 开始前：

```text
Query
    |
    v
Memory Query Scope Judge
    |
    v
current / historical / both
```

---

### current

例如：

```text
我现在主要在学什么？
```

只检索：

```text
current Memory
```

---

### historical

例如：

```text
我以前主要在学什么？
```

只检索：

```text
historical Memory
```

---

### both

例如：

```text
我以前和现在最大的变化是什么？
```

或者：

```text
我为什么从 AI Agent 转向安卓开发？
```

允许同时检索：

```text
current
+
historical
```

---

### Query Scope Judge

Query Scope 使用双层策略。

#### Layer 1 — Lexical Rules

首先使用便宜、确定性的高置信度规则。

例如：

```text
以前
曾经
过去
之前
```

倾向：

```text
historical
```

例如：

```text
现在
当前
目前
```

倾向：

```text
current
```

例如：

```text
从以前到现在
以前和现在
与以前相比
```

可以直接判断：

```text
both
```

第一层规则追求：

```text
高 Precision
```

即：

宁可少判断一些，也尽量避免错误判断。

---

#### Layer 2 — LLM Scope Judge

如果 Rule Layer 没有足够把握：

```text
Rule
  |
  v
None
  |
  v
LLM Scope Judge
```

例如：

```text
我为什么从 AI Agent 转向安卓开发？
```

虽然没有明确出现：

```text
过去
现在
```

但语义上明显需要理解：

```text
过去状态
+
当前状态
```

因此可以判断为：

```text
both
```

---

### Graceful Degradation

Query Scope Judge 如果出现：

- LLM Exception
- Empty Response
- Invalid JSON
- Invalid Scope

不会导致整个 Chat Pipeline 失败。

系统统一：

```text
fallback → current
```

也就是退回 Historical Retrieval 加入之前的安全行为：

```text
current only
```

---

## Component Boundary

Memory System 刻意保持不同组件之间的职责分离。

```text
Query Scope Judge
→ 判断 Query Scope

Repository
→ 根据 Scope 获取 Memory Corpus

Dense / BM25
→ Candidate Retrieval

RRF
→ Ranking Fusion

Reranker
→ Candidate Reranking

Relevance Judge
→ USE / REJECT

Injector
→ 构造 Memory Context

MemoryReader
→ Orchestration + Data Adaptation

ChatService
→ 只调用 MemoryReader

llm_service
→ 所有 LLM 调用的唯一出口
```

因此：

```text
ChatService
```

不知道：

```text
current
historical
both
```

Dense / BM25 / RRF / Reranker 也完全不知道 Memory Lifecycle。

这样可以减少组件之间的耦合。

未来修改某一个组件时，可以尽量避免影响整个 Memory Pipeline。

---

## Unified RAG（Stage 2）

核心链路已完成，Phase 7 Finalization 已完成，Stage 2 正式冻结：

- 文档摄入：TXT / Markdown / PDF 解析、固定字符长度切块、批量 Embedding 与原子持久化。
- 混合检索：查询向量化后顺序执行 Dense、BM25，经 RRF 融合与 Reranker 重排，再补全正文与来源。
- 上下文与生成：组装文档上下文，通过结构化 LLM 输出生成回答；后端校验引用 ID 并解析真实来源。
- 确定性验证：检索链路、排序契约、数据补全一致性、引用完整性与异常传播。

RAG 尚未接入 ChatService、Agent Loop 或前端，也没有文件上传前端入口。
组件契约、失败策略、评估边界与当前限制见 [RAG 设计文档](docs/rag_design.md)。

---

## Testing

tests/ 按领域组织：

```text
tests/
│
├── async      → LLM I/O 契约（Timeout / Retry / Error）
├── frontend   → 前端错误语义契约
├── logging    → 日志契约
├── memory     → Memory Read / Write / Lifecycle
└── rag        → Ingestion / Retrieval / Hydration / Context / Generation
```

测试分为三类：

```text
[KEEP]
[MANUAL KEEP]
[TEMP]
```

---

### [KEEP]

Deterministic Regression Test。

特点：

- 不依赖真实 LLM
- 不加载昂贵真实模型
- 使用 Fake Component
- 可长期运行作为回归测试

例如：

```text
test_llm_error_contract.py

test_llm_retry_contract.py

test_llm_timeout_contract.py

test_frontend_chat_error_contract.py

test_chat_service_logging_contract.py

test_memory_read_historical_scope.py

test_memory_relevance_judge_status_contract.py

test_memory_lifecycle_v1.py

test_memory_write_state_change_regression.py
```

---

### [MANUAL KEEP]

真实集成测试。

可能使用：

- PostgreSQL
- Qwen3 Embedding
- BM25
- bge-reranker
- DeepSeek

例如：

```text
test_memory_reader_v2_real_retrieval.py

test_memory_reader_v2_e2e.py

manual_historical_retrieval_v1.py
```

---

### [TEMP]

阶段性诊断或实验脚本。

主要用于：

- Debug
- Runtime Trace
- 问题定位
- 临时验证

验证结束后可以删除。

---

## Validation Documentation

Stage 3 文档入口：

- [Stage 3 状态与冻结边界](docs/stage3_status.md)
- [Stage 3 核心专业知识复习手册](docs/stage3_knowledge_review.md)
- [Module 8 冻结后加固验收](docs/testing/module8_post_freeze_hardening.md)

重要验证过程记录在：

```text
docs/testing/
```

其中包括：

```text
memory_read_v2_validation.md

memory_lifecycle_v1_validation.md

memory_read_historical_retrieval_v1_validation.md

structured_output_query_scope_v1.md
```

用于记录：

- Design Contract
- Test Scope
- Regression Evidence
- Real Bugs
- Engineering Conclusions
- Known Technical Debt

---

## Gradio Frontend

项目提供基础 Gradio Chat UI。

支持：

- Conversation 列表
- 新建 Conversation
- 删除 Conversation
- 加载历史消息
- 发送消息
- AI Response 展示
- Streaming / Non-Streaming 双模式

当前已适配：

```text
Gradio 6.x
```

Chatbot 使用统一 messages format：

```json
[
  {
    "role": "user",
    "content": "你好"
  },
  {
    "role": "assistant",
    "content": "你好，有什么可以帮你？"
  }
]
```

Backend Message 与 Gradio Chat Message 会在 Frontend Adapter 层完成格式转换。

因此：

```text
Backend API
```

不会直接依赖 Gradio 的数据格式。

---

## 运行方式

### 1. 克隆项目

```bash
git clone <your_repository_url>

cd AI-Agent-Platform
```

---

### 2. 创建虚拟环境

```bash
python -m venv .venv
```

Windows：

```powershell
.venv\Scripts\Activate.ps1
```

本项目使用 Python 3.12。

---

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

---

### 4. 准备 PostgreSQL

准备一个可访问的 PostgreSQL 数据库（当前 baseline：PostgreSQL 18）。

---

### 5. 配置环境变量

复制：

```text
.env.example
```

为：

```text
.env
```

按需配置：

```text
DEEPSEEK_API_KEY       DeepSeek API Key
DEEPSEEK_BASE_URL      DeepSeek OpenAI-compatible Base URL
DEFAULT_MODEL          默认对话模型

EMBEDDING_MODEL_PATH   本地 Embedding 模型路径（Qwen3-Embedding-0.6B）
RERANKER_MODEL_PATH    本地 Reranker 模型路径（BAAI/bge-reranker-v2-m3）

DB_HOST                PostgreSQL 主机
DB_PORT                PostgreSQL 端口
DB_NAME                数据库名
DB_USER                数据库用户
DB_PASSWORD            数据库密码
```

密钥与本地模型路径只存在于 `.env`，

`.env` 已被 `.gitignore` 排除，不会进入仓库。

---

### 6. 启动 FastAPI

```powershell
python -m uvicorn backend.main:app --reload
```

Swagger UI：

```text
http://127.0.0.1:8000/docs
```

---

### 7. 启动 Gradio

```powershell
python frontend/app.py
```

默认地址：

```text
http://127.0.0.1:7860
```

---

## 当前限制

当前仍然是学习和工程实践版本。

暂未实现：

- 用户登录认证
- JWT / RBAC
- 文件上传前端入口
- RAG 与 ChatService / Agent Loop / 前端的集成
- Conversation 与 Document 的作用域管理
- 独立持久化 Sparse Index（稀疏索引）；BM25 仍依赖调用方提供 `chunk_store`
- Query Rewrite（查询改写）/ ANN（近似最近邻检索）/ Multi-hop Retrieval（多跳检索）
- Hybrid Retrieval 单路异常自动降级
- 完整自动化 Faithfulness Evaluation（回答忠实度评估）
- 旧 ChatService / 聊天路由到 AgentRuntime 的完整迁移
- LangGraph Workflow
- Multi-Agent Collaboration
- Docker Deployment
- 完整 Production Observability
- 完整 Temporal Memory Timeline
- Memory Version Graph
- Goal Supersession
- Historical Data Backfill

---

## Known Technical Debt

### Legacy Memory Lifecycle Data

早期 Memory 在 Lifecycle Migration 时统一初始化为：

```text
current
```

因此部分旧 Memory 可能存在语义冲突。

当前暂不自动进行 Historical Data Backfill。

---

### Goal Supersession

当前 Lifecycle 尚未定义：

```text
Primary Goal
Exclusive Goal
Goal Supersession
```

因此两个职业目标是否互斥，目前仍依赖普通 Relationship 判断。

---

### Question Presupposition

问句中包含的隐含前提，未来需要进一步研究是否应该进入 Memory Write。

例如：

```text
我为什么从 AI Agent 转向安卓开发？
```

其中：

```text
已经发生了从 AI Agent 转向安卓开发
```

可能只是本次提问的前提，

并不一定代表用户正在主动声明一个新的长期状态。

因此未来需要进一步区分：

```text
Explicit User Statement
```

与：

```text
Question Presupposition
```

---

## Roadmap

### Stage 2 — Unified RAG（Completed / Frozen）

核心能力与 Phase 7 Finalization 已完成，Stage 2 正式冻结：

- 后端文件摄入与 Parsing
- Chunking
- Embedding
- Vector Retrieval
- Hybrid Retrieval（Dense + BM25 + RRF）
- Reranking
- 文档上下文组装、Generation 与后端引用校验
- 文档同步与阶段收尾

---

### Stage 3 — Tool Calling + Minimal Agent Loop

**COMPLETE / FROZEN**

| Module | 内容 | 状态 |
| --- | --- | --- |
| 1 | Tool Contract / Schema | COMPLETE / FROZEN |
| 2 | Function Calling | COMPLETE / FROZEN |
| 3 | Tool Registry / Dispatcher | COMPLETE / FROZEN |
| 4 | Minimal Agent Loop | COMPLETE / FROZEN |
| 5 | State / ContextBuilder | COMPLETE / FROZEN |
| 6 | Error Handling / Retry / Limits | COMPLETE / FROZEN（V1） |
| 7 | MCP Host Integration | COMPLETE / FROZEN |
| 8 | Agent Evaluation + Basic Observability + Metrics | COMPLETE / FROZEN |

Module 5 已完成 ContextBuilder V1：

- Runtime 保留完整 History，每次 LLM 调用前独立构造新的 Model Context。
- 自动识别并固定当前 User Message 起点，优先裁剪较早的完整对话轮次。
- 保护所有 System Messages 和当前任务工具调用链，校验工具调用与结果关联。
- 使用可配置的保守预算估算；必要信息超额时抛出明确异常，不调用该轮 LLM。
- 不涉及数据库、Memory、RAG 或 ChatService 重构。

已知限制：Token 估算不等于精确计数；裁剪旧对话可能损失语义背景；
V1 不支持后台自主任务或断点恢复，未验证真实模型的极限上下文容量。
详细接口、测试证据及既有测试环境问题见
[ContextBuilder V1 验收报告](docs/testing/context_builder_v1_validation.md)。

Module 6 已完成 Error Handling / Retry / Limits V1：

- 保留共享 SDK 的有限重试；Agent Runtime 最多额外重试一次 LLM 调用。
- 每次逻辑 LLM 调用共享 180 秒单调时钟截止时间，包含两次尝试及重试等待。
- 按原因链保守分类；429 必须有有效、有限且符合剩余预算的等待提示。
- 连接分类识别可信的 httpx2/httpcore2 包装并继续核验底层原因；包装本身不授予重试权限。
- 工具默认不自动重试，`retryable=True` 不代表执行授权。仅 Weather 的地理编码
  和天气只读 GET 在工具内部显式授权，分别最多两次 HTTP 尝试。
- Weather 只自动恢复确认的瞬时连接故障及 HTTP 408/500/502/503/504；
  保留每次请求的 10 秒 HTTP 分阶段超时，429、其他 4xx、协议或数据错误不自动重试。
- 保留取消、最终异常、结构化 ToolFailure、上下文预算和两种 Run 终止状态；
  LLM 恢复不会重放已执行工具，也不额外消耗逻辑迭代次数。

V1 不增加 Run 总超时、独立工具调用次数上限或统一 Dispatcher 重试/超时框架。
Module 6 验收与全仓既有测试问题分别记录，详见
[Module 6 V1 验收报告](docs/testing/module6_v1_validation.md)。

Module 7 MCP Host Integration 已 **COMPLETE / FROZEN**：

- 完成 MCP Host 基础架构、MCPClientManager 与 Session 生命周期。
- 完成有限 JSON Schema → Pydantic 动态适配和 MCP Tool Adapter。
- 完成 Host Bootstrap、Server 级原子注册与 Partial Availability。
- 完成 FastAPI lifespan 集成和真实 stdio 工具调用。
- 完成错误处理、资源清理、两项 P1 修复及专项评测。

最终定点 Review 无新增 P0/P1；最新 MCP Host 150 项、Tool System 172 项，共 **322 passed，0 failures/errors/skipped**；pip check 和 git diff --check 通过。
[架构](docs/mcp_host_integration/ARCHITECTURE.md)、[代码导读](docs/mcp_host_integration/READING_GUIDE.md)、
[最终验收报告](docs/testing/module7_mcp_host_final_acceptance.md)记录接口、证据和冻结边界。

首版使用 stdio 和静态 MCP Server 配置；不支持动态管理、自动重连或热更新，平台暂不提供 MCP Server 能力。Runtime 注入 app.state.agent_runtime，旧 `/chat`、`/chat/stream` 未切换到 AgentRuntime。Module 1～8 及 Stage 3 整体已 COMPLETE / FROZEN。历史全仓测试问题保留在验证报告中，不混入本次专项验收结论。

Module 8 Evaluation / Observability / Metrics 已 **COMPLETE / FROZEN**：

- Part A：Evaluation Offline V1 的 Runner、Engine、回归 Harness 和报告保持冻结；真实 Judge 校准仍为后续工作。
- Part B1：每个 Run 独立追踪，关联逻辑 LLM Call 与原始 Tool Call，记录安全 JSON 事件，隔离观测故障。
- Part B2：默认 Observer 在进程内共享，同时输出日志并聚合 10 项指标，两个分支独立隔离普通故障。
- 实际请求开始事件区分逻辑 LLM 调用、实际尝试和已启动重试；工具业务失败与 Run 异常分别统计。
- 固定累计 Histogram 桶和只读 Snapshot 支持耗时分析，不使用高基数 ID、工具名称或错误代码作指标标签。

范围为轻量进程内 V1，不包含多进程汇总、远程指标、Dashboard 或完整生产监控。
[指标目录](docs/metrics_catalog.md)、[B2 设计](docs/metrics_v1.md)、
[Module 8 最终验收](docs/testing/module8_final_acceptance.md)和
[Stage 3 状态记录](docs/stage3_status.md)记录统计口径、验收结果和冻结边界。

最近一次既有加固验收覆盖 Runtime、MCP Host、Evaluation 和 Tools：
**1032 passed，0 failures/errors/skipped**，见
[Module 8 冻结后加固记录](docs/testing/module8_post_freeze_hardening.md)。
这是已有验收结果；本轮文档收尾没有重新运行测试，不与历史批次累加。

计划通过 Tool Contract（工具契约）将 RAG 接入 Agent Runtime（智能体运行时），尚未实现。

---

### Stage 4 — LangGraph + Agent Workflow

**M1～M3 COMPLETE / FROZEN**。完成基础学习及最小 Runtime 实验，M3 实测 Super-step、Send、Reducer、并行汇聚和引用子图，12 项测试通过。 [M3 实验与证据](experiments/langgraph_m3/README.md)

**M4 COMPLETE / FROZEN**。学习实验已完成 LangChain 基础、LangGraph LLM 节点和工具循环，以及 RAG、MCP 和 Memory 集成。M4-8 综合实验在同一张图中验证了工具调用、回传消息、调用预算和记忆读写。离线验收通过 9 项测试，其中 MCP 通过本地 stdio Fixture 执行，模型、RAG 和 Memory 使用模拟组件。 [M4-8 实验](experiments/langgraph_m4_integrated_agent/README.md) · [测试证据](experiments/langgraph_m4_integrated_agent/evidence/pytest.txt)

**M5 COMPLETE / FROZEN**。使用 `InMemorySaver` 与 `PostgresSaver` 验证了 Checkpoint 与 Thread 状态管理、跨进程持久化、`StateSnapshot` 与历史查询、Super-step 与 Pending Writes、Resume 和同步 Durability。订单实验验证了事务提交后硬退出的恢复，以及数据库唯一约束与原子写入保障的业务幂等性。[M5 实验](experiments/langgraph_m5_persistence/README.md) · [全量测试证据](experiments/langgraph_m5_persistence/evidence/pytest_part_b.txt)

**M6 COMPLETE / FROZEN**。科研邮件审批实验验证了动态 Interrupt、`Command(resume=...)`、修订后重新审核和草稿版本绑定。`PostgresSaver` 验证了跨进程恢复和 Thread 隔离。模拟发送在事务提交后硬退出，恢复时重用原幂等键，两次请求只产生一条发送记录。最终回归 20 项通过，其中 3 项实际使用 PostgreSQL。[M6 实验](experiments/langgraph_m6/README.md) · [正式验收](experiments/langgraph_m6/ACCEPTANCE.md)

**M7 COMPLETE / FROZEN**。模拟论文报告实验验证了原生节点重试、错误路由、运行与空闲超时，以及 LangGraph v2 流。首次尝试发出的部分文本由消费者清除，重试成功后按最终 State 展示报告。检查点历史验证了失败草稿未进入 State。ChatGPT Code Review 通过，正式回归 14 项通过。 [M7 实验](experiments/langgraph_m7/README.md) · [正式验收](experiments/langgraph_m7/ACCEPTANCE.md)

**M8 COMPLETE / FROZEN**。Research Report Agent 验证了父子图状态隔离、调研与审批的决策边界、修订后重新审批、失败预览清理和 SQLite 幂等保存。Review 修复后全量 24 项通过，含 2 项 PostgreSQL 跨进程专项。阶段知识总结和正式收口已完成。 [M8 实验](experiments/langgraph_m8/README.md) · [正式验收](experiments/langgraph_m8/ACCEPTANCE.md) · [阶段复习手册](docs/stage4_knowledge_review.md)

### Stage 5 — Agent 核心知识、架构设计与面试准备

**NEXT**。后续以收集到的真实面经为主要依据规划学习范围和模块，具体模块划分待定。

---

### Observability / Evaluation

Module 8 已完成 Offline Evaluation V1、Runtime Logging / Tracing 和 Process-local Metrics V1。
默认进程 Observer 同时记录安全事件与累计指标，通过只读 Snapshot 读取。
后续完整生产能力可继续演进：

- Structured Logging
- Tracing
- Metrics
- Evaluation

---

### Frontend / Full-stack

继续增强：

- Chat UI
- Memory Management UI
- RAG Knowledge Base UI
- Agent Configuration UI

---

### Deployment

- Docker
- Production Deployment

---

## Version

当前阶段版本：

```text
v0.5
```

Core Milestone:

```text
Tool Calling & Agent Runtime Foundation
Stage 3 — Tool Calling + Minimal Agent Loop
COMPLETE / FROZEN
```

Stage 0～3 及 Stage 3 Module 1～8 均已 COMPLETE / FROZEN。
历史版本 v0.3 完成 PostgreSQL 与 LLM I/O Foundation，v0.4 完成 Unified RAG Foundation。
Stage 4 M1～M8 已 **COMPLETE / FROZEN**，Stage 5 为 **NEXT**。 [阶段状态记录](docs/stage4_status.md)

---

## License

This project is for learning and engineering practice.
