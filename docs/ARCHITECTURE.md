# 架构与设计权衡说明

## 1. 系统整体链路

```mermaid
flowchart LR
    U["用户问题"] --> A["ReAct Agent 主循环"]
    A -->|"search_docs"| R["HybridRetriever"]
    R --> B["BM25 稀疏检索"]
    R --> V["向量检索（本地 TF-IDF / 远程 Embedding）"]
    B --> F["RRF 倒排融合排序"]
    V --> F
    F -->|"chunk_id + 置信度"| A
    A -->|"query_sql"| S["SQLite 只读沙箱"]
    A -->|"safe_calc"| C["AST 安全计算器"]
    A --> G["防幻觉护栏 & 引用核验"]
    G --> T["JSONL Trace 追踪日志"]
    G --> O["带 [chunk_id] 引用的最终回答 / 拒答"]
```

## 2. 为什么不用 LangChain 等重型框架？

- **透明可控**：直接手写 BM25、RRF 融合公式、ReAct 循环和工具参数校验，每一行行为都能解释、可调试、可单测。
- **零编译依赖**：核心仅依赖 Python 标准库（`urllib`、`sqlite3`、`ast`、`http.server`），在 Windows / macOS / Linux 及 Python 3.9–3.15 上均能开箱运行。
- **接口标准兼容**：`OpenAICompatClient` 直接遵循通用 `/chat/completions` 与 `tools` Function Calling 协议，DeepSeek、Gemini、OpenAI、Ollama 仅需修改 `.env` 即可切换。

## 3. 核心工程决策与防踩坑设计

1. **为什么做混合检索 + RRF 融合，而不是单一检索？**
   - 精确编号与专有名词（如 `CLM-103`、`P0`、`2FA`、`48 小时`）依赖 BM25 关键词精确命中；
   - 语义/长句改写（如「吃住补贴」「应急通报时间」）依赖向量特征与覆盖率；
   - **RRF（Reciprocal Rank Fusion）** $\text{score}(d)=\sum \frac{1}{60 + \text{rank}(d)}$ 对两路不同量纲的分数无需手工调权重即可稳定融合。

2. **怎么抑制大模型幻觉？**
   - **检索置信度门禁**：结合饱和 BM25 与向量相似度计算 `confidence`；若所有检索命中均低于 `RAG_MIN_SCORE`，在 Agent 层强制触发 `low_confidence_refusal` 护栏并返回拒答，防止模型硬编。
   - **引用真实核验（Citation Grounding）**：正则提取回答中的 `[doc#cN]`，逐一比对本次对话实际检索到的 `retrieved_chunks`，若存在虚构编号会被记录到 `ungrounded_citations`。

3. **工具调用的安全护栏怎么做？**
   - **`safe_calc` 绝不用 `eval()`**：改用 Python `ast.parse(..., mode="eval")` 白名单遍历 AST 节点，仅放行数字常量和基础算术运算符，同时限制乘方规模防止算力 DoS。
   - **`query_sql` 只读沙箱**：剔除 SQL 注释、禁止多语句分号拼接、强制 `SELECT` / `WITH` 开头、正则拦截写关键字，并叠加 SQLite `file:...?mode=ro` + `PRAGMA query_only = ON` 与最大 50 行截断。
   - **JSON 解析容错 + `max_steps`**：模型输出畸形 JSON 工具参数时不崩溃，而是把校验错误回传给模型在下一步自纠错；超过 `AGENT_MAX_STEPS` 强制终止，防止无限循环烧光 Token。

4. **为什么做本地 TF-IDF 兜底向量 + 远程 Embedding 磁盘缓存？**
   - 像 DeepSeek 等部分高性价比 API 只提供对话接口、不提供 `/embeddings` 端点；本地 TF-IDF L2 归一化向量保证无 Embedding 接口时依然能跑通双路混合检索，一旦配置 `EMBEDDING_MODEL` 即自动切换远程语义向量并通过 SHA-256 缓存避免重复计费。
