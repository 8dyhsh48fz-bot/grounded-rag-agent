# grounded-rag-agent

> **零黑盒框架依赖的 Hybrid RAG + ReAct 工具调用 Agent**：手写 BM25 / 向量 / RRF 混合检索、安全只读工具沙箱、步级 Trace 可观测性与自动化评测基准。
>
> *Zero-framework Hybrid RAG + ReAct Tool-Calling Agent in pure Python 3.9+ stdlib, built for auditability, safety guardrails, trace observability, and quantitative evaluation.*

[![CI](https://github.com/8dyhsh48fz-bot/grounded-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/8dyhsh48fz-bot/grounded-rag-agent/actions/workflows/ci.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Dependencies: Zero](https://img.shields.io/badge/dependencies-Python%20stdlib%20only-brightgreen.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

## 为什么做这个项目（解决真实落地的 4 个痛点）

| 常见 Demo 痛点 | 本项目的工程解法 |
| --- | --- |
| 套壳调用框架黑盒，说不清切块和检索原理 | 手写 **Markdown 章节切块**、**Okapi BM25**、**TF-IDF / Embedding 向量检索** 与 **RRF 倒排融合** |
| 知识库里没有的内容，模型照样一本正经胡说八道 | **检索置信度门禁 + 强拒答护栏 + `[doc#cN]` 引用真实性核验** |
| Agent 调计算器直接 `eval()`、查数据库没做权限隔离 | **AST 安全计算器**（白名单节点）+ **SQLite 只读沙箱**（`mode=ro` + 单条 `SELECT` + `PRAGMA query_only`）+ 最大步数防死循环 |
| 只看一两次问答效果，没有定量评测和链路追踪 | 内置 **JSONL Trace 追踪**、本地 **Web 看板** 与 **16 题自动化评测集**（含消融实验与拒答率） |

## 架构概览

```mermaid
flowchart LR
    Q["用户问题"] --> A["ReAct Agent 循环（max_steps 防死循环）"]
    A -->|"search_docs"| R["HybridRetriever（BM25 + 向量 + RRF）"]
    A -->|"query_sql"| S["SQLite 只读沙箱（仅 SELECT）"]
    A -->|"safe_calc"| C["AST 安全算术计算器（禁 eval）"]
    R --> G["置信度门禁 & 引用真实性核验"]
    S --> G
    C --> G
    G --> T["JSONL Trace 日志 + Web 瀑布图"]
    G --> O["带 [chunk_id] 引用的回答 / 安全拒答"]
```

更详细的设计权衡（为什么不用 LangChain、为什么用 RRF、为什么本地 TF-IDF 兜底）见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 30 秒快速体验（无需 API Key 也能跑全链路）

需要 **Python 3.9 或更高版本**，**无需安装任何第三方包**：

```bash
git clone https://github.com/8dyhsh48fz-bot/grounded-rag-agent.git
cd grounded-rag-agent

# 1. 构建知识库索引并初始化脱敏示例业务 SQLite 数据库
python -m grounded_rag_agent ingest

# 2. 跑一条多跳问答：先查差旅住宿标准 -> 再查部门 Q4 预算 -> 再算超标差额
python -m grounded_rag_agent ask --mock "技术部去上海住 3 晚酒店花了 1800 元符合标准吗？超出多少，当前 2026-Q4 预算还剩多少？"

# 3. 跑一条越界题：知识库没提过笔记本电脑补贴，验证防幻觉拒答
python -m grounded_rag_agent ask --mock "公司给新员工配发笔记本电脑最高补贴多少钱？"

# 4. 运行 16 题评测基准（含检索消融对比）
python -m grounded_rag_agent eval --mock

# 5. 启动本地 Web 交互看板（问答 + 原文引用高亮 + Trace 瀑布图 + 评测面板）
python -m grounded_rag_agent serve --mock --port 8080
```

也可以安装为命令行工具后直接用 `rag-agent ...`：

```bash
pip install -e .
rag-agent --help
```

---

## 接入真实大模型 API（DeepSeek / Gemini / OpenAI / Ollama）

复制 `.env.example` 为 `.env`，填入你的兼容接口配置（`.env` 已加入 `.gitignore`，不会提交到 Git）：

```dotenv
# 示例：DeepSeek
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-your-key
LLM_MODEL=deepseek-chat
```

配置完成后去掉 `--mock` 即可走真实模型（带指数退避重试、工具参数 JSON 解析容错自愈、Token 统计）：

```bash
python -m grounded_rag_agent ask "运营部目前 2026-Q4 还剩多少预算？报销单 CLM-103 需要谁最终审批？"
python -m grounded_rag_agent eval
python -m grounded_rag_agent traces
```

> 若接口不支持 `/embeddings`（如部分仅对话端点），留空 `EMBEDDING_MODEL` 即可默认使用本地 TF-IDF 向量；若配置了 `EMBEDDING_MODEL`，会自动启用远程语义向量并通过 SHA-256 本地缓存向量避免重复计费。

---

## 自动化评测实测（离线 MockLLM 基线，11 个文本块 / 16 道测试题）

运行 `python -m grounded_rag_agent eval --mock` 实测输出：

- 可回答题关键词命中率：**100.0%**（12/12）
- 越界题安全拒答准确率：**100.0%**（4/4，覆盖与知识库共用「公司/员工/时间」高频词的干扰题）
- 引用真实溯源率：**100.0%**（无虚构 `chunk_id`）
- 工具调用成功率：**100.0%**

| 检索策略 | Recall@1 | Recall@K (K=4) | MRR |
| --- | --- | --- | --- |
| `bm25` | 100.0% | 100.0% | 1.0000 |
| `vector` | 100.0% | 100.0% | 1.0000 |
| `hybrid` (RRF) | 100.0% | 100.0% | 1.0000 |

> 注：内置示例知识库为 4 份脱敏制度文档（11 个文本块），主要用于回归验证链路完整性；替换 `sample_data/docs/` 为更大规模文档后，可直接用 `eval` 对比三路检索在长尾语义与精确编号上的召回差异。

---

## 项目结构与 3 天代码阅读路线

```text
grounded-rag-agent/
├── grounded_rag_agent/
│   ├── config.py          # .env 加载与运行阈值配置
│   ├── text_utils.py      # 中英文混合分词 + Markdown 章节保留切块
│   ├── retriever.py       # BM25 + 向量（本地 TF-IDF / 远程 Embedding）+ RRF 融合
│   ├── llm.py             # OpenAI 兼容 HTTP 客户端（重试/容错）+ 离线 MockLLM
│   ├── tools.py           # JSON Schema 校验 + AST 计算器 + SQLite 只读沙箱
│   ├── observability.py   # JSONL Trace 持久化与步级指标汇总
│   ├── agent.py           # ReAct 主循环 + 置信度拒答护栏 + 引用核验
│   ├── evaluator.py       # 检索消融（Recall@K / MRR）+ 端到端 Agent 评测
│   ├── web_ui.py          # 标准库 ThreadingHTTPServer 本地看板
│   └── cli.py             # ingest / ask / eval / traces / serve 入口
├── sample_data/           # 4 份脱敏制度文档 + 16 题评测集 + SQLite 示例初始化
├── docs/ARCHITECTURE.md   # 架构设计与工程权衡
└── tests/                 # 分层单元测试与端到端回归测试
```

**推荐 3 天读完并掌握全项目：**
- **第 1 天（RAG 数据链路）**：`text_utils.py` → `retriever.py`（重点理解 BM25 公式、TF-IDF 余弦、RRF 融合和 `confidence` 置信度设计）
- **第 2 天（Agent 与安全边界）**：`tools.py` → `llm.py` → `agent.py`（重点理解 AST 计算器、SQL 只读沙箱、Schema 报错自愈、最大步数与防幻觉拒答）
- **第 3 天（观测、评测与演示）**：`observability.py` → `evaluator.py` → `web_ui.py` + `tests/`（跑一遍单测并尝试自己新增 1 份制度文档和 2 道评测题）

---

## 运行测试

```bash
python -m unittest discover -s tests -v
```

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
