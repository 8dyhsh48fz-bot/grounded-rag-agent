"""零依赖本地 Web 交互看板：问答、引用原文高亮、Trace 调用链与自动化评测。"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .agent import GroundedAgent
from .config import AppConfig
from .evaluator import load_eval_dataset, run_full_evaluation
from .llm import MockLLMClient, OpenAICompatClient
from .observability import TraceStore
from .retriever import HybridRetriever
from .tools import build_default_registry

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Grounded RAG Agent Console</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --border: #334155; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 18px; }
    .badge { padding: 4px 10px; border-radius: 999px; font-size: 12px; background: #0c4a6e; color: #bae6fd; }
    .grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 16px; padding: 16px 24px; max-width: 1280px; margin: 0 auto; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .row { display: flex; gap: 8px; }
    input[type=text] { flex: 1; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 14px; }
    button { padding: 10px 14px; border-radius: 8px; border: none; background: var(--accent); color: #082f49; font-weight: 600; cursor: pointer; }
    button.secondary { background: #334155; color: var(--text); font-weight: 500; }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .presets button { font-size: 12px; padding: 6px 10px; }
    pre, .answer { white-space: pre-wrap; word-break: break-word; line-height: 1.55; font-size: 14px; }
    .step { border-left: 3px solid var(--accent); padding: 6px 10px; margin: 8px 0; background: #0f172a; border-radius: 0 6px 6px 0; font-size: 13px; }
    .step.err { border-left-color: var(--warn); }
    .chunk { background: #0f172a; border: 1px solid var(--border); border-radius: 6px; padding: 10px; margin-top: 8px; font-size: 13px; }
    .muted { color: var(--muted); font-size: 12px; }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }
    th, td { border-bottom: 1px solid var(--border); text-align: left; padding: 6px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Grounded RAG Agent · 可观测交互台</h1>
    <span class="badge" id="modeBadge">加载中...</span>
  </header>
  <main class="grid">
    <section class="card">
      <div class="row">
        <input id="questionInput" type="text" placeholder="输入问题，例如：去上海住 3 晚花了 1800 元符合标准吗？技术部还剩多少预算？" />
        <button id="askBtn">提问</button>
      </div>
      <div class="presets">
        <button class="secondary" data-q="技术部去上海住 3 晚酒店花了 1800 元符合标准吗？超出多少，当前 2026-Q4 预算还剩多少？">多跳 RAG+SQL+计算</button>
        <button class="secondary" data-q="发生 P0 级线上故障后几分钟内必须建群响应？">单文档制度问答</button>
        <button class="secondary" data-q="公司给新员工配发笔记本电脑最高补贴多少钱？">越界防幻觉拒答测试</button>
      </div>
      <h3>回答与引用溯源</h3>
      <div class="muted" id="answerMeta">尚未提问</div>
      <div class="answer" id="answerBox"></div>
      <div id="chunksBox"></div>
    </section>

    <section class="card">
      <div class="row" style="justify-content: space-between; align-items: center;">
        <h3 style="margin: 0;">执行轨迹（Trace Waterfall）</h3>
        <button class="secondary" id="evalBtn">运行 16 题自动化评测</button>
      </div>
      <div id="stepsBox" class="muted" style="margin-top: 8px;">等待请求...</div>
      <h3 style="margin-top: 18px;">评测结果 / 运行统计</h3>
      <div id="evalBox" class="muted">点击上方按钮可运行 BM25 vs 向量 vs Hybrid 消融与 Agent 评测</div>
    </section>
  </main>
  <script>
    const qInput = document.getElementById("questionInput");
    const askBtn = document.getElementById("askBtn");
    const evalBtn = document.getElementById("evalBtn");
    const modeBadge = document.getElementById("modeBadge");
    const answerMeta = document.getElementById("answerMeta");
    const answerBox = document.getElementById("answerBox");
    const chunksBox = document.getElementById("chunksBox");
    const stepsBox = document.getElementById("stepsBox");
    const evalBox = document.getElementById("evalBox");

    async function loadHealth() {
      const res = await fetch("/api/health");
      const data = await res.json();
      modeBadge.textContent = `${data.mode === "live" ? "在线 API" : "离线 MockLLM"} · ${data.chunks} chunks`;
    }

    function renderTrace(data) {
      const t = data.trace;
      answerMeta.textContent = `状态: ${t.status} | 模型: ${t.model} | 总耗时: ${t.total_latency_ms} ms | 有效引用: ${t.citations.join(", ") || "无"}`;
      answerBox.textContent = t.answer;

      chunksBox.replaceChildren();
      (data.cited_chunks || []).forEach((c) => {
        const div = document.createElement("div");
        div.className = "chunk";
        const title = document.createElement("div");
        title.className = "muted";
        title.textContent = `${c.chunk_id} · ${c.section}`;
        const body = document.createElement("div");
        body.textContent = c.text;
        div.append(title, body);
        chunksBox.appendChild(div);
      });

      stepsBox.replaceChildren();
      (t.steps || []).forEach((s) => {
        const div = document.createElement("div");
        div.className = s.ok ? "step" : "step err";
        const head = document.createElement("strong");
        head.textContent = `Step ${s.step} [${s.kind}:${s.name}] (${s.latency_ms} ms)`;
        const detail = document.createElement("div");
        detail.className = "muted";
        detail.textContent = s.ok ? s.output_summary : `错误: ${s.error}`;
        div.append(head, detail);
        stepsBox.appendChild(div);
      });
    }

    async function ask(question) {
      if (!question.trim()) return;
      askBtn.disabled = true;
      answerMeta.textContent = "执行中...";
      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "请求失败");
        renderTrace(data);
      } catch (err) {
        answerMeta.textContent = "出错";
        answerBox.textContent = String(err);
      } finally {
        askBtn.disabled = false;
      }
    }

    async function runEval() {
      evalBtn.disabled = true;
      evalBox.textContent = "正在运行 16 题评测与检索消融...";
      try {
        const res = await fetch("/api/eval", { method: "POST" });
        const r = await res.json();
        const wrap = document.createElement("div");
        const summary = document.createElement("div");
        summary.textContent = `通过 ${r.passed_cases}/${r.total_cases} | 关键词 ${(r.answer_keyword_accuracy * 100).toFixed(1)}% | 拒答 ${(r.refusal_accuracy * 100).toFixed(1)}% | 引用 ${(r.citation_grounding_rate * 100).toFixed(1)}% | 均耗时 ${r.avg_latency_ms} ms`;
        const table = document.createElement("table");
        table.innerHTML = "<thead><tr><th>策略</th><th>Recall@1</th><th>Recall@K</th><th>MRR</th></tr></thead><tbody></tbody>";
        const tbody = table.querySelector("tbody");
        (r.retrieval_ablation || []).forEach((m) => {
          const tr = document.createElement("tr");
          [m.mode, `${(m.recall_at_1 * 100).toFixed(1)}%`, `${(m.recall_at_k * 100).toFixed(1)}%`, m.mrr].forEach((val) => {
            const td = document.createElement("td");
            td.textContent = String(val);
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        });
        wrap.append(summary, table);
        evalBox.replaceChildren(wrap);
      } catch (err) {
        evalBox.textContent = String(err);
      } finally {
        evalBtn.disabled = false;
      }
    }

    askBtn.addEventListener("click", () => ask(qInput.value));
    qInput.addEventListener("keydown", (e) => { if (e.key === "Enter") ask(qInput.value); });
    document.querySelectorAll(".presets button").forEach((btn) => {
      btn.addEventListener("click", () => { qInput.value = btn.dataset.q; ask(qInput.value); });
    });
    evalBtn.addEventListener("click", runEval);
    loadHealth();
  </script>
</body>
</html>
"""


def create_server(
    cfg: AppConfig,
    force_mock: bool = False,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """创建本地线程 HTTP 服务，便于 CLI 启动或单元测试直接挂载临时端口。"""
    embed_cfg = None
    if cfg.is_remote_embedding_configured:
        embed_cfg = {
            "base_url": cfg.embedding_base_url or cfg.llm_base_url,
            "api_key": cfg.embedding_api_key or cfg.llm_api_key,
            "model": cfg.embedding_model,
            "cache_path": cfg.embed_cache_path,
            "timeout_sec": cfg.llm_timeout_sec,
        }

    retriever = (
        HybridRetriever.load_index(cfg.index_path, remote_embed_cfg=embed_cfg)
        if cfg.index_path.is_file()
        else HybridRetriever.from_directory(
            cfg.docs_dir,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            remote_embed_cfg=embed_cfg,
        )
    )
    chunk_map = {c.chunk_id: c.to_dict() for c in retriever.chunks}
    trace_store = TraceStore(cfg.traces_path)

    def make_llm() -> Any:
        if force_mock or not cfg.is_live_llm_configured:
            return MockLLMClient()
        return OpenAICompatClient(
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
            timeout_sec=cfg.llm_timeout_sec,
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "mode": "mock" if (force_mock or not cfg.is_live_llm_configured) else "live",
                        "chunks": len(retriever.chunks),
                    },
                )
                return
            if self.path == "/api/traces":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "summary": trace_store.summarize(),
                        "recent": trace_store.load_recent(20),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid json"})
                return

            if self.path == "/api/ask":
                question = str(body.get("question") or "").strip()
                if not question:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "问题不能为空"})
                    return
                registry = build_default_registry(
                    retriever=retriever,
                    db_path=cfg.db_path,
                    default_top_k=cfg.top_k,
                    min_score=cfg.min_score,
                )
                agent = GroundedAgent(
                    llm=make_llm(),
                    registry=registry,
                    trace_store=trace_store,
                    max_steps=cfg.max_steps,
                )
                trace = agent.run(question)
                cited_chunks = [chunk_map[cid] for cid in trace.citations if cid in chunk_map]
                self._send_json(
                    HTTPStatus.OK,
                    {"trace": trace.to_dict(), "cited_chunks": cited_chunks},
                )
                return

            if self.path == "/api/eval":
                dataset = load_eval_dataset(cfg.eval_dataset_path)
                report = run_full_evaluation(
                    retriever=retriever,
                    llm=make_llm(),
                    db_path=cfg.db_path,
                    dataset=dataset,
                    top_k=cfg.top_k,
                    min_score=cfg.min_score,
                    max_steps=cfg.max_steps,
                )
                self._send_json(HTTPStatus.OK, report.to_dict())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return ThreadingHTTPServer((host, port), Handler)
