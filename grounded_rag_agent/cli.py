"""命令行入口：ingest / ask / eval / traces / serve。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .agent import GroundedAgent
from .config import AppConfig, load_config
from .evaluator import format_eval_markdown, load_eval_dataset, run_full_evaluation
from .llm import LLMClient, MockLLMClient, OpenAICompatClient
from .observability import TraceStore
from .retriever import HybridRetriever
from .tools import build_default_registry


def _remote_embed_cfg(cfg: AppConfig) -> dict[str, Any] | None:
    if not cfg.is_remote_embedding_configured:
        return None
    return {
        "base_url": cfg.embedding_base_url or cfg.llm_base_url,
        "api_key": cfg.embedding_api_key or cfg.llm_api_key,
        "model": cfg.embedding_model,
        "cache_path": cfg.embed_cache_path,
        "timeout_sec": cfg.llm_timeout_sec,
    }


def _ensure_demo_db(cfg: AppConfig) -> Path:
    if cfg.db_path.is_file():
        return cfg.db_path
    init_script = cfg.project_root / "sample_data" / "init_demo_db.py"
    if not init_script.is_file():
        return cfg.db_path
    import importlib.util

    spec = importlib.util.spec_from_file_location("init_demo_db", init_script)
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.init_demo_db(cfg.db_path)
    return cfg.db_path


def _ensure_retriever(cfg: AppConfig) -> HybridRetriever:
    embed_cfg = _remote_embed_cfg(cfg)
    if cfg.index_path.is_file():
        return HybridRetriever.load_index(cfg.index_path, remote_embed_cfg=embed_cfg)
    retriever = HybridRetriever.from_directory(
        cfg.docs_dir,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        remote_embed_cfg=embed_cfg,
    )
    retriever.save_index(cfg.index_path)
    return retriever


def _select_llm(cfg: AppConfig, force_mock: bool = False) -> LLMClient:
    if force_mock or not cfg.is_live_llm_configured:
        return MockLLMClient()
    return OpenAICompatClient(
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        model=cfg.llm_model,
        timeout_sec=cfg.llm_timeout_sec,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-agent",
        description="Hybrid RAG + ReAct Tool-Calling Agent（带引用核验、Trace 与自动化评测）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--root", default=None, help="项目根目录（默认当前工作目录）")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="切分文档构建索引并初始化示例业务 SQLite 数据库")
    ingest_p.add_argument("--docs", default=None, help="自定义文档目录路径")

    ask_p = sub.add_parser("ask", help="向 Agent 提问并查看引用与 Trace 执行轨迹")
    ask_p.add_argument("question", help="要提问的内容")
    ask_p.add_argument("--mock", action="store_true", help="强制使用离线 MockLLM 演示模式")
    ask_p.add_argument("--json", action="store_true", help="以 JSON 格式输出完整 Trace")

    eval_p = sub.add_parser("eval", help="运行检索消融对比（BM25 vs 向量 vs Hybrid）与端到端评测")
    eval_p.add_argument("--mock", action="store_true", help="强制使用离线 MockLLM 运行评测")
    eval_p.add_argument("--json", action="store_true", help="输出 JSON 格式评测结果")
    eval_p.add_argument("--out", default=None, help="可选：将 Markdown 报告保存到指定文件")

    traces_p = sub.add_parser("traces", help="查看运行统计与最近的历史 Trace")
    traces_p.add_argument("--limit", type=int, default=5, help="展示最近几条 Trace（默认 5）")

    serve_p = sub.add_parser("serve", help="启动零依赖本地 Web 交互看板")
    serve_p.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    serve_p.add_argument("--port", type=int, default=8080, help="监听端口（默认 8080）")
    serve_p.add_argument("--mock", action="store_true", help="强制使用离线 MockLLM")
    return parser


def _cmd_ingest(cfg: AppConfig, args: argparse.Namespace) -> int:
    docs_dir = Path(args.docs) if args.docs else cfg.docs_dir
    retriever = HybridRetriever.from_directory(
        docs_dir,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        remote_embed_cfg=_remote_embed_cfg(cfg),
    )
    index_file = retriever.save_index(cfg.index_path)
    db_file = _ensure_demo_db(cfg)
    mode = "远程 Embedding" if retriever.using_remote_embedding else "本地 TF-IDF 向量 + BM25"
    print(f"索引构建完成：{len(retriever.chunks)} 个文本块（{mode}）-> {index_file}")
    print(f"示例业务库就绪：{db_file}")
    return 0


def _cmd_ask(cfg: AppConfig, args: argparse.Namespace) -> int:
    retriever = _ensure_retriever(cfg)
    db_path = _ensure_demo_db(cfg)
    llm = _select_llm(cfg, force_mock=bool(args.mock))
    registry = build_default_registry(
        retriever=retriever,
        db_path=db_path,
        default_top_k=cfg.top_k,
        min_score=cfg.min_score,
    )
    trace_store = TraceStore(cfg.traces_path)
    agent = GroundedAgent(
        llm=llm,
        registry=registry,
        trace_store=trace_store,
        max_steps=cfg.max_steps,
    )
    trace = agent.run(args.question)

    if args.json:
        print(json.dumps(trace.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"[{trace.status.upper()}] (model={trace.model}, trace_id={trace.trace_id})")
    print(trace.answer)
    print("-" * 50)
    print(f"有效引用: {trace.citations or '无'} | 未命中引用: {trace.ungrounded_citations or '无'}")
    rounds = trace.steps[-1].step if trace.steps else 0
    print(
        f"推理轮次: {rounds} | 轨迹事件: {len(trace.steps)} | 耗时: {trace.total_latency_ms:.2f} ms | "
        f"Tokens(in/out): {trace.prompt_tokens}/{trace.completion_tokens}"
    )
    for step in trace.steps:
        flag = "OK" if step.ok else f"ERR({step.error})"
        print(f"  step {step.step} [{step.kind}:{step.name}] {flag} ({step.latency_ms:.2f} ms) -> {step.output_summary}")
    return 0


def _cmd_eval(cfg: AppConfig, args: argparse.Namespace) -> int:
    retriever = _ensure_retriever(cfg)
    db_path = _ensure_demo_db(cfg)
    dataset = load_eval_dataset(cfg.eval_dataset_path)
    llm = _select_llm(cfg, force_mock=bool(args.mock))
    report = run_full_evaluation(
        retriever=retriever,
        llm=llm,
        db_path=db_path,
        dataset=dataset,
        top_k=cfg.top_k,
        min_score=cfg.min_score,
        max_steps=cfg.max_steps,
    )
    if args.json:
        output = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    else:
        output = format_eval_markdown(report)
    print(output)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output + "\n", encoding="utf-8")
        print(f"\n报告已保存至：{out_path}")
    return 0


def _cmd_traces(cfg: AppConfig, args: argparse.Namespace) -> int:
    store = TraceStore(cfg.traces_path)
    summary = store.summarize()
    print("运行统计:", json.dumps(summary, ensure_ascii=False))
    recent = store.load_recent(limit=args.limit)
    if not recent:
        print("暂无历史 Trace，先运行 `rag-agent ask ...` 试试。")
        return 0
    for rec in recent:
        print(
            f"- {rec['created_at']} [{rec['trace_id']}] {rec['status']} "
            f"{rec['total_latency_ms']}ms | {rec['question']}"
        )
    return 0


def _cmd_serve(cfg: AppConfig, args: argparse.Namespace) -> int:
    from .web_ui import create_server

    _ensure_retriever(cfg)
    _ensure_demo_db(cfg)
    server = create_server(
        cfg,
        force_mock=bool(args.mock),
        host=args.host,
        port=args.port,
    )
    host, port = server.server_address[:2]
    print(f"Web 看板已启动：http://{host}:{port} （按 Ctrl+C 停止）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
    finally:
        server.server_close()
    return 0


def _configure_console_streams() -> None:
    """避免英文 Windows (cp1252/ascii) 控制台输出中文时触发 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        encoding = (getattr(stream, "encoding", None) or "").lower()
        if encoding in {"cp1252", "ascii", "ansi_x3.4-1968"}:
            reconfigure(encoding="utf-8", errors="replace")
        else:
            reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _configure_console_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.root)
        if args.command == "ingest":
            return _cmd_ingest(cfg, args)
        if args.command == "ask":
            return _cmd_ask(cfg, args)
        if args.command == "eval":
            return _cmd_eval(cfg, args)
        if args.command == "traces":
            return _cmd_traces(cfg, args)
        return _cmd_serve(cfg, args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已取消", file=sys.stderr)
        return 130
