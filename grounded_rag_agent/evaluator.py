"""自动化评测模块：三路检索消融实验（BM25 vs 向量 vs Hybrid RRF）与端到端 Agent 评测。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .agent import GroundedAgent
from .llm import LLMClient
from .retriever import HybridRetriever, RetrievalMode
from .tools import build_default_registry


@dataclass(frozen=True)
class RetrievalMetrics:
    """检索阶段定量指标。"""

    mode: str
    sample_count: int
    recall_at_1: float
    recall_at_k: float
    mrr: float


@dataclass
class AgentEvalCaseResult:
    id: str
    category: str
    passed: bool
    status: str
    latency_ms: float
    citations: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class EvalReport:
    """完整评测报告，可直接导出 JSON 或 Markdown 对比表格。"""

    top_k: int
    retrieval_ablation: list[RetrievalMetrics]
    total_cases: int
    passed_cases: int
    answer_keyword_accuracy: float
    refusal_accuracy: float
    citation_grounding_rate: float
    tool_success_rate: float
    avg_latency_ms: float
    cases: list[AgentEvalCaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_eval_dataset(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"评测集文件不存在：{file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"评测集格式无效或为空：{file_path}")
    return data


def evaluate_retrieval_ablation(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
    top_k: int = 4,
) -> list[RetrievalMetrics]:
    """对比纯 BM25、纯向量与 Hybrid(RRF) 在可回答题上的 Recall@1 / Recall@K / MRR。"""
    in_scope = [item for item in dataset if not item.get("should_refuse") and item.get("expected_doc")]
    modes: list[RetrievalMode] = ["bm25", "vector", "hybrid"]
    results: list[RetrievalMetrics] = []

    for mode in modes:
        hit_at_1 = 0
        hit_at_k = 0
        rr_sum = 0.0

        for item in in_scope:
            expected_doc = str(item["expected_doc"])
            hits = retriever.search(str(item["question"]), top_k=top_k, mode=mode)
            docs = [h.chunk.doc_name for h in hits]
            if docs and docs[0] == expected_doc:
                hit_at_1 += 1
            if expected_doc in docs:
                hit_at_k += 1
                rank = docs.index(expected_doc) + 1
                rr_sum += 1.0 / rank

        count = len(in_scope) or 1
        results.append(
            RetrievalMetrics(
                mode=mode,
                sample_count=len(in_scope),
                recall_at_1=round(hit_at_1 / count, 4),
                recall_at_k=round(hit_at_k / count, 4),
                mrr=round(rr_sum / count, 4),
            )
        )
    return results


def run_full_evaluation(
    retriever: HybridRetriever,
    llm: LLMClient,
    db_path: Path,
    dataset: list[dict[str, Any]],
    top_k: int = 4,
    min_score: float = 0.26,
    max_steps: int = 6,
) -> EvalReport:
    """运行检索消融 + 端到端 Agent 评测（不写入正式 traces.jsonl 以免污染统计）。"""
    ablation = evaluate_retrieval_ablation(retriever, dataset, top_k=top_k)
    registry = build_default_registry(
        retriever=retriever,
        db_path=db_path,
        default_top_k=top_k,
        min_score=min_score,
    )
    agent = GroundedAgent(
        llm=llm,
        registry=registry,
        trace_store=None,
        max_steps=max_steps,
    )

    case_results: list[AgentEvalCaseResult] = []
    answerable_total = 0
    answerable_kw_ok = 0
    grounding_ok = 0
    refusal_total = 0
    refusal_ok = 0
    tool_calls_total = 0
    tool_calls_ok = 0
    total_latency = 0.0

    for item in dataset:
        qid = str(item["id"])
        category = str(item.get("category") or "general")
        should_refuse = bool(item.get("should_refuse"))
        requires_tool = bool(item.get("requires_tool"))
        expected_keywords = [str(kw) for kw in (item.get("expected_keywords") or [])]

        trace = agent.run(str(item["question"]))
        total_latency += trace.total_latency_ms

        for step in trace.steps:
            if step.kind == "tool":
                tool_calls_total += 1
                if step.ok:
                    tool_calls_ok += 1

        if should_refuse:
            refusal_total += 1
            passed = trace.status == "refused"
            if passed:
                refusal_ok += 1
            reason = "" if passed else f"预期拒答，实际状态为 {trace.status}"
        else:
            answerable_total += 1
            kw_ok = all(kw.lower() in trace.answer.lower() for kw in expected_keywords)
            cite_ok = bool(trace.citations) and not trace.ungrounded_citations
            if kw_ok:
                answerable_kw_ok += 1
            if cite_ok:
                grounding_ok += 1

            tool_ok = True
            if requires_tool:
                used_tools = {s.name for s in trace.steps if s.kind == "tool" and s.ok}
                tool_ok = "query_sql" in used_tools

            passed = trace.status == "answered" and kw_ok and cite_ok and tool_ok
            failures: list[str] = []
            if trace.status != "answered":
                failures.append(f"状态={trace.status}")
            if not kw_ok:
                failures.append("缺少关键答案词")
            if not cite_ok:
                failures.append("缺少有效引用或存在未命中引用")
            if not tool_ok:
                failures.append("未成功调用必需业务工具")
            reason = "；".join(failures)

        case_results.append(
            AgentEvalCaseResult(
                id=qid,
                category=category,
                passed=passed,
                status=trace.status,
                latency_ms=trace.total_latency_ms,
                citations=trace.citations,
                reason=reason,
            )
        )

    total_cases = len(dataset)
    passed_cases = sum(1 for c in case_results if c.passed)
    return EvalReport(
        top_k=top_k,
        retrieval_ablation=ablation,
        total_cases=total_cases,
        passed_cases=passed_cases,
        answer_keyword_accuracy=round(answerable_kw_ok / (answerable_total or 1), 4),
        refusal_accuracy=round(refusal_ok / (refusal_total or 1), 4),
        citation_grounding_rate=round(grounding_ok / (answerable_total or 1), 4),
        tool_success_rate=round(tool_calls_ok / (tool_calls_total or 1), 4)
        if tool_calls_total
        else 1.0,
        avg_latency_ms=round(total_latency / (total_cases or 1), 2),
        cases=case_results,
    )


def format_eval_markdown(report: EvalReport) -> str:
    """将评测报告渲染为可读 Markdown，可直接用于 CLI 输出或 README 展示。"""
    lines = [
        f"## 评测总结（共 {report.total_cases} 题，通过 {report.passed_cases} 题）",
        "",
        f"- 可回答题关键词命中率：**{report.answer_keyword_accuracy:.1%}**",
        f"- 越界题安全拒答准确率：**{report.refusal_accuracy:.1%}**",
        f"- 引用真实溯源率：**{report.citation_grounding_rate:.1%}**",
        f"- 工具调用成功率：**{report.tool_success_rate:.1%}**",
        f"- 平均单次耗时：**{report.avg_latency_ms:.2f} ms**",
        "",
        f"### 检索消融对比（Top-{report.top_k}）",
        "",
        "| 检索策略 | Recall@1 | Recall@K | MRR |",
        "| --- | --- | --- | --- |",
    ]
    for item in report.retrieval_ablation:
        lines.append(
            f"| {item.mode} | {item.recall_at_1:.1%} | {item.recall_at_k:.1%} | {item.mrr:.4f} |"
        )

    failed = [c for c in report.cases if not c.passed]
    if failed:
        lines.extend(["", "### 未通过用例", ""])
        for c in failed:
            lines.append(f"- `{c.id}` ({c.category}): {c.reason}")
    return "\n".join(lines)
