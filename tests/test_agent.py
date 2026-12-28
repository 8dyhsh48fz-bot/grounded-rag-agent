"""agent 与 observability 单元测试：ReAct 多步编排、防幻觉护栏、容错自愈与 Trace。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from grounded_rag_agent.agent import GroundedAgent
from grounded_rag_agent.llm import LLMResponse, MockLLMClient, ToolCall
from grounded_rag_agent.observability import TraceStore
from grounded_rag_agent.retriever import HybridRetriever
from grounded_rag_agent.tools import build_default_registry
from sample_data.init_demo_db import init_demo_db


class ScriptedLLM:
    """按轮次返回预设响应，用于精准测试边界与异常恢复。"""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.model = "scripted-test-llm"
        self.calls = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        return self._responses.pop(0)


class AgentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db = init_demo_db(root / "biz.db")
        docs_dir = Path(__file__).resolve().parent.parent / "sample_data" / "docs"
        self.retriever = HybridRetriever.from_directory(docs_dir)
        self.registry = build_default_registry(self.retriever, self.db, min_score=0.26)
        self.trace_store = TraceStore(root / "traces.jsonl")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_multi_hop_rag_sql_calc_and_trace_summary(self) -> None:
        agent = GroundedAgent(MockLLMClient(), self.registry, trace_store=self.trace_store)
        trace = agent.run("技术部去上海住 3 晚酒店花了 1800 元符合标准吗？当前 2026-Q4 预算还剩多少？")

        self.assertEqual(trace.status, "answered")
        self.assertIn("300", trace.answer)
        self.assertIn("18000", trace.answer)
        self.assertTrue(trace.citations)
        self.assertEqual(trace.ungrounded_citations, [])

        summary = self.trace_store.summarize()
        self.assertEqual(summary["total_runs"], 1)
        self.assertEqual(summary["tool_calls"], 3)
        self.assertEqual(summary["tool_success_rate"], 1.0)

    def test_low_confidence_guardrail_overrides_hallucinated_answer(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="search_docs", arguments={"query": "公司食堂午餐免费时间"})
                    ]
                ),
                # 模拟模型无视低置信度强行编造答案
                LLMResponse(content="公司食堂午餐时间为 11:30 到 13:30，并赠送水果 [fake.md#c99]。"),
            ]
        )
        agent = GroundedAgent(llm, self.registry, trace_store=self.trace_store)
        trace = agent.run("公司食堂午餐免费时间？")

        self.assertEqual(trace.status, "refused")
        self.assertIn("安全拒答", trace.answer)
        self.assertTrue(any(s.kind == "guard" for s in trace.steps))

    def test_recovers_from_tool_parse_error_and_detects_ungrounded_citation(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="search_docs",
                            raw_arguments="{broken",
                            parse_error="参数 JSON 解析失败",
                        )
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="c2", name="search_docs", arguments={"query": "P0 故障几分钟响应"})
                    ]
                ),
                LLMResponse(
                    content="P0 故障须 5 分钟内响应 [incident_runbook.md#c2] [ghost.md#c9]。"
                ),
            ]
        )
        agent = GroundedAgent(llm, self.registry)
        trace = agent.run("P0 故障几分钟响应？")

        self.assertEqual(trace.status, "answered")
        self.assertIn("incident_runbook.md#c2", trace.citations)
        self.assertEqual(trace.ungrounded_citations, ["ghost.md#c9"])
        self.assertTrue(any(s.kind == "tool" and not s.ok for s in trace.steps))

    def test_stops_at_max_steps(self) -> None:
        loop_call = LLMResponse(
            tool_calls=[ToolCall(id="c", name="safe_calc", arguments={"expression": "1+1"})]
        )
        agent = GroundedAgent(ScriptedLLM([loop_call, loop_call]), self.registry, max_steps=2)
        trace = agent.run("1+1 等于多少")

        self.assertEqual(trace.status, "max_steps")
        self.assertIn("最大推理步数上限", trace.answer)


if __name__ == "__main__":
    unittest.main()
