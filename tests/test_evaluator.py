"""evaluator 单元测试：端到端 16 题评测回归与消融指标验证。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from grounded_rag_agent.evaluator import (
    format_eval_markdown,
    load_eval_dataset,
    run_full_evaluation,
)
from grounded_rag_agent.llm import MockLLMClient
from grounded_rag_agent.retriever import HybridRetriever
from sample_data.init_demo_db import init_demo_db


class EvaluatorTest(unittest.TestCase):
    def test_full_offline_evaluation_suite_passes(self) -> None:
        root = Path(__file__).resolve().parent.parent
        dataset = load_eval_dataset(root / "sample_data" / "eval_dataset.json")
        retriever = HybridRetriever.from_directory(root / "sample_data" / "docs")

        with tempfile.TemporaryDirectory() as tmp:
            db_path = init_demo_db(Path(tmp) / "biz.db")
            report = run_full_evaluation(
                retriever=retriever,
                llm=MockLLMClient(),
                db_path=db_path,
                dataset=dataset,
                top_k=4,
                min_score=0.26,
            )

        self.assertEqual(report.total_cases, 16)
        self.assertEqual(report.passed_cases, 16)
        self.assertEqual(report.refusal_accuracy, 1.0)
        self.assertEqual(report.citation_grounding_rate, 1.0)
        self.assertEqual(report.tool_success_rate, 1.0)
        self.assertEqual([m.mode for m in report.retrieval_ablation], ["bm25", "vector", "hybrid"])

        md = format_eval_markdown(report)
        self.assertIn("评测总结", md)
        self.assertIn("hybrid", md)


if __name__ == "__main__":
    unittest.main()
