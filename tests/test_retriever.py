"""retriever 单元测试：BM25、向量、RRF 融合、索引持久化与阈值分离。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from grounded_rag_agent.retriever import HybridRetriever


class RetrieverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.docs_dir = Path(__file__).resolve().parent.parent / "sample_data" / "docs"
        cls.retriever = HybridRetriever.from_directory(cls.docs_dir)

    def test_modes_hit_expected_documents(self) -> None:
        for mode in ("bm25", "vector", "hybrid"):
            with self.subTest(mode=mode):
                hits = self.retriever.search("上海住宿上限多少元", top_k=3, mode=mode)
                self.assertTrue(hits)
                self.assertEqual(hits[0].chunk.doc_name, "travel_policy.md")

    def test_out_of_scope_queries_stay_below_threshold(self) -> None:
        for query in (
            "公司给新员工配发笔记本电脑最高补贴多少钱？",
            "食堂午餐免费供应时间是几点到几点？",
        ):
            hits = self.retriever.search(query, top_k=4, mode="hybrid")
            max_conf = max((h.confidence for h in hits), default=0.0)
            self.assertLess(max_conf, 0.26)

    def test_save_and_load_index_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "index.json"
            self.retriever.save_index(idx_path)
            loaded = HybridRetriever.load_index(idx_path)
            self.assertEqual(len(loaded.chunks), len(self.retriever.chunks))
            hits = loaded.search("P0 故障几分钟响应", top_k=2)
            self.assertEqual(hits[0].chunk.doc_name, "incident_runbook.md")

    def test_empty_or_invalid_inputs(self) -> None:
        self.assertEqual(self.retriever.search("   "), [])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                HybridRetriever.from_directory(Path(tmp) / "missing")
            with self.assertRaises(ValueError):
                HybridRetriever.from_directory(tmp)


if __name__ == "__main__":
    unittest.main()
