"""text_utils 单元测试：中英文分词与 Markdown 切块。"""

from __future__ import annotations

import unittest

from grounded_rag_agent.text_utils import chunk_markdown, tokenize


class TextUtilsTest(unittest.TestCase):
    def test_tokenize_extracts_ascii_compounds_and_cjk_bigrams(self) -> None:
        tokens = tokenize("报销单 CLM-103 需要 2FA 与 P0 响应")
        self.assertIn("clm-103", tokens)
        self.assertIn("clm", tokens)
        self.assertIn("103", tokens)
        self.assertIn("2fa", tokens)
        self.assertIn("p0", tokens)
        self.assertIn("报销", tokens)
        self.assertIn("响应", tokens)
        self.assertNotIn("与", tokens)

    def test_chunk_markdown_preserves_sections_and_splits_oversized(self) -> None:
        doc = "# 制度\n\n## 住宿\n\n" + ("上海一线城市住宿标准每晚五百元。" * 10)
        chunks = chunk_markdown("policy.md", doc, chunk_size=80, chunk_overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.section == "住宿" for c in chunks))
        self.assertEqual(chunks[0].chunk_id, "policy.md#c1")
        self.assertEqual(chunks[1].chunk_id, "policy.md#c2")

    def test_chunk_markdown_validates_params(self) -> None:
        with self.assertRaises(ValueError):
            chunk_markdown("a.md", "内容", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_markdown("a.md", "内容", chunk_size=50, chunk_overlap=50)


if __name__ == "__main__":
    unittest.main()
