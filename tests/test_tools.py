"""tools 单元测试：AST 安全计算器、只读 SQL 沙箱与参数 Schema 校验。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from grounded_rag_agent.retriever import HybridRetriever
from grounded_rag_agent.tools import (
    build_default_registry,
    query_readonly_sqlite,
    safe_calc,
    validate_readonly_sql,
)
from sample_data.init_demo_db import init_demo_db


class SafeToolsTest(unittest.TestCase):
    def test_safe_calc_arithmetic_and_security(self) -> None:
        self.assertEqual(safe_calc("1800 - 500 * 3")["result"], 300)
        self.assertEqual(safe_calc("(10 + 5) / 2")["result"], 7.5)

        for bad in (
            "",
            "__import__('os').system('echo pwn')",
            "True + 1",
            "'abc'",
            "2 ** 500",
            "10 / 0",
        ):
            with self.subTest(expr=bad):
                with self.assertRaises(ValueError):
                    safe_calc(bad)

    def test_sql_guard_blocks_writes_and_injection(self) -> None:
        self.assertEqual(
            validate_readonly_sql("/* note */ SELECT department FROM department_budgets;"),
            "SELECT department FROM department_budgets",
        )
        for bad_sql in (
            "",
            "DROP TABLE department_budgets",
            "DELETE FROM expense_claims WHERE claim_id='CLM-101'",
            "SELECT 1; DROP TABLE department_budgets",
            "PRAGMA table_info(department_budgets)",
            "INSERT INTO department_budgets VALUES ('x','y',1,1)",
        ):
            with self.subTest(sql=bad_sql):
                with self.assertRaises(ValueError):
                    validate_readonly_sql(bad_sql)

    def test_readonly_sqlite_executes_select_and_truncates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = init_demo_db(Path(tmp) / "biz.db")
            res = query_readonly_sqlite(
                db,
                "SELECT department, total_budget - spent_amount AS left_amt FROM department_budgets ORDER BY department",
                max_rows=2,
            )
            self.assertEqual(res["row_count"], 2)
            self.assertTrue(res["truncated"])

    def test_registry_validates_schema(self) -> None:
        docs_dir = Path(__file__).resolve().parent.parent / "sample_data" / "docs"
        with tempfile.TemporaryDirectory() as tmp:
            db = init_demo_db(Path(tmp) / "biz.db")
            registry = build_default_registry(HybridRetriever.from_directory(docs_dir), db)
            with self.assertRaises(ValueError):
                registry.execute("unknown_tool", {})
            with self.assertRaises(ValueError):
                registry.execute("search_docs", {})
            with self.assertRaises(ValueError):
                registry.execute("search_docs", {"query": "上海", "top_k": True})


if __name__ == "__main__":
    unittest.main()
