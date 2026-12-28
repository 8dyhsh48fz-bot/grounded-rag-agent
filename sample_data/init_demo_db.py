"""初始化脱敏示例业务数据库（用于演示 Agent 的安全只读 SQL 查询能力）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / ".rag_cache" / "demo_biz.db"


def init_demo_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """创建并写入部门预算与报销单示例表，可重复安全执行。"""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    try:
        conn.executescript(
            """
            DROP TABLE IF EXISTS department_budgets;
            DROP TABLE IF EXISTS expense_claims;

            CREATE TABLE department_budgets (
                department TEXT NOT NULL,
                quarter TEXT NOT NULL,
                total_budget REAL NOT NULL,
                spent_amount REAL NOT NULL,
                PRIMARY KEY (department, quarter)
            );

            CREATE TABLE expense_claims (
                claim_id TEXT PRIMARY KEY,
                department TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL,
                submitted_at TEXT NOT NULL
            );
            """
        )
        conn.executemany(
            "INSERT INTO department_budgets (department, quarter, total_budget, spent_amount) VALUES (?, ?, ?, ?)",
            [
                ("技术部", "2026-Q4", 50000.0, 32000.0),
                ("市场部", "2026-Q4", 80000.0, 61500.0),
                ("运营部", "2026-Q4", 40000.0, 38500.0),
                ("产品部", "2026-Q4", 30000.0, 12000.0),
            ],
        )
        conn.executemany(
            "INSERT INTO expense_claims (claim_id, department, category, amount, status, submitted_at) VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("CLM-101", "技术部", "上海出差住宿3晚", 1800.0, "待审核", "2026-12-15"),
                ("CLM-102", "市场部", "杭州客户会务", 4200.0, "已批准", "2026-12-10"),
                ("CLM-103", "运营部", "深圳展会搭建", 12500.0, "待VP审批", "2026-12-20"),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return target


if __name__ == "__main__":
    path = init_demo_db()
    print(f"已初始化示例数据库：{path}")
