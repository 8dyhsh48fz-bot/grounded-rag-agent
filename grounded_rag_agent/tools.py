"""安全沙箱工具集：知识库检索、只读 SQL 查询、AST 安全计算器。"""

from __future__ import annotations

import ast
import json
import operator
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retriever import HybridRetriever

# 仅允许安全四则与乘方运算，彻底禁止 eval()
_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# SQL 只读白名单与写操作拦截词
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|attach|detach|pragma|vacuum|create|replace|truncate)\b",
    re.IGNORECASE,
)
_SQL_COMMENT_RE = re.compile(r"--.*?$|/\*.*?\*/", re.MULTILINE | re.DOTALL)


def safe_calc(expression: str) -> dict[str, Any]:
    """基于 AST 的安全数学表达式计算器，禁止执行任意 Python 代码。"""
    expr = expression.strip()
    if not expr:
        raise ValueError("计算表达式不能为空")
    if len(expr) > 200:
        raise ValueError("计算表达式过长（最多 200 字符）")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法错误：{exc.msg}") from exc

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("仅支持整数或浮点数常量")
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("乘方指数或底数过大，已拦截")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ValueError("除数不能为 0")
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"不允许的语法节点：{type(node).__name__}")

    value = _eval_node(tree)
    result: int | float = int(value) if value.is_integer() else round(value, 6)
    return {"expression": expr, "result": result}


def validate_readonly_sql(sql: str) -> str:
    """校验 SQL 必须为单条 SELECT / WITH 查询且不含任何写关键字。"""
    cleaned = _SQL_COMMENT_RE.sub("", sql).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError("SQL 语句不能为空")
    if ";" in cleaned:
        raise ValueError("禁止一次执行多条 SQL 语句")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        raise ValueError("只读沙箱仅允许 SELECT 或 WITH 查询")
    forbidden = _FORBIDDEN_SQL_RE.search(cleaned)
    if forbidden:
        raise ValueError(f"检测到禁止的 SQL 关键字：{forbidden.group(1).upper()}")
    return cleaned


def query_readonly_sqlite(db_path: Path, sql: str, max_rows: int = 50) -> dict[str, Any]:
    """在只读 SQLite 连接中执行单条 SELECT 查询并限制最大返回行数。"""
    if not db_path.is_file():
        raise ValueError(f"业务数据库不存在，请先执行 ingest 初始化：{db_path}")
    safe_sql = validate_readonly_sql(sql)

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.execute(safe_sql)
        columns = [col[0] for col in (cursor.description or [])]
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        if truncated:
            rows = rows[:max_rows]
        dict_rows = [dict(zip(columns, row)) for row in rows]
        return {
            "columns": columns,
            "rows": dict_rows,
            "row_count": len(dict_rows),
            "truncated": truncated,
        }
    except sqlite3.Error as exc:
        raise ValueError(f"SQL 执行失败：{exc}") from exc
    finally:
        conn.close()


@dataclass(frozen=True)
class ToolSpec:
    """工具元数据、JSON Schema 参数定义与执行器。"""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class ToolRegistry:
    """统一管理注册工具，执行前做参数 Schema 校验。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            raise ValueError(f"未知工具：{name}")
        self._validate_arguments(spec.parameters_schema, arguments)
        return spec.handler(arguments)

    @staticmethod
    def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须是字典对象")
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        for key in required:
            if key not in arguments or arguments[key] is None:
                raise ValueError(f"缺少必填参数：{key}")
        for key, value in arguments.items():
            prop = properties.get(key)
            if prop is None:
                continue
            expected_type = prop.get("type")
            if expected_type == "string" and not isinstance(value, str):
                raise ValueError(f"参数 {key} 必须是字符串")
            if expected_type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"参数 {key} 必须是整数")


def build_default_registry(
    retriever: HybridRetriever,
    db_path: Path,
    default_top_k: int = 4,
    min_score: float = 0.26,
) -> ToolRegistry:
    """组装默认工具集：知识库混合检索、部门/报销 SQLite 只读查询、AST 计算器。"""
    registry = ToolRegistry()

    def _handle_search(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args["query"])
        top_k = int(args.get("top_k") or default_top_k)
        hits = retriever.search(query, top_k=max(1, min(top_k, 10)))
        max_conf = max((h.confidence for h in hits), default=0.0)
        return {
            "query": query,
            "max_confidence": max_conf,
            "min_threshold": min_score,
            "below_threshold": max_conf < min_score,
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "doc_name": h.chunk.doc_name,
                    "section": h.chunk.section,
                    "confidence": h.confidence,
                    "bm25_score": h.bm25_score,
                    "vector_score": h.vector_score,
                    "snippet": h.chunk.text,
                }
                for h in hits
            ],
        }

    def _handle_sql(args: dict[str, Any]) -> dict[str, Any]:
        return query_readonly_sqlite(db_path, str(args["sql"]))

    def _handle_calc(args: dict[str, Any]) -> dict[str, Any]:
        return safe_calc(str(args["expression"]))

    registry.register(
        ToolSpec(
            name="search_docs",
            description="在企业制度与手册知识库中执行 BM25+向量混合检索，返回带 chunk_id 的原文证据。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 4"},
                },
                "required": ["query"],
            },
            handler=_handle_search,
        )
    )
    registry.register(
        ToolSpec(
            name="query_sql",
            description=(
                "只读查询部门预算与报销单 SQLite 数据库。"
                "可用表：department_budgets(department, quarter, total_budget, spent_amount)、"
                "expense_claims(claim_id, department, category, amount, status, submitted_at)。"
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "单条只读 SELECT 查询语句"},
                },
                "required": ["sql"],
            },
            handler=_handle_sql,
        )
    )
    registry.register(
        ToolSpec(
            name="safe_calc",
            description="精确计算金额、差额与汇总表达式，避免大模型心算出错。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 1800 - 500 * 3"},
                },
                "required": ["expression"],
            },
            handler=_handle_calc,
        )
    )
    return registry


def format_tool_result(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)
