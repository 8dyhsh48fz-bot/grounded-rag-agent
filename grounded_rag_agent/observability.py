"""可观测性模块：记录每次 Agent 请求的步级耗时、工具调用、引用核验与 Token 统计。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StepTrace:
    """单步执行轨迹（LLM 决策、工具调用或安全护栏拦截）。"""

    step: int
    kind: str
    name: str
    input_summary: str
    output_summary: str
    ok: bool
    latency_ms: float
    error: str | None = None


@dataclass
class AgentTrace:
    """完整单次问答追踪记录。"""

    trace_id: str
    created_at: str
    question: str
    model: str
    answer: str
    status: str
    citations: list[str] = field(default_factory=list)
    ungrounded_citations: list[str] = field(default_factory=list)
    retrieved_chunks: list[str] = field(default_factory=list)
    steps: list[StepTrace] = field(default_factory=list)
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TraceStore:
    """JSONL 轨迹持久化与聚合统计（零数据库配置，开箱即用）。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, trace: AgentTrace) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(trace.to_dict(), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def load_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if limit <= 0:
            return []
        return list(reversed(records[-limit:]))

    def summarize(self) -> dict[str, Any]:
        records = self.load_recent(limit=10000)
        total = len(records)
        if total == 0:
            return {
                "total_runs": 0,
                "status_counts": {},
                "avg_latency_ms": 0.0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "tool_calls": 0,
                "tool_success_rate": 0.0,
            }

        status_counts: dict[str, int] = {}
        total_latency = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        tool_calls = 0
        tool_ok = 0

        for rec in records:
            status = str(rec.get("status") or "unknown")
            status_counts[status] = status_counts.get(status, 0) + 1
            total_latency += float(rec.get("total_latency_ms") or 0.0)
            prompt_tokens += int(rec.get("prompt_tokens") or 0)
            completion_tokens += int(rec.get("completion_tokens") or 0)
            for step in rec.get("steps") or []:
                if step.get("kind") == "tool":
                    tool_calls += 1
                    if step.get("ok"):
                        tool_ok += 1

        return {
            "total_runs": total,
            "status_counts": status_counts,
            "avg_latency_ms": round(total_latency / total, 2),
            "total_prompt_tokens": prompt_tokens,
            "total_completion_tokens": completion_tokens,
            "tool_calls": tool_calls,
            "tool_success_rate": round(tool_ok / tool_calls, 4) if tool_calls else 1.0,
        }
