"""ReAct Agent 主循环：工具编排、Schema 容错自愈、最大步数截断与幻觉拒答护栏。"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from .llm import LLMClient
from .observability import AgentTrace, StepTrace, TraceStore, utc_now_iso
from .tools import ToolRegistry, format_tool_result

CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.-]+#c\d+)\]")
REFUSAL_HINTS = ("未检索到", "没有提到", "未提及", "无法回答", "缺乏依据", "拒绝作答", "不知道")

SYSTEM_PROMPT = """你是企业制度与运营数据助手，必须严格遵循以下规则：
1. 回答制度、流程、规范或应急问题前，先调用 search_docs 检索知识库。
2. 涉及部门预算、报销单状态等结构化数据时，调用 query_sql（只读 SELECT）。
3. 涉及差额、乘除、汇总等算术时，调用 safe_calc 精确计算，不要心算。
4. 如果 search_docs 返回 below_threshold 为 true 或未找到相关依据，必须明确拒答，说明「知识库未包含相关信息」，严禁编造。
5. 回答正文中的每条规则依据都必须附带对应引用编号，格式如 [travel_policy.md#c1]。"""


def extract_citations(text: str) -> list[str]:
    """按出现顺序提取并去重 `[doc#cN]` 格式的引用标识。"""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_RE.finditer(text):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def _truncate_text(text: str, limit: int = 160) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


class GroundedAgent:
    """带可观测性与防幻觉护栏的 ReAct 工具调用 Agent。"""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        trace_store: TraceStore | None = None,
        max_steps: int = 6,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")
        self.llm = llm
        self.registry = registry
        self.trace_store = trace_store
        self.max_steps = max_steps

    def run(self, question: str) -> AgentTrace:
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("问题不能为空")

        started_at = time.perf_counter()
        trace = AgentTrace(
            trace_id=uuid.uuid4().hex[:12],
            created_at=utc_now_iso(),
            question=clean_q,
            model=str(getattr(self.llm, "model", "unknown")),
            answer="",
            status="error",
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": clean_q},
        ]
        tool_schemas = self.registry.openai_tools()
        retrieved_ids: set[str] = set()
        saw_search = False
        all_searches_below_threshold = True
        saw_sql_rows = False

        try:
            for step_num in range(1, self.max_steps + 1):
                llm_t0 = time.perf_counter()
                response = self.llm.chat(messages, tools=tool_schemas)
                llm_ms = round((time.perf_counter() - llm_t0) * 1000, 2)

                trace.model = response.model or trace.model
                trace.prompt_tokens += response.prompt_tokens
                trace.completion_tokens += response.completion_tokens

                if not response.tool_calls:
                    answer_text = response.content.strip()
                    trace.steps.append(
                        StepTrace(
                            step=step_num,
                            kind="llm",
                            name="final_answer",
                            input_summary=_truncate_text(clean_q),
                            output_summary=_truncate_text(answer_text),
                            ok=True,
                            latency_ms=llm_ms,
                        )
                    )

                    # 安全护栏：所有检索均低于阈值且未查出业务数据时，不允许模型硬编答案
                    if saw_search and all_searches_below_threshold and not saw_sql_rows:
                        if not any(hint in answer_text for hint in REFUSAL_HINTS):
                            answer_text = (
                                "知识库中未检索到足够高置信度的依据，为避免编造信息已触发安全拒答。"
                            )
                            trace.steps.append(
                                StepTrace(
                                    step=step_num,
                                    kind="guard",
                                    name="low_confidence_refusal",
                                    input_summary="all searches below threshold",
                                    output_summary="enforced grounded refusal",
                                    ok=True,
                                    latency_ms=0.0,
                                )
                            )
                        trace.status = "refused"
                    elif any(hint in answer_text for hint in REFUSAL_HINTS) and not retrieved_ids:
                        trace.status = "refused"
                    else:
                        trace.status = "answered"

                    cited = extract_citations(answer_text)
                    trace.citations = [c for c in cited if c in retrieved_ids]
                    trace.ungrounded_citations = [c for c in cited if c not in retrieved_ids]
                    trace.retrieved_chunks = sorted(retrieved_ids)
                    trace.answer = answer_text
                    return trace

                # 记录模型发起工具调用的决策步骤
                call_names = ", ".join(tc.name for tc in response.tool_calls)
                trace.steps.append(
                    StepTrace(
                        step=step_num,
                        kind="llm",
                        name="plan_tools",
                        input_summary=_truncate_text(clean_q),
                        output_summary=f"call [{call_names}]",
                        ok=True,
                        latency_ms=llm_ms,
                    )
                )

                assistant_tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.raw_arguments
                            or json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in response.tool_calls
                ]
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": assistant_tool_calls,
                    }
                )

                for tc in response.tool_calls:
                    tool_t0 = time.perf_counter()
                    if tc.parse_error:
                        err_payload = {"error": tc.parse_error}
                        tool_ms = round((time.perf_counter() - tool_t0) * 1000, 2)
                        trace.steps.append(
                            StepTrace(
                                step=step_num,
                                kind="tool",
                                name=tc.name,
                                input_summary=_truncate_text(tc.raw_arguments),
                                output_summary="parse_error",
                                ok=False,
                                latency_ms=tool_ms,
                                error=tc.parse_error,
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": format_tool_result(err_payload),
                            }
                        )
                        continue

                    try:
                        result = self.registry.execute(tc.name, tc.arguments)
                        tool_ms = round((time.perf_counter() - tool_t0) * 1000, 2)
                        ok = True
                        err_msg = None

                        if tc.name == "search_docs":
                            saw_search = True
                            if not result.get("below_threshold"):
                                all_searches_below_threshold = False
                            for hit in result.get("hits") or []:
                                retrieved_ids.add(str(hit["chunk_id"]))
                        elif tc.name == "query_sql" and result.get("rows"):
                            saw_sql_rows = True
                    except ValueError as exc:
                        result = {"error": str(exc)}
                        tool_ms = round((time.perf_counter() - tool_t0) * 1000, 2)
                        ok = False
                        err_msg = str(exc)

                    trace.steps.append(
                        StepTrace(
                            step=step_num,
                            kind="tool",
                            name=tc.name,
                            input_summary=_truncate_text(
                                json.dumps(tc.arguments, ensure_ascii=False)
                            ),
                            output_summary=_truncate_text(format_tool_result(result)),
                            ok=ok,
                            latency_ms=tool_ms,
                            error=err_msg,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": format_tool_result(result),
                        }
                    )

            trace.status = "max_steps"
            trace.retrieved_chunks = sorted(retrieved_ids)
            trace.answer = (
                f"达到最大推理步数上限（{self.max_steps} 步）仍未收敛，已主动终止。"
            )
            return trace
        except Exception as exc:
            trace.status = "error"
            trace.answer = f"执行失败：{exc}"
            raise
        finally:
            trace.total_latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            if self.trace_store is not None:
                self.trace_store.append(trace)
