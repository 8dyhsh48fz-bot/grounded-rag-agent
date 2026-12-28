"""统一 LLM 客户端：支持 OpenAI 兼容接口（带重试）与零成本离线 MockLLM。"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolCall:
    """单次工具调用请求（保留原始参数与解析错误以便 Agent 自纠错）。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    """标准化模型返回结构。"""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


class OpenAICompatClient:
    """标准 `/chat/completions` HTTP 客户端，兼容 DeepSeek / Gemini / OpenAI / Ollama。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: int = 30,
        max_retries: int = 2,
    ) -> None:
        if not base_url or not api_key:
            raise ValueError("使用在线模型时必须配置 LLM_BASE_URL 与 LLM_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                return self._parse_response(raw)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"LLM API HTTP {exc.code}: {err_body[:300]}")
                # 429 限流或 5xx 服务端抖动做指数退避重试；401/400 等客户端错误直接抛出
                if exc.code not in {429, 500, 502, 503, 504} or attempt == self.max_retries:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = RuntimeError(f"LLM 网络请求失败：{exc}")
                if attempt == self.max_retries:
                    raise last_error from exc

            time.sleep(0.6 * (2**attempt))

        raise last_error or RuntimeError("LLM 请求失败")

    def _parse_response(self, raw: dict[str, Any]) -> LLMResponse:
        choice = raw["choices"][0]["message"]
        content = choice.get("content") or ""
        usage = raw.get("usage") or {}
        tool_calls: list[ToolCall] = []

        for idx, tc in enumerate(choice.get("tool_calls") or []):
            func = tc.get("function") or {}
            name = str(func.get("name") or "")
            raw_args = str(func.get("arguments") or "{}")
            call_id = str(tc.get("id") or f"call_{idx + 1}")
            try:
                parsed = json.loads(raw_args)
                if not isinstance(parsed, dict):
                    raise ValueError("tool arguments 必须是 JSON 对象")
                tool_calls.append(
                    ToolCall(id=call_id, name=name, arguments=parsed, raw_arguments=raw_args)
                )
            except (json.JSONDecodeError, ValueError) as exc:
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        arguments={},
                        raw_arguments=raw_args,
                        parse_error=f"参数 JSON 解析失败：{exc}",
                    )
                )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            model=str(raw.get("model") or self.model),
        )


class MockLLMClient:
    """离线确定性模拟模型：用于无 Key 快速体验与 CI 测试，真实驱动工具执行与引用检验。"""

    model = "offline-mock-llm"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        user_query = ""
        tool_outputs: list[tuple[str, dict[str, Any]]] = []
        for msg in messages:
            if msg.get("role") == "user":
                user_query = str(msg.get("content") or "")
            elif msg.get("role") == "tool":
                name = str(msg.get("name") or "")
                try:
                    data = json.loads(str(msg.get("content") or "{}"))
                except json.JSONDecodeError:
                    data = {"raw": msg.get("content")}
                tool_outputs.append((name, data))

        called_names = [name for name, _ in tool_outputs]
        in_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 2

        # 第 1 步：先检索知识库
        if "search_docs" not in called_names:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="mock_call_1",
                        name="search_docs",
                        arguments={"query": user_query, "top_k": 4},
                    )
                ],
                prompt_tokens=in_tokens,
                completion_tokens=24,
                model=self.model,
            )

        search_data = next(data for name, data in tool_outputs if name == "search_docs")
        hits = search_data.get("hits") or []
        below_threshold = bool(search_data.get("below_threshold"))

        if not hits or below_threshold:
            answer = (
                "知识库中未检索到足够依据来回答该问题（检索最高置信度低于安全阈值），"
                "为避免编造已拒绝作答。"
            )
            return LLMResponse(
                content=answer,
                prompt_tokens=in_tokens,
                completion_tokens=len(answer),
                model=self.model,
            )

        # 若问题涉及部门预算或报销单编号，继续调用只读 SQL 工具查询实时业务数据
        needs_sql = any(
            kw in user_query for kw in ("预算", "报销单", "CLM-", "技术部", "运营部", "市场部", "产品部")
        )
        if needs_sql and "query_sql" not in called_names:
            if "CLM-103" in user_query or "运营部" in user_query:
                sql = (
                    "SELECT b.department, b.quarter, b.total_budget - b.spent_amount AS remaining_budget, "
                    "c.claim_id, c.amount AS claim_amount, c.status "
                    "FROM department_budgets b "
                    "LEFT JOIN expense_claims c ON b.department = c.department "
                    "WHERE b.department = '运营部'"
                )
            else:
                sql = (
                    "SELECT department, quarter, total_budget - spent_amount AS remaining_budget "
                    "FROM department_budgets WHERE department = '技术部' AND quarter = '2026-Q4'"
                )
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="mock_call_2",
                        name="query_sql",
                        arguments={"sql": sql},
                    )
                ],
                prompt_tokens=in_tokens,
                completion_tokens=42,
                model=self.model,
            )

        # 若涉及 1800 元 3 晚住宿计算，调用安全计算器算出准确差额
        if "1800" in user_query and "3 晚" in user_query and "safe_calc" not in called_names:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="mock_call_3",
                        name="safe_calc",
                        arguments={"expression": "1800 - 500 * 3"},
                    )
                ],
                prompt_tokens=in_tokens,
                completion_tokens=22,
                model=self.model,
            )

        # 汇总真实检索命中片段与工具结果，生成严格带引用的回答
        top_hit = hits[0]
        cite = f"[{top_hit['chunk_id']}]"
        parts = [f"根据知识库 {cite}（章节：{top_hit['section']}）：{top_hit['snippet']}"]

        for name, data in tool_outputs:
            if name == "query_sql" and data.get("rows"):
                parts.append(f"业务数据库查询结果：{json.dumps(data['rows'], ensure_ascii=False)}")
            elif name == "safe_calc" and "result" in data:
                parts.append(f"超标金额计算结果为 {data['result']} 元（1800 - 500 * 3 = {data['result']}）。")

        if "1800" in user_query and "3 晚" in user_query:
            parts.append(f"结论：不符合一线城市每晚 500 元标准，超出 300 元 {cite}。")
        elif "CLM-103" in user_query:
            parts.append(f"结论：CLM-103 金额 12500 元超过 10000 元，须由分管 VP 最终审批 {cite}。")

        answer = "\n".join(parts)
        return LLMResponse(
            content=answer,
            prompt_tokens=in_tokens,
            completion_tokens=len(answer) // 2,
            model=self.model,
        )
