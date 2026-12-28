"""llm 客户端单元测试：OpenAI 兼容响应解析、畸形工具参数容错与重试退避。"""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from grounded_rag_agent.llm import OpenAICompatClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class OpenAICompatClientTest(unittest.TestCase):
    def test_parses_valid_and_malformed_tool_calls(self) -> None:
        payload = {
            "model": "demo-model",
            "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "function": {
                                    "name": "safe_calc",
                                    "arguments": '{"expression": "1+2"}',
                                },
                            },
                            {
                                "id": "tc2",
                                "function": {
                                    "name": "search_docs",
                                    "arguments": "{bad-json",
                                },
                            },
                        ],
                    }
                }
            ],
        }
        client = OpenAICompatClient("https://example.com/v1", "sk-test", "demo-model")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(payload)):
            res = client.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(res.prompt_tokens, 12)
        self.assertEqual(res.completion_tokens, 8)
        self.assertEqual(len(res.tool_calls), 2)
        self.assertIsNone(res.tool_calls[0].parse_error)
        self.assertEqual(res.tool_calls[0].arguments, {"expression": "1+2"})
        self.assertIsNotNone(res.tool_calls[1].parse_error)

    def test_retries_on_429_then_succeeds(self) -> None:
        http_429 = urllib.error.HTTPError(
            url="https://example.com/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"rate limit"),
        )
        ok_payload = {
            "model": "demo-model",
            "choices": [{"message": {"content": "ok"}}],
        }
        client = OpenAICompatClient(
            "https://example.com/v1", "sk-test", "demo-model", max_retries=1
        )
        with (
            patch("urllib.request.urlopen", side_effect=[http_429, _FakeHTTPResponse(ok_payload)]),
            patch("time.sleep", return_value=None),
        ):
            res = client.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(res.content, "ok")


if __name__ == "__main__":
    unittest.main()
