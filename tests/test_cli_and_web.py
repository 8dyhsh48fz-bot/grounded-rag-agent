"""CLI 与本地 Web UI 端到端单元测试。"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from grounded_rag_agent.cli import main
from grounded_rag_agent.config import load_config
from grounded_rag_agent.web_ui import create_server


class CliAndWebTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        src_root = Path(__file__).resolve().parent.parent
        shutil.copytree(src_root / "sample_data", self.root / "sample_data")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--root", str(self.root), *argv])
        return code, out.getvalue(), err.getvalue()

    def test_cli_ingest_ask_eval_and_traces(self) -> None:
        code, stdout, _ = self.run_cli(["ingest"])
        self.assertEqual(code, 0)
        self.assertIn("索引构建完成", stdout)

        code, stdout, _ = self.run_cli(["ask", "--mock", "--json", "上海住宿上限多少元？"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["trace_id"] if "trace_id" in payload else payload.get("status"), payload.get("trace_id") or "answered")
        self.assertEqual(payload["status"], "answered")

        report_file = self.root / "report.md"
        code, _, _ = self.run_cli(["eval", "--mock", "--out", str(report_file)])
        self.assertEqual(code, 0)
        self.assertTrue(report_file.is_file())

        code, stdout, _ = self.run_cli(["traces", "--limit", "5"])
        self.assertEqual(code, 0)
        self.assertIn("total_runs", stdout)

    def test_cli_invalid_docs_returns_error_code(self) -> None:
        code, _, stderr = self.run_cli(["ingest", "--docs", str(self.root / "不存在")])
        self.assertEqual(code, 1)
        self.assertIn("错误", stderr)

    def test_web_ui_endpoints_work(self) -> None:
        self.run_cli(["ingest"])
        cfg = load_config(self.root)
        server = create_server(cfg, force_mock=True, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(health["ok"])
            self.assertEqual(health["mode"], "mock")

            req = urllib.request.Request(
                f"{base}/api/ask",
                data=json.dumps({"question": "P0 故障几分钟响应？"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                ask_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(ask_res["trace"]["status"], "answered")
            self.assertTrue(ask_res["cited_chunks"])

            eval_req = urllib.request.Request(f"{base}/api/eval", data=b"{}", method="POST")
            with urllib.request.urlopen(eval_req, timeout=10) as resp:
                eval_res = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(eval_res["passed_cases"], 16)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
