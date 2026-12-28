"""配置管理：支持环境变量与本地 .env 文件加载。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_env_file(env_path: str | Path = ".env") -> None:
    """读取轻量 .env 文件并写入未设置的环境变量（不覆盖系统已有变量）。"""
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数，当前值：{raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字，当前值：{raw!r}") from exc


@dataclass(frozen=True)
class AppConfig:
    """运行配置；未填写 API Key 时默认走离线 MockLLM 演示模式。"""

    project_root: Path
    docs_dir: Path
    index_path: Path
    db_path: Path
    traces_path: Path
    embed_cache_path: Path
    eval_dataset_path: Path

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_sec: int = 30

    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""

    chunk_size: int = 240
    chunk_overlap: int = 40
    top_k: int = 4
    min_score: float = 0.26
    max_steps: int = 6

    @property
    def is_live_llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_base_url)

    @property
    def is_remote_embedding_configured(self) -> bool:
        base = self.embedding_base_url or self.llm_base_url
        key = self.embedding_api_key or self.llm_api_key
        return bool(self.embedding_model and base and key)


def load_config(root_dir: str | Path | None = None) -> AppConfig:
    """从工作目录与 .env 加载完整配置。"""
    root = Path(root_dir).resolve() if root_dir else Path.cwd().resolve()
    load_env_file(root / ".env")
    cache_dir = root / ".rag_cache"

    return AppConfig(
        project_root=root,
        docs_dir=root / "sample_data" / "docs",
        index_path=cache_dir / "index.json",
        db_path=cache_dir / "demo_biz.db",
        traces_path=cache_dir / "traces.jsonl",
        embed_cache_path=cache_dir / "embed_cache.json",
        eval_dataset_path=root / "sample_data" / "eval_dataset.json",
        llm_base_url=os.environ.get("LLM_BASE_URL", "").strip().rstrip("/"),
        llm_api_key=os.environ.get("LLM_API_KEY", "").strip(),
        llm_model=os.environ.get("LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat",
        llm_timeout_sec=_env_int("LLM_TIMEOUT_SEC", 30),
        embedding_base_url=os.environ.get("EMBEDDING_BASE_URL", "").strip().rstrip("/"),
        embedding_api_key=os.environ.get("EMBEDDING_API_KEY", "").strip(),
        embedding_model=os.environ.get("EMBEDDING_MODEL", "").strip(),
        chunk_size=_env_int("RAG_CHUNK_SIZE", 240),
        chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 40),
        top_k=_env_int("RAG_TOP_K", 4),
        min_score=_env_float("RAG_MIN_SCORE", 0.26),
        max_steps=_env_int("AGENT_MAX_STEPS", 6),
    )
