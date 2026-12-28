"""混合检索引擎：BM25 关键词检索 + 向量语义/TF-IDF 检索 + RRF 倒排融合。"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .text_utils import DocumentChunk, chunk_markdown, tokenize

RetrievalMode = Literal["hybrid", "bm25", "vector"]


@dataclass(frozen=True)
class SearchHit:
    """单条检索命中结果，包含原始分数和置信度以便拒答判定。"""

    chunk: DocumentChunk
    rrf_score: float
    bm25_score: float
    vector_score: float
    confidence: float


class BM25Index:
    """经典 Okapi BM25 稀疏检索实现（k1=1.5, b=0.75）。"""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.num_docs = len(texts)
        self.avgdl = sum(self.doc_lens) / self.num_docs if self.num_docs else 1.0

        df: Counter[str] = Counter()
        for freq_map in self.doc_freqs:
            for term in freq_map:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((self.num_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.num_docs:
            return [0.0] * self.num_docs

        scores: list[float] = []
        for idx, freq_map in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx] or 1
            score = 0.0
            for term in set(q_tokens):
                tf = freq_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append(score)
        return scores


class LocalTfidfEmbedder:
    """零依赖本地 TF-IDF L2 归一化向量器（无远程 Embedding 接口时的离线兜底）。"""

    def __init__(self, texts: list[str]) -> None:
        num_docs = len(texts)
        tokenized = [tokenize(t) for t in texts]
        df: Counter[str] = Counter()
        for tokens in tokenized:
            for term in set(tokens):
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((num_docs + 1) / (count + 1)) + 1.0
            for term, count in df.items()
        }
        self.doc_vectors = [self._encode_tokens(tokens) for tokens in tokenized]

    def _encode_tokens(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, tf in counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            weight = (1.0 + math.log(tf)) * idf
            vec[term] = weight
            norm_sq += weight * weight
        if norm_sq <= 0.0:
            return {}
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return {term: val * inv_norm for term, val in vec.items()}

    def score_all(self, query: str) -> list[float]:
        q_vec = self._encode_tokens(tokenize(query))
        if not q_vec:
            return [0.0] * len(self.doc_vectors)
        scores: list[float] = []
        for d_vec in self.doc_vectors:
            dot = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            scores.append(dot)
        return scores


class RemoteEmbedder:
    """OpenAI 兼容 `/embeddings` 接口向量检索器（带本地磁盘缓存防重复计费）。"""

    def __init__(
        self,
        texts: list[str],
        base_url: str,
        api_key: str,
        model: str,
        cache_path: Path,
        timeout_sec: int = 30,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.cache_path = cache_path
        self.timeout_sec = timeout_sec
        self.cache: dict[str, list[float]] = self._load_cache()
        self.doc_vectors = self._embed_many(texts)

    def _load_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.is_file():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False), encoding="utf-8"
        )

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode("utf-8")).hexdigest()

    def _request_embeddings(self, inputs: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": inputs}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        items = sorted(body["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]

    def _embed_many(self, texts: list[str]) -> list[list[float]]:
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        results: list[list[float] | None] = [None] * len(texts)

        for idx, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self.cache:
                results[idx] = self.cache[key]
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            fetched = self._request_embeddings(missing_texts)
            for idx, vec in zip(missing_indices, fetched):
                results[idx] = vec
                self.cache[self._cache_key(texts[idx])] = vec
            self._save_cache()

        return [vec or [] for vec in results]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a <= 0.0 or norm_b <= 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def score_all(self, query: str) -> list[float]:
        q_vec = self._embed_many([query])[0]
        return [self._cosine(q_vec, d_vec) for d_vec in self.doc_vectors]


class HybridRetriever:
    """支持 bm25 / vector / hybrid(RRF) 三种模式的混合检索器。"""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        vector_index: LocalTfidfEmbedder | RemoteEmbedder | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        texts = [c.searchable_text() for c in chunks]
        self.bm25 = BM25Index(texts)
        self.vector = vector_index if vector_index is not None else LocalTfidfEmbedder(texts)
        self.using_remote_embedding = isinstance(self.vector, RemoteEmbedder)

    @classmethod
    def from_directory(
        cls,
        docs_dir: str | Path,
        chunk_size: int = 240,
        chunk_overlap: int = 40,
        remote_embed_cfg: dict[str, Any] | None = None,
    ) -> HybridRetriever:
        src = Path(docs_dir)
        if not src.is_dir():
            raise ValueError(f"知识库目录不存在：{src}")

        chunks: list[DocumentChunk] = []
        for path in sorted(src.iterdir(), key=lambda p: p.name.lower()):
            if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
                continue
            content = path.read_text(encoding="utf-8")
            chunks.extend(
                chunk_markdown(
                    doc_name=path.name,
                    content=content,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
        if not chunks:
            raise ValueError(f"知识库目录中没有可索引的 .md/.txt 文档：{src}")

        texts = [c.searchable_text() for c in chunks]
        vector_index: LocalTfidfEmbedder | RemoteEmbedder = LocalTfidfEmbedder(texts)
        if remote_embed_cfg and remote_embed_cfg.get("model"):
            try:
                vector_index = RemoteEmbedder(
                    texts=texts,
                    base_url=remote_embed_cfg["base_url"],
                    api_key=remote_embed_cfg["api_key"],
                    model=remote_embed_cfg["model"],
                    cache_path=Path(remote_embed_cfg["cache_path"]),
                    timeout_sec=int(remote_embed_cfg.get("timeout_sec", 30)),
                )
            except (urllib.error.URLError, OSError, KeyError, ValueError):
                # 远程向量接口不可用时自动退化为本地 TF-IDF，保证离线或单元测试稳健
                vector_index = LocalTfidfEmbedder(texts)

        return cls(chunks=chunks, vector_index=vector_index)

    def save_index(self, index_path: str | Path) -> Path:
        target = Path(index_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target

    @classmethod
    def load_index(
        cls,
        index_path: str | Path,
        remote_embed_cfg: dict[str, Any] | None = None,
    ) -> HybridRetriever:
        path = Path(index_path)
        if not path.is_file():
            raise ValueError(f"索引文件不存在，请先执行 ingest：{path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk.from_dict(item) for item in payload.get("chunks", [])]
        if not chunks:
            raise ValueError(f"索引文件为空：{path}")

        texts = [c.searchable_text() for c in chunks]
        vector_index: LocalTfidfEmbedder | RemoteEmbedder = LocalTfidfEmbedder(texts)
        if remote_embed_cfg and remote_embed_cfg.get("model"):
            try:
                vector_index = RemoteEmbedder(
                    texts=texts,
                    base_url=remote_embed_cfg["base_url"],
                    api_key=remote_embed_cfg["api_key"],
                    model=remote_embed_cfg["model"],
                    cache_path=Path(remote_embed_cfg["cache_path"]),
                    timeout_sec=int(remote_embed_cfg.get("timeout_sec", 30)),
                )
            except (urllib.error.URLError, OSError, KeyError, ValueError):
                vector_index = LocalTfidfEmbedder(texts)
        return cls(chunks=chunks, vector_index=vector_index)

    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode = "hybrid",
    ) -> list[SearchHit]:
        if not query.strip() or not self.chunks or top_k <= 0:
            return []

        bm25_scores = self.bm25.score_all(query)
        vec_scores = self.vector.score_all(query)

        bm25_ranked = sorted(
            [i for i, s in enumerate(bm25_scores) if s > 0.0],
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        vec_ranked = sorted(
            [i for i, s in enumerate(vec_scores) if s > 0.0],
            key=lambda i: vec_scores[i],
            reverse=True,
        )

        bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}
        vec_rank_map = {idx: rank + 1 for rank, idx in enumerate(vec_ranked)}

        rrf_scores = [0.0] * len(self.chunks)
        for idx in range(len(self.chunks)):
            if mode in {"hybrid", "bm25"} and idx in bm25_rank_map:
                rrf_scores[idx] += 1.0 / (self.rrf_k + bm25_rank_map[idx])
            if mode in {"hybrid", "vector"} and idx in vec_rank_map:
                rrf_scores[idx] += 1.0 / (self.rrf_k + vec_rank_map[idx])

        matched = [i for i, s in enumerate(rrf_scores) if s > 0.0]
        if mode == "bm25":
            matched.sort(key=lambda i: bm25_scores[i], reverse=True)
        elif mode == "vector":
            matched.sort(key=lambda i: vec_scores[i], reverse=True)
        else:
            matched.sort(
                key=lambda i: (rrf_scores[i], vec_scores[i], bm25_scores[i]),
                reverse=True,
            )

        hits: list[SearchHit] = []
        for idx in matched[:top_k]:
            # 将向量相似度与饱和 BM25 组合成 [0, 1] 区间置信度，用于越界拒答门槛
            bm25_norm = bm25_scores[idx] / (bm25_scores[idx] + 20.0) if bm25_scores[idx] > 0 else 0.0
            vec_clamped = max(0.0, min(1.0, vec_scores[idx]))
            confidence = round(0.35 * bm25_norm + 0.65 * vec_clamped, 4)
            hits.append(
                SearchHit(
                    chunk=self.chunks[idx],
                    rrf_score=round(rrf_scores[idx], 6),
                    bm25_score=round(bm25_scores[idx], 4),
                    vector_score=round(vec_scores[idx], 4),
                    confidence=confidence,
                )
            )
        return hits
