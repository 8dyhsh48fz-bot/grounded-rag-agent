"""零依赖中英文混合分词与按 Markdown 章节切块工具。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

# 常见无实义虚词，降低跨文档误匹配（尤其是 out-of-scope 越界题）
STOP_CHARS = frozenset("的了是在和与及有到把被让给将向从对为吗呢啊呀吧嘛")
ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class DocumentChunk:
    """带来源与章节上下文的最小检索单元。"""

    chunk_id: str
    doc_name: str
    section: str
    text: str

    def searchable_text(self) -> str:
        return f"{self.section}\n{self.text}" if self.section else self.text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentChunk:
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_name=str(data["doc_name"]),
            section=str(data.get("section", "")),
            text=str(data["text"]),
        )


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文/数字按词保留，中文提取过滤虚词后的单字与双字词。"""
    lowered = text.lower()
    tokens: list[str] = []

    for match in ASCII_TOKEN_RE.finditer(lowered):
        word = match.group(0)
        tokens.append(word)
        # 对 CLM-103 / 2026-Q4 这类复合编号补充拆分子词，便于精确检索
        if "-" in word or "_" in word:
            for part in re.split(r"[-_]", word):
                if part:
                    tokens.append(part)

    for match in CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        meaningful = [ch for ch in run if ch not in STOP_CHARS]
        tokens.extend(meaningful)
        for i in range(len(run) - 1):
            bigram = run[i : i + 2]
            if not (bigram[0] in STOP_CHARS and bigram[1] in STOP_CHARS):
                tokens.append(bigram)

    return tokens


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """超长段落按字符窗口切分，保留重叠区防止跨界信息被截断。"""
    if len(text) <= chunk_size:
        return [text]
    step = max(1, chunk_size - chunk_overlap)
    pieces: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(text):
            break
        start += step
    return pieces


def chunk_markdown(
    doc_name: str,
    content: str,
    chunk_size: int = 240,
    chunk_overlap: int = 40,
) -> list[DocumentChunk]:
    """按 Markdown 标题分组后按段落打包切块，保证语义完整与可溯源。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")

    sections: list[tuple[str, list[str]]] = []
    current_section = doc_name
    current_lines: list[str] = []

    for line in content.splitlines():
        heading_match = HEADING_RE.match(line)
        if heading_match:
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = heading_match.group(2).strip()
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_lines))

    chunks: list[DocumentChunk] = []
    counter = 1
    for section, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buffer = ""
        for para in paragraphs:
            if len(para) > chunk_size:
                if buffer:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc_name}#c{counter}",
                            doc_name=doc_name,
                            section=section,
                            text=buffer,
                        )
                    )
                    counter += 1
                    buffer = ""
                for piece in _split_long_text(para, chunk_size, chunk_overlap):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc_name}#c{counter}",
                            doc_name=doc_name,
                            section=section,
                            text=piece,
                        )
                    )
                    counter += 1
                continue

            candidate = f"{buffer}\n\n{para}".strip() if buffer else para
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_name}#c{counter}",
                        doc_name=doc_name,
                        section=section,
                        text=buffer,
                    )
                )
                counter += 1
                overlap_prefix = buffer[-chunk_overlap:].strip() if chunk_overlap else ""
                if overlap_prefix and len(overlap_prefix) + 2 + len(para) <= chunk_size:
                    buffer = f"{overlap_prefix}\n\n{para}"
                else:
                    buffer = para

        if buffer:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_name}#c{counter}",
                    doc_name=doc_name,
                    section=section,
                    text=buffer,
                )
            )
            counter += 1

    return chunks
