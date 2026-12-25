"""Three chunking strategies for RAG comparison: fixed, recursive, and markdown_section."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from .loader import PolicyDocument

ChunkStrategy = Literal["fixed", "recursive", "markdown_section"]


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    section_title: str
    page_number: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_fixed(text: str, chunk_size: int, overlap: int) -> list[tuple[str, str]]:
    step = max(1, chunk_size - overlap)
    chunks: list[tuple[str, str]] = []
    for i in range(0, len(text), step):
        part = text[i : i + chunk_size].strip()
        if len(part) >= 40:
            chunks.append(("General", part))
        if i + chunk_size >= len(text):
            break
    return chunks


def _split_recursive(text: str, chunk_size: int, overlap: int) -> list[tuple[str, str]]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[tuple[str, str]] = []
    buffer = ""
    current_section = "Overview"

    for para in paragraphs:
        heading_match = re.match(r"^#{1,3}\s+(.+)$", para.splitlines()[0].strip())
        if heading_match:
            current_section = heading_match.group(1).strip()

        if len(buffer) + len(para) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{para}".strip() if buffer else para
        else:
            if buffer:
                chunks.append((current_section, buffer))
                tail = buffer[-overlap:].strip() if overlap > 0 else ""
                buffer = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= chunk_size else para
            else:
                # Single paragraph exceeds chunk_size -> fall back to sentence/fixed slicing
                for sec, sub in _split_fixed(para, chunk_size, overlap):
                    chunks.append((current_section or sec, sub))
                buffer = ""

    if buffer:
        chunks.append((current_section, buffer))
    return chunks


def _split_markdown_section(text: str, chunk_size: int, overlap: int) -> list[tuple[str, str]]:
    # Split cleanly at ## headings, keeping heading inside the chunk text for retrieval precision
    parts = re.split(r"(?m)(?=^##\s+)", text)
    chunks: list[tuple[str, str]] = []
    for part in parts:
        cleaned = part.strip()
        if len(cleaned) < 40:
            continue
        first_line = cleaned.splitlines()[0].strip()
        if first_line.startswith("## "):
            sec_title = first_line[3:].strip()
        elif first_line.startswith("# "):
            sec_title = first_line[2:].strip()
        else:
            sec_title = "Overview"

        if len(cleaned) <= chunk_size:
            chunks.append((sec_title, cleaned))
        else:
            for _, sub in _split_recursive(cleaned, chunk_size, overlap):
                prefix = f"[{sec_title}]\n" if not sub.startswith("##") and not sub.startswith("#") else ""
                chunks.append((sec_title, f"{prefix}{sub}".strip()))
    return chunks


def chunk_documents(
    docs: list[PolicyDocument],
    strategy: ChunkStrategy = "markdown_section",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Chunk page-level documents using the chosen strategy while preserving rich metadata."""
    out: list[TextChunk] = []
    for doc in docs:
        if strategy == "fixed":
            pairs = _split_fixed(doc.text, chunk_size, chunk_overlap)
        elif strategy == "recursive":
            pairs = _split_recursive(doc.text, chunk_size, chunk_overlap)
        elif strategy == "markdown_section":
            pairs = _split_markdown_section(doc.text, chunk_size, chunk_overlap)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")

        for idx, (sec_title, content) in enumerate(pairs):
            meta = {
                **doc.metadata,
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source_filename": doc.source_filename,
                "page_number": doc.page_number,
                "section_title": sec_title,
                "chunk_strategy": strategy,
                "chunk_size": chunk_size,
            }
            out.append(
                TextChunk(
                    chunk_id=f"{doc.doc_id}_p{doc.page_number}_c{idx}",
                    doc_id=doc.doc_id,
                    chunk_index=idx,
                    content=content,
                    section_title=sec_title,
                    page_number=doc.page_number,
                    metadata=meta,
                )
            )
    return out
