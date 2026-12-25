"""Secure document loader for .md, .txt, and .pdf financial policy documents."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from ml.src.data.config import PROJECT_ROOT

POLICY_DIR = PROJECT_ROOT / "data" / "policies"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store" / "policy_index"
ALLOWED_EXTENSIONS = {".pdf", ".md", ".txt"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB


@dataclass
class PolicyDocument:
    doc_id: str
    title: str
    source_filename: str
    text: str
    page_number: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_markdown_headers(text: str, fallback_title: str) -> dict[str, Any]:
    meta: dict[str, Any] = {"title": fallback_title, "source_org": "Unknown", "effective_year": None, "doc_type": "policy"}
    lines = text.splitlines()[:12]
    for line in lines:
        s = line.strip()
        if s.startswith("# ") and meta["title"] == fallback_title:
            meta["title"] = s[2:].strip()
        elif s.lower().startswith("source organization:"):
            meta["source_org"] = s.split(":", 1)[1].strip()
        elif s.lower().startswith("effective year:"):
            m = re.search(r"\b(19|20)\d{2}\b", s)
            if m:
                meta["effective_year"] = int(m.group(0))
        elif s.lower().startswith("document type:"):
            meta["doc_type"] = s.split(":", 1)[1].strip().lower()
    return meta


def load_policy_file(path: Path, extra_metadata: dict[str, Any] | None = None) -> list[PolicyDocument]:
    """Validate and load a single policy file (.pdf, .md, .txt) into page-level documents."""
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    size = path.stat().st_size
    if size > MAX_FILE_SIZE_BYTES:
        raise ValueError(f"File exceeds {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit.")

    file_hash = compute_file_hash(path)
    doc_id = f"doc_{file_hash[:12]}"
    fallback_title = path.stem.replace("_", " ").title()

    docs: list[PolicyDocument] = []
    if ext == ".pdf":
        reader = PdfReader(str(path))
        base_meta = {
            "title": fallback_title,
            "source_org": "Uploaded PDF",
            "effective_year": None,
            "doc_type": "policy",
            "file_hash": file_hash,
            "file_size_bytes": size,
        }
        if extra_metadata:
            base_meta.update({k: v for k, v in extra_metadata.items() if v is not None})
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                docs.append(
                    PolicyDocument(
                        doc_id=doc_id,
                        title=str(base_meta["title"]),
                        source_filename=path.name,
                        text=txt,
                        page_number=idx,
                        metadata={**base_meta, "page_number": idx},
                    )
                )
    else:
        raw_text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw_text:
            return []
        parsed = _parse_markdown_headers(raw_text, fallback_title)
        parsed["file_hash"] = file_hash
        parsed["file_size_bytes"] = size
        if extra_metadata:
            parsed.update({k: v for k, v in extra_metadata.items() if v is not None})
        docs.append(
            PolicyDocument(
                doc_id=doc_id,
                title=str(parsed["title"]),
                source_filename=path.name,
                text=raw_text,
                page_number=1,
                metadata={**parsed, "page_number": 1},
            )
        )
    return docs


def load_policy_directory(directory: Path = POLICY_DIR) -> list[PolicyDocument]:
    if not directory.exists():
        return []
    docs: list[PolicyDocument] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
            docs.extend(load_policy_file(path))
    return docs
