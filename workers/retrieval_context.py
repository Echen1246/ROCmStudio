from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from workers.parse_files import read_upload


WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+-]{2,}")


def retrieve_upload_context(project_dir: Path, query: str, *, max_chars: int = 4200) -> str:
    """Return relevant uploaded-file snippets for the inference prompt.

    Fine-tuning teaches behavior; it is not reliable document lookup. The Try-It
    route uses this small lexical retriever to give the served adapter direct
    access to the uploaded files at generation time.
    """
    uploads_dir = project_dir / "uploads"
    if not uploads_dir.exists():
        return ""

    chunks: list[tuple[int, str, str]] = []
    query_terms = set(_terms(query))
    for upload in sorted(uploads_dir.iterdir()):
        if upload.is_dir():
            continue
        for chunk in _chunks_for_upload(upload):
            score = _score(query_terms, chunk)
            chunks.append((score, upload.name, chunk))

    if not chunks:
        return ""

    chunks.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    used = 0
    for score, source, chunk in chunks:
        if score <= 0 and selected:
            continue
        block = f"Source: {source}\n{chunk.strip()}"
        if used + len(block) + 2 > max_chars:
            continue
        selected.append(block)
        used += len(block) + 2
        if used >= max_chars:
            break

    return "\n\n---\n\n".join(selected)


def _chunks_for_upload(path: Path) -> list[str]:
    try:
        records = read_upload(path)
    except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, RuntimeError, ValueError, TypeError):
        return []

    chunks: list[str] = []
    for record in records:
        text = record.get("text")
        if not text and record.get("instruction") and record.get("response"):
            text = f"Instruction: {record['instruction']}\nResponse: {record['response']}"
        if not text and record.get("messages"):
            text = json.dumps(record["messages"], ensure_ascii=True)
        if text:
            chunks.extend(_split_text(str(text)))
    return chunks


def _split_text(text: str, *, chunk_chars: int = 1200, overlap: int = 160) -> list[str]:
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not normalized:
        return []

    sections = re.split(r"(?=^#{1,4}\s+)", normalized, flags=re.MULTILINE)
    chunks: list[str] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if len(section) <= chunk_chars:
            chunks.append(section)
            continue
        start = 0
        while start < len(section):
            chunk = section[start : start + chunk_chars].strip()
            if chunk:
                chunks.append(chunk)
            start += chunk_chars - overlap
    return chunks


def _terms(text: str) -> list[str]:
    return [word.lower() for word in WORD_RE.findall(text)]


def _score(query_terms: set[str], chunk: str) -> int:
    if not query_terms:
        return 1
    chunk_terms = set(_terms(chunk))
    return len(query_terms & chunk_terms)
