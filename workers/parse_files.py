from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Callable


PII_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
}

MAX_AGENTIC_CHUNKS = 48

AGENTIC_WORKER_ROLES = {
    3: ("extractor", "normalizer", "coverage"),
    6: ("extractor", "normalizer", "coverage", "safety", "format", "critic"),
}


def read_upload(path: Path) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [{"source": path.name, "text": extract_pdf_text(path), "kind": "pdf_text"}]
    if suffix in {".md", ".txt"}:
        text = path.read_text(errors="ignore").strip()
        return [{"source": path.name, "text": text}]
    if suffix in {".csv", ".tsv"}:
        with path.open(newline="", errors="ignore") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ","))
        records = []
        for index, row in enumerate(rows, start=1):
            question = row.get("question") or row.get("instruction") or row.get("prompt")
            answer = row.get("answer") or row.get("response") or row.get("completion")
            if question and answer:
                records.append({"source": path.name, "instruction": question, "response": answer})
            else:
                compact = "; ".join(f"{key}: {value}" for key, value in row.items() if value)
                records.append({"source": path.name, "text": compact, "row": str(index)})
        return records
    if suffix == ".json":
        item = json.loads(path.read_text(errors="ignore"))
        items = item if isinstance(item, list) else [item]
        records = []
        for index, row in enumerate(items, start=1):
            if not isinstance(row, dict):
                records.append({"source": path.name, "text": json.dumps(row, ensure_ascii=True), "row": str(index)})
                continue
            if "messages" in row:
                records.append({"source": path.name, "messages": row["messages"], "row": str(index)})
                continue
            question = row.get("question") or row.get("instruction") or row.get("prompt")
            answer = row.get("answer") or row.get("response") or row.get("completion")
            if question and answer:
                records.append({"source": path.name, "instruction": str(question), "response": str(answer), "row": str(index)})
            else:
                records.append({"source": path.name, "text": json.dumps(row, ensure_ascii=True), "row": str(index)})
        return records
    if suffix == ".jsonl":
        records = []
        for line in path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if "messages" in item:
                records.append({"source": path.name, "messages": item["messages"]})
            else:
                records.append({
                    "source": path.name,
                    "instruction": item.get("instruction") or item.get("prompt") or "",
                    "response": item.get("response") or item.get("completion") or "",
                })
        return records
    return [{"source": path.name, "text": path.read_text(errors="ignore")[:4000]}]


def extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise RuntimeError("PDF extraction requires pypdf to be installed.") from exc

    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ValueError(f"could not read PDF: {exc}") from exc
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except (PdfReadError, ValueError, TypeError) as exc:
            raise ValueError("encrypted PDF could not be decrypted") from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except (PdfReadError, ValueError, TypeError) as exc:
            raise ValueError(f"could not extract text from PDF page {page_number}: {exc}") from exc
        text = normalize_extracted_text(text)
        if text:
            pages.append(f"Page {page_number}\n{text}")

    extracted = "\n\n".join(pages).strip()
    if len(extracted) < 40:
        raise ValueError("PDF text extraction produced too little readable text")
    return extracted


def normalize_extracted_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_to_examples(record: dict[str, str]) -> list[dict[str, object]]:
    if "messages" in record:
        return [{"messages": record["messages"], "source": record["source"]}]
    if record.get("instruction") and record.get("response"):
        return [{
            "messages": [
                {"role": "system", "content": "You are a concise support assistant trained on the uploaded policy files."},
                {"role": "user", "content": record["instruction"]},
                {"role": "assistant", "content": record["response"]},
            ],
            "source": record["source"],
        }]

    text = (record.get("text") or "").strip()
    if not text:
        return []

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if len(part.strip()) > 20]
    examples = []
    for sentence in sentences[:20]:
        examples.append({
            "messages": [
                {"role": "system", "content": "You answer using only the uploaded company documents."},
                {"role": "user", "content": f"What should users know from {record['source']}?"},
                {"role": "assistant", "content": sentence},
            ],
            "source": record["source"],
        })
    return examples


def pii_flags_for(text: str, source: str) -> list[dict[str, str]]:
    flags = []
    for label, pattern in PII_PATTERNS.items():
        for match in pattern.finditer(text):
            flags.append({"source": source, "kind": label, "value": match.group(0)})
    return flags


def clean_project(
    project_dir: Path,
    target_task: str = "",
    cleaning_agent_model: str = "google/gemma-4-E2B-it",
    *,
    cleaning_mode: str = "basic",
    worker_count: int = 1,
    hf_token: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, object]:
    log = log or (lambda _message: None)
    uploads_dir = project_dir / "uploads"
    dataset_dir = project_dir / "datasets" / "latest"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    extracted_report = write_extracted_text_report(dataset_dir, uploads_dir)

    if cleaning_mode == "agentic":
        log("Loading Gemma cleaning worker and assigning document chunks.")
        examples, rejected, pii_flags, agent_report = agentic_examples(
            uploads_dir,
            target_task,
            cleaning_agent_model,
            worker_count,
            hf_token,
            log,
        )
    else:
        log("Running basic deterministic parser.")
        examples, rejected, pii_flags = basic_examples(uploads_dir)
        agent_report = {
            "workers": ["basic_parser"],
            "model_calls": 0,
            "chunks_processed": 0,
            "fallback_examples": 0,
        }

    seen = set()
    deduped = []
    for example in examples:
        key = json.dumps(example.get("messages", []), sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(example)

    split_at = max(1, int(len(deduped) * 0.85)) if deduped else 0
    train = deduped[:split_at]
    val = deduped[split_at:] or deduped[:1]

    write_jsonl(dataset_dir / "train.jsonl", train)
    write_jsonl(dataset_dir / "val.jsonl", val)
    write_jsonl(dataset_dir / "rejected_rows.jsonl", rejected)
    write_jsonl(dataset_dir / "pii_flags.jsonl", pii_flags)

    quality_score = quality_for(len(deduped), len(rejected), len(pii_flags))
    report = [
        "# Dataset Report",
        "",
        f"Target task: {target_task or 'Support assistant from uploaded files'}",
        f"Cleaning mode: {cleaning_mode}",
        f"Cleaning agent model: {cleaning_agent_model if cleaning_mode == 'agentic' else 'basic_parser'}",
        f"Worker roles: {', '.join(agent_report['workers'])}",
        f"Model calls: {agent_report['model_calls']}",
        f"Generated examples: {len(deduped)}",
        f"Extracted text records: {extracted_report['record_count']}",
        f"Training examples: {len(train)}",
        f"Validation examples: {len(val)}",
        f"Rejected rows: {len(rejected)}",
        f"PII flags: {len(pii_flags)}",
        f"Quality score: {quality_score}/100",
    ]
    (dataset_dir / "dataset_report.md").write_text("\n".join(report) + "\n")
    manifest = {
        "dataset_path": str(dataset_dir),
        "train_path": str(dataset_dir / "train.jsonl"),
        "val_path": str(dataset_dir / "val.jsonl"),
        "example_count": len(deduped),
        "train_count": len(train),
        "val_count": len(val),
        "rejected_count": len(rejected),
        "pii_flag_count": len(pii_flags),
        "quality_score": quality_score,
        "extracted_text_path": str(dataset_dir / "extracted_text.jsonl"),
        "extracted_record_count": extracted_report["record_count"],
        "extracted_error_count": extracted_report["error_count"],
        "cleaning_mode": cleaning_mode,
        "cleaning_agent_model": cleaning_agent_model if cleaning_mode == "agentic" else "basic_parser",
        "worker_count": worker_count,
        "worker_roles": agent_report["workers"],
        "model_calls": agent_report["model_calls"],
        "chunks_processed": agent_report["chunks_processed"],
        "fallback_examples": agent_report["fallback_examples"],
    }
    (dataset_dir / "cleaning_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def write_extracted_text_report(dataset_dir: Path, uploads_dir: Path) -> dict[str, int]:
    rows: list[dict[str, object]] = []
    errors = 0
    for upload in sorted(uploads_dir.iterdir()):
        if upload.is_dir():
            continue
        try:
            records = read_upload(upload)
        except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, RuntimeError, ValueError, TypeError) as exc:
            errors += 1
            rows.append({"source": upload.name, "error": f"{exc.__class__.__name__}: {exc}"})
            continue
        for index, record in enumerate(records, start=1):
            text = record.get("text")
            if not text and record.get("instruction") and record.get("response"):
                text = f"Instruction: {record['instruction']}\nResponse: {record['response']}"
            if not text and record.get("messages"):
                text = json.dumps(record["messages"], ensure_ascii=True)
            if not text:
                continue
            rows.append({
                "source": record.get("source", upload.name),
                "record_index": index,
                "kind": record.get("kind", upload.suffix.lower().lstrip(".") or "text"),
                "chars": len(text),
                "text": text,
            })
    write_jsonl(dataset_dir / "extracted_text.jsonl", rows)
    return {"record_count": len([row for row in rows if "text" in row]), "error_count": errors}


def basic_examples(uploads_dir: Path) -> tuple[list[dict[str, object]], list[dict[str, str]], list[dict[str, str]]]:
    examples: list[dict[str, object]] = []
    rejected: list[dict[str, str]] = []
    pii_flags: list[dict[str, str]] = []

    for upload in sorted(uploads_dir.iterdir()):
        if upload.is_dir():
            continue
        try:
            records = read_upload(upload)
        except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, RuntimeError, ValueError, TypeError) as exc:
            rejected.append({"source": upload.name, "reason": f"parse_error: {exc}"})
            continue
        for record in records:
            source = record.get("source", upload.name)
            raw_text = json.dumps(record, ensure_ascii=True)
            pii_flags.extend(pii_flags_for(raw_text, source))
            produced = text_to_examples(record)
            if produced:
                examples.extend(produced)
            else:
                rejected.append({"source": source, "reason": "empty_or_unsupported_record"})
    return examples, rejected, pii_flags


def agentic_examples(
    uploads_dir: Path,
    target_task: str,
    model_id: str,
    worker_count: int,
    hf_token: str | None,
    log: Callable[[str], None],
) -> tuple[list[dict[str, object]], list[dict[str, str]], list[dict[str, str]], dict[str, object]]:
    roles = list(AGENTIC_WORKER_ROLES.get(worker_count, AGENTIC_WORKER_ROLES[3]))
    chunks, fallback_examples, rejected, pii_flags = chunks_for_agentic(uploads_dir)
    if not chunks:
        raise RuntimeError("No supported uploaded content found for agentic cleaning.")

    cleaner = GemmaCleaningWorker(model_id=model_id, hf_token=hf_token)
    examples: list[dict[str, object]] = []
    model_calls = 0
    selected_chunks = select_agentic_chunks(chunks, MAX_AGENTIC_CHUNKS)
    max_chunks = len(selected_chunks)
    log(f"Agentic cleaning workers: {', '.join(roles)}.")
    log(f"Processing {max_chunks} of {len(chunks)} chunk(s) with one shared Gemma model.")
    if len(chunks) > max_chunks:
        log(f"Chunk cap kept a fair sample across files and skipped {len(chunks) - max_chunks} lower-priority chunk(s).")

    for index, chunk in enumerate(selected_chunks):
        role = roles[index % len(roles)]
        log(f"Worker {role} cleaning chunk {index + 1}/{max_chunks} from {chunk['source']}.")
        try:
            produced = cleaner.examples_for_chunk(
                role=role,
                target_task=target_task,
                source=str(chunk["source"]),
                text=str(chunk["text"]),
            )
        except (RuntimeError, ValueError, TypeError, json.JSONDecodeError) as exc:
            rejected.append({
                "source": str(chunk["source"]),
                "reason": f"agentic_generation_error:{role}:{exc}",
            })
            continue
        model_calls += 1
        if produced:
            examples.extend(produced)
        else:
            rejected.append({
                "source": str(chunk["source"]),
                "reason": f"agentic_empty_output:{role}",
            })

    if not examples:
        raise RuntimeError("Agentic cleaning produced no valid training examples.")

    examples.extend(fallback_examples)
    return examples, rejected, pii_flags, {
        "workers": roles,
        "model_calls": model_calls,
        "chunks_processed": max_chunks,
        "fallback_examples": len(fallback_examples),
    }


def chunks_for_agentic(
    uploads_dir: Path,
) -> tuple[list[dict[str, str]], list[dict[str, object]], list[dict[str, str]], list[dict[str, str]]]:
    chunks: list[dict[str, str]] = []
    fallback_examples: list[dict[str, object]] = []
    rejected: list[dict[str, str]] = []
    pii_flags: list[dict[str, str]] = []

    for upload in sorted(uploads_dir.iterdir()):
        if upload.is_dir():
            continue
        try:
            records = read_upload(upload)
        except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, RuntimeError, ValueError, TypeError) as exc:
            rejected.append({"source": upload.name, "reason": f"parse_error: {exc}"})
            continue
        for record in records:
            source = record.get("source", upload.name)
            raw_text = json.dumps(record, ensure_ascii=True)
            pii_flags.extend(pii_flags_for(raw_text, source))
            if record.get("messages") or (record.get("instruction") and record.get("response")):
                fallback_examples.extend(text_to_examples(record))
                continue
            text = (record.get("text") or "").strip()
            if not text:
                rejected.append({"source": source, "reason": "empty_or_unsupported_record"})
                continue
            for chunk in split_for_agentic(text):
                chunks.append({"source": source, "text": chunk})
    return chunks, fallback_examples, rejected, pii_flags


def select_agentic_chunks(chunks: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    if len(chunks) <= limit:
        return chunks

    grouped: dict[str, list[dict[str, str]]] = {}
    source_order: list[str] = []
    for chunk in chunks:
        source = chunk["source"]
        if source not in grouped:
            grouped[source] = []
            source_order.append(source)
        grouped[source].append(chunk)

    selected: list[dict[str, str]] = []
    while len(selected) < limit:
        added = False
        for source in source_order:
            source_chunks = grouped[source]
            if not source_chunks:
                continue
            selected.append(source_chunks.pop(0))
            added = True
            if len(selected) >= limit:
                break
        if not added:
            break
    return selected


def split_for_agentic(text: str, *, chunk_chars: int = 1800, overlap: int = 180) -> list[str]:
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


class GemmaCleaningWorker:
    def __init__(self, *, model_id: str, hf_token: str | None) -> None:
        import torch
        from transformers import AutoTokenizer

        from workers.model_loading import load_causal_lm

        self.torch = torch
        self.model_id = model_id
        token = hf_token or os.environ.get("HF_TOKEN")
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = load_causal_lm(model_id, token=token, dtype=dtype)
        self.model.eval()

    def examples_for_chunk(self, *, role: str, target_task: str, source: str, text: str) -> list[dict[str, object]]:
        prompt = agent_prompt(role=role, target_task=target_task, source=source, text=text)
        raw = self.generate(prompt)
        rows = parse_agent_json(raw)
        examples = []
        for row in rows:
            instruction = clean_cell(row.get("instruction", ""))
            response = clean_cell(row.get("response", ""))
            if len(instruction) < 8 or len(response) < 12:
                continue
            examples.append({
                "messages": [
                    {"role": "system", "content": target_task or "Answer using the uploaded files."},
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": response},
                ],
                "source": source,
                "worker_role": role,
            })
        return examples

    def generate(self, prompt: str) -> str:
        device = getattr(self.model, "device", None)
        if device is None:
            device = next(self.model.parameters()).device
        messages = [
            {
                "role": "system",
                "content": "You turn uploaded documents into accurate supervised fine-tuning examples. Return only JSON.",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            encoded = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        except (ValueError, TypeError, AttributeError, KeyError):
            encoded = self.tokenizer(prompt, return_tensors="pt", return_attention_mask=True)
        encoded = {key: value.to(device) if hasattr(value, "to") else value for key, value in encoded.items()}
        with self.torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=700,
                temperature=0.2,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        return self.tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True)


def agent_prompt(*, role: str, target_task: str, source: str, text: str) -> str:
    role_guidance = {
        "extractor": "Extract direct question/answer pairs that preserve concrete facts.",
        "normalizer": "Rewrite useful content into clean, natural user requests with concise assistant answers.",
        "coverage": "Create examples that cover definitions, procedures, constraints, and edge cases.",
        "safety": "Create only examples that are safe to train on; omit or generalize private data.",
        "format": "Create consistently formatted instruction/response pairs with no markdown clutter.",
        "critic": "Create only the highest-value examples and avoid duplicates or vague summaries.",
    }.get(role, "Create high-quality instruction/response training examples.")
    return f"""
Target model behavior: {target_task or "Answer using the uploaded files."}
Worker role: {role}
Worker instruction: {role_guidance}
Source file: {source}

Return a JSON array with 1 to 4 objects. Each object must have:
- "instruction": a user question or request
- "response": the correct assistant answer, grounded only in the source text

Do not invent facts. Do not include commentary outside JSON.

Source text:
\"\"\"
{text[:2200]}
\"\"\"
""".strip()


def parse_agent_json(raw: str) -> list[dict[str, str]]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, list):
        return []
    rows = []
    for item in data:
        if isinstance(item, dict):
            rows.append({
                "instruction": str(item.get("instruction", "")),
                "response": str(item.get("response", "")),
            })
    return rows


def clean_cell(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows))


def quality_for(example_count: int, rejected_count: int, pii_count: int) -> int:
    score = 70
    if example_count >= 20:
        score += 20
    elif example_count >= 5:
        score += 10
    score -= min(20, rejected_count * 2)
    score -= min(15, pii_count * 3)
    return max(0, min(100, score))
