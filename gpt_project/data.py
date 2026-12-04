"""Text preparation, document-level splitting, and next-token batches."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .tokenizer import ByteTokenizer


def normalize_wikipedia_markup(text: str) -> str:
    """Conservative, dependency-free plain-text normalization for extracted article text."""
    text = re.sub(r"\[\[(?:File|Image):[^\]]+\]\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[([^\]|]+\|)?([^\]]+)\]\]", lambda m: m.group(2), text)
    text = re.sub(r"\[(?:https?://\S+\s+)?([^\]]+)\]", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def fetch_wikipedia(title: str, output: str | Path, timeout: int = 30) -> Path:
    """Fetch one public Wikipedia article via REST API and save readable extract as JSONL."""
    import requests

    response = requests.get(
        "https://en.wikipedia.org/api/rest_v1/page/summary/" + requests.utils.quote(title.replace(" ", "_"), safe=""),
        headers={"User-Agent": "from-scratch-gpt/0.1 (educational dataset preparation)"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    text = normalize_wikipedia_markup(payload.get("extract", ""))
    if not text:
        raise ValueError(f"Wikipedia returned no article text for {title!r}")
    record = {"title": payload.get("title", title), "text": text, "source": payload.get("content_urls", {}).get("desktop", {}).get("page")}
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def read_documents(path: str | Path) -> list[str]:
    """Read plain text or JSONL records containing a `text` field."""
    source = Path(path)
    if source.suffix.lower() in {".jsonl", ".ndjson"}:
        docs = []
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("text"), str):
                raise ValueError(f"JSONL line {line_number} has no string 'text' field")
            normalized = normalize_wikipedia_markup(record["text"])
            if record.get("title"):
                normalized = f"{record['title']}\n\n{normalized}"
            docs.append(normalized)
        return [doc for doc in docs if doc]
    text = source.read_text(encoding="utf-8")
    chunks = [normalize_wikipedia_markup(x) for x in re.split(r"\n\s*\n", text)]
    return [chunk for chunk in chunks if chunk]


def fetch_wikipedia_corpus(titles: Iterable[str], output: str | Path, timeout: int = 30) -> Path:
    """Fetch multiple articles into a single JSONL corpus suitable for leakage-safe splitting."""
    import requests

    records = []
    for title in titles:
        response = requests.get(
            "https://en.wikipedia.org/api/rest_v1/page/summary/" + requests.utils.quote(title.replace(" ", "_"), safe=""),
            headers={"User-Agent": "from-scratch-gpt/0.1 (educational dataset preparation)"}, timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        text = normalize_wikipedia_markup(payload.get("extract", ""))
        if not text:
            raise ValueError(f"Wikipedia returned no article text for {title!r}")
        records.append({"title": payload.get("title", title), "text": text,
                        "source": payload.get("content_urls", {}).get("desktop", {}).get("page")})
    if len(records) < 2:
        raise ValueError("at least two Wikipedia titles are required for a leakage-safe split")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    return target


def split_documents(
    documents: Iterable[str], validation_fraction: float = 0.1, seed: int = 1337
) -> tuple[list[str], list[str]]:
    """Split whole documents before tokenization to avoid cross-split document leakage."""
    docs = list(documents)
    if len(docs) < 2:
        raise ValueError("at least two documents are required for a leakage-safe split")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    indices = list(range(len(docs)))
    random.Random(seed).shuffle(indices)
    n_val = min(len(docs) - 1, max(1, round(len(docs) * validation_fraction)))
    val_indices = set(indices[:n_val])
    train = [doc for i, doc in enumerate(docs) if i not in val_indices]
    valid = [doc for i, doc in enumerate(docs) if i in val_indices]
    if set(map(hashlib.sha256, (x.encode() for x in train))) & set(map(hashlib.sha256, (x.encode() for x in valid))):
        raise RuntimeError("identical documents leaked between splits")
    return train, valid


def prepare_dataset(input_path: str | Path, output_dir: str | Path, validation_fraction: float = 0.1, seed: int = 1337) -> dict[str, object]:
    documents = read_documents(input_path)
    train_docs, val_docs = split_documents(documents, validation_fraction, seed)
    tokenizer = ByteTokenizer()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, docs in (("train", train_docs), ("val", val_docs)):
        encoded = [tokenizer.encode(doc) for doc in docs]
        token_ids = np.asarray([token for document in encoded for token in document], dtype=np.uint16)
        if len(token_ids) < 2:
            raise ValueError(f"{name} split contains fewer than two tokens")
        token_ids.tofile(destination / f"{name}.bin")
        (destination / f"{name}.jsonl").write_text("".join(json.dumps({"text": d}, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    tokenizer.save(str(destination / "tokenizer.json"))
    report = {
        "documents": len(documents), "train_documents": len(train_docs), "validation_documents": len(val_docs),
        "train_tokens": int((destination / "train.bin").stat().st_size // 2),
        "validation_tokens": int((destination / "val.bin").stat().st_size // 2),
        "tokenizer": "utf8-byte", "seed": seed,
        "document_split_sha256": {
            "train": sorted(hashlib.sha256(x.encode()).hexdigest() for x in train_docs),
            "validation": sorted(hashlib.sha256(x.encode()).hexdigest() for x in val_docs),
        },
    }
    (destination / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


class TokenDataset:
    def __init__(self, path: str | Path, block_size: int) -> None:
        self.path = Path(path)
        if block_size < 1:
            raise ValueError("block_size must be positive")
        if self.path.stat().st_size % 2:
            raise ValueError("uint16 token file has invalid odd byte size")
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        if len(self.tokens) <= block_size:
            raise ValueError(f"need more than {block_size} tokens, found {len(self.tokens)}")

    def get_batch(self, batch_size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        starts = torch.randint(len(self.tokens) - self.block_size, (batch_size,)).tolist()
        x = np.stack([self.tokens[i : i + self.block_size].astype(np.int64) for i in starts])
        y = np.stack([self.tokens[i + 1 : i + self.block_size + 1].astype(np.int64) for i in starts])
        return torch.as_tensor(x, dtype=torch.long, device=device), torch.as_tensor(y, dtype=torch.long, device=device)
