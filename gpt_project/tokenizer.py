"""Deterministic UTF-8 byte tokenizer; no downloaded vocabulary or pretrained assets."""

from __future__ import annotations


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(int(token) for token in ids).decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        # Fixed algorithm needs no learned files; write an inspectable metadata file.
        import json
        from pathlib import Path

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"type": "utf8-byte", "vocab_size": 256}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "ByteTokenizer":
        import json
        from pathlib import Path

        metadata = json.loads(Path(path).read_text(encoding="utf-8"))
        if metadata != {"type": "utf8-byte", "vocab_size": 256}:
            raise ValueError("unsupported tokenizer metadata")
        return cls()
