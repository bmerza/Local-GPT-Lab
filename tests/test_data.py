import json

import pytest
import torch

from gpt_project.data import TokenDataset, normalize_wikipedia_markup, prepare_dataset, split_documents
from gpt_project.tokenizer import ByteTokenizer


def test_tokenizer_roundtrip_unicode():
    tokenizer = ByteTokenizer()
    text = "Bună ziua — GPT!"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert len(tokenizer.encode(text)) > len(text)


def test_wikipedia_preprocessing():
    text = "== Heading ==\nA [[linked|link]] and ''italic'' text.\n{{citation}}"
    cleaned = normalize_wikipedia_markup(text)
    assert "Heading" in cleaned and "link" in cleaned and "italic" in cleaned
    assert "{{" not in cleaned and "[[" not in cleaned


def test_document_split_has_no_overlap():
    docs = [f"unique-document-{i}" for i in range(20)]
    train, val = split_documents(docs, 0.2, seed=9)
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == set(docs)
    assert len(val) == 4
    with pytest.raises(ValueError):
        split_documents(["only one"], 0.1)


def test_dataset_prepare_and_batch(tmp_path):
    source = tmp_path / "docs.jsonl"
    source.write_text("".join(json.dumps({"text": (f"Document {i}. " * 20)}) + "\n" for i in range(4)))
    report = prepare_dataset(source, tmp_path / "out", validation_fraction=0.25)
    assert report["train_documents"] == 3
    assert report["validation_documents"] == 1
    dataset = TokenDataset(tmp_path / "out" / "train.bin", block_size=8)
    x, y = dataset.get_batch(2)
    assert x.shape == y.shape == (2, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
