"""Command line interface for checks, data prep, training, evaluation, and generation."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .data import fetch_wikipedia, fetch_wikipedia_corpus, prepare_dataset
from .model import GPT, config_for_size, count_parameters
from .tokenizer import ByteTokenizer
from .train import choose_device, estimate_loss, train
from .data import TokenDataset


def environment_check() -> dict[str, object]:
    return {
        "python": platform.python_version(), "pytorch": torch.__version__,
        "platform": platform.platform(), "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(), "device": str(choose_device()),
        "pretrained_assets": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpt-project")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env-check", help="check Python, PyTorch, and local accelerators")
    build = sub.add_parser("build-model", help="construct model and report its parameter count")
    build.add_argument("--size", choices=["tiny", "small", "gpt50m"], default="tiny")
    fetch = sub.add_parser("fetch-wikipedia", help="download an article summary as JSONL")
    fetch.add_argument("title")
    fetch.add_argument("--output", default="data/raw/wikipedia.jsonl")
    fetch_corpus = sub.add_parser("fetch-wikipedia-corpus", help="download multiple article summaries to JSONL")
    fetch_corpus.add_argument("titles", nargs="+", help="at least two exact Wikipedia article titles")
    fetch_corpus.add_argument("--output", default="data/raw/wikipedia-corpus.jsonl")
    prep = sub.add_parser("prepare-data", help="normalize, split by document, and tokenize text")
    prep.add_argument("input")
    prep.add_argument("--output-dir", default="data/processed")
    prep.add_argument("--validation-fraction", type=float, default=0.1)
    prep.add_argument("--seed", type=int, default=1337)
    fit = sub.add_parser("train", help="train from scratch or resume from a local checkpoint")
    fit.add_argument("--data-dir", default="data/processed")
    fit.add_argument("--output-dir", default="artifacts")
    fit.add_argument("--size", choices=["tiny", "small", "gpt50m"], default="tiny")
    fit.add_argument("--steps", type=int, default=1000)
    fit.add_argument("--batch-size", type=int, default=16)
    fit.add_argument("--learning-rate", type=float, default=3e-4)
    fit.add_argument("--eval-interval", type=int, default=100)
    fit.add_argument("--eval-batches", type=int, default=10)
    fit.add_argument("--device", default="auto")
    fit.add_argument("--seed", type=int, default=1337)
    fit.add_argument("--resume")
    fit.add_argument("--log-dir", default="runs/gpt")
    ev = sub.add_parser("validate", help="estimate validation loss from a checkpoint")
    ev.add_argument("--checkpoint", default="artifacts/latest.pt")
    ev.add_argument("--data-dir", default="data/processed")
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--batches", type=int, default=20)
    ev.add_argument("--device", default="auto")
    gen = sub.add_parser("generate", help="generate text from a local checkpoint")
    gen.add_argument("--checkpoint", default="artifacts/latest.pt")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--tokens", type=int, default=100)
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--top-k", type=int)
    gen.add_argument("--device", default="auto")
    test = sub.add_parser("test", help="run automated tests with readable grouped results")
    test.add_argument("--group", choices=["all", "model", "data", "training"], default="all")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "env-check":
        print(json.dumps(environment_check(), indent=2))
    elif args.command == "build-model":
        model = GPT(config_for_size(args.size))
        print(json.dumps({"size": args.size, "parameters": count_parameters(model), "config": model.config.__dict__}, indent=2))
    elif args.command == "fetch-wikipedia":
        print(fetch_wikipedia(args.title, args.output))
    elif args.command == "fetch-wikipedia-corpus":
        print(fetch_wikipedia_corpus(args.titles, args.output))
    elif args.command == "prepare-data":
        print(json.dumps(prepare_dataset(args.input, args.output_dir, args.validation_fraction, args.seed), indent=2))
    elif args.command == "train":
        print(json.dumps(train(args.data_dir, args.output_dir, args.size, args.steps, args.batch_size,
                               args.learning_rate, args.eval_interval, args.eval_batches, args.device,
                               args.seed, args.resume, args.log_dir), indent=2))
    elif args.command == "validate":
        device = choose_device(args.device)
        model, payload = load_checkpoint(args.checkpoint, device=device, restore_rng=False)
        dataset = TokenDataset(Path(args.data_dir) / "val.bin", model.config.block_size)
        loss = estimate_loss(model, dataset, args.batch_size, args.batches, device)
        print(json.dumps({"checkpoint_step": payload["step"], "validation_loss": loss, "device": str(device)}, indent=2))
    elif args.command == "generate":
        device = choose_device(args.device)
        model, _ = load_checkpoint(args.checkpoint, device=device, restore_rng=False)
        tokenizer = ByteTokenizer()
        prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
        result = model.generate(prompt, args.tokens, args.temperature, args.top_k)[0].tolist()
        print(tokenizer.decode(result))
    elif args.command == "test":
        import subprocess
        target = {"all": [], "model": ["tests/test_model.py"], "data": ["tests/test_data.py"],
                  "training": ["tests/test_training.py"]}[args.group]
        raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", *target]))


if __name__ == "__main__":
    main()
