"""Atomic checkpoint save/load, including optimizer and RNG state for resume."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from .model import GPT, GPTConfig


def save_checkpoint(path: str | Path, model: GPT, optimizer: torch.optim.Optimizer, step: int, extra: dict | None = None) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": int(step),
        "config": model.config.__dict__, "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "extra": extra or {},
    }
    if torch.backends.mps.is_available():
        payload["mps_rng"] = torch.mps.get_rng_state()
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu", restore_rng: bool = True) -> tuple[GPT, dict]:
    # We load only our own local checkpoints; weights_only=False is needed for RNG tuples.
    payload = torch.load(path, map_location=device, weights_only=False)
    config = GPTConfig(**payload["config"])
    model = GPT(config).to(device)
    model.load_state_dict(payload["model"])
    if restore_rng:
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"].cpu())
        if "mps_rng" in payload and torch.backends.mps.is_available():
            torch.mps.set_rng_state(torch.as_tensor(payload["mps_rng"], dtype=torch.uint8, device="cpu"))
    return model, payload
