"""Training and validation loops; intentionally simple and deterministic-friendly."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .data import TokenDataset
from .model import GPT, GPTConfig, config_for_size


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable in this PyTorch installation")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return device
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def estimate_loss(model: GPT, dataset: TokenDataset, batch_size: int, batches: int, device: torch.device) -> float:
    if batches < 1:
        raise ValueError("batches must be positive")
    was_training = model.training
    model.eval()
    losses = []
    try:
        for _ in range(batches):
            x, y = dataset.get_batch(batch_size, device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


def train(
    data_dir: str | Path, output_dir: str | Path, size: str = "tiny", max_steps: int = 1000,
    batch_size: int = 16, learning_rate: float = 3e-4, eval_interval: int = 100,
    eval_batches: int = 10, device_name: str = "auto", seed: int = 1337,
    resume: str | None = None, log_dir: str | None = None,
) -> dict[str, float | int | str]:
    if max_steps < 1 or batch_size < 1 or eval_interval < 1:
        raise ValueError("max_steps, batch_size, and eval_interval must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(device_name)
    data_path = Path(data_dir)
    train_data = TokenDataset(data_path / "train.bin", config_for_size(size).block_size)
    val_data = TokenDataset(data_path / "val.bin", config_for_size(size).block_size)
    if resume:
        model, checkpoint = load_checkpoint(resume, device=device)
        if checkpoint["config"] != config_for_size(size).__dict__:
            raise ValueError("resume checkpoint configuration differs from requested model size")
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
    else:
        model = GPT(config_for_size(size)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        start_step = 0
    writer = None
    if log_dir:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=log_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    final_train_loss = math.nan
    final_val_loss = math.nan
    run_started = time.perf_counter()
    recent_step_times: list[float] = []
    steps_done = 0
    total_steps = start_step + max_steps
    try:
        for step in range(start_step, start_step + max_steps):
            if step == start_step or (step + 1) % eval_interval == 0 or step == start_step + max_steps - 1:
                final_train_loss = estimate_loss(model, train_data, batch_size, eval_batches, device)
                final_val_loss = estimate_loss(model, val_data, batch_size, eval_batches, device)
                elapsed = time.perf_counter() - run_started
                mean_step = (sum(recent_step_times) / len(recent_step_times)) if recent_step_times else None
                remaining = max(0, total_steps - step) * mean_step if mean_step is not None else None
                if writer:
                    writer.add_scalar("loss/train", final_train_loss, step)
                    writer.add_scalar("loss/validation", final_val_loss, step)
                    writer.add_scalar("time/elapsed_seconds", elapsed, step)
                    if mean_step is not None:
                        writer.add_scalar("time/seconds_per_step", mean_step, step)
                save_checkpoint(output / "latest.pt", model, optimizer, step, {"size": size, "device": str(device)})
                if mean_step is not None:
                    progress_line = (f"[step {step} / {total_steps}] train_loss={final_train_loss:.6f} "
                                     f"val_loss={final_val_loss:.6f} elapsed={elapsed:.1f}s "
                                     f"step_time={mean_step:.3f}s remaining={remaining:.1f}s")
                else:
                    progress_line = (f"[step {step} / {total_steps}] train_loss={final_train_loss:.6f} "
                                     f"val_loss={final_val_loss:.6f} elapsed={elapsed:.1f}s "
                                     "step_time=warming-up remaining=estimating")
                print(progress_line, flush=True)
            step_started = time.perf_counter()
            x, y = train_data.get_batch(batch_size, device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if device.type == "mps":
                # MPS dispatch is asynchronous; synchronize to report real step latency.
                torch.mps.synchronize()
            step_seconds = time.perf_counter() - step_started
            recent_step_times.append(step_seconds)
            if len(recent_step_times) > 50:
                recent_step_times.pop(0)
            if writer:
                writer.add_scalar("loss/train_step", float(loss.item()), step)
                writer.add_scalar("time/step_seconds", step_seconds, step)
            steps_done = step - start_step + 1
            if (step + 1) % eval_interval == 0 or step == start_step + max_steps - 1:
                print(f"[step {step + 1} / {total_steps}] train_step_loss={float(loss.item()):.6f} "
                      f"step_time={step_seconds:.3f}s elapsed={time.perf_counter() - run_started:.1f}s", flush=True)
    finally:
        if writer:
            writer.close()
    save_checkpoint(output / "latest.pt", model, optimizer, start_step + max_steps, {"size": size, "device": str(device)})
    elapsed = time.perf_counter() - run_started
    return {"step": start_step + max_steps, "train_loss": final_train_loss, "validation_loss": final_val_loss,
            "device": str(device), "elapsed_seconds": elapsed,
            "steps_per_second": (steps_done / elapsed) if elapsed > 0 else 0.0}
