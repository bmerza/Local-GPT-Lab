import json

import torch

from gpt_project.checkpoint import load_checkpoint
from gpt_project.data import prepare_dataset
from gpt_project.train import train


def test_train_resume_validation_generation_and_tensorboard(tmp_path):
    source = tmp_path / "tiny.jsonl"
    source.write_text("".join(json.dumps({"text": (f"document number {i}; " * 30)}) + "\n" for i in range(4)))
    data_dir = tmp_path / "data"
    prepare_dataset(source, data_dir, validation_fraction=0.25, seed=17)
    first = train(data_dir, tmp_path / "artifacts", size="tiny", max_steps=2, batch_size=2,
                  eval_interval=1, eval_batches=1, device_name="cpu", seed=11, log_dir=str(tmp_path / "runs"))
    assert first["step"] == 2
    path = tmp_path / "artifacts" / "latest.pt"
    model, saved = load_checkpoint(path, restore_rng=False)
    assert saved["step"] == 2
    prompt = torch.tensor([[65, 66]], dtype=torch.long)
    assert model.generate(prompt, 2).shape == (1, 4)
    second = train(data_dir, tmp_path / "artifacts", size="tiny", max_steps=1, batch_size=2,
                   eval_interval=1, eval_batches=1, device_name="cpu", resume=str(path), log_dir=str(tmp_path / "runs2"))
    assert second["step"] == 3
    assert list((tmp_path / "runs").iterdir())
    assert list((tmp_path / "runs2").iterdir())
