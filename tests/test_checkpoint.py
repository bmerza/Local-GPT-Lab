import torch

from gpt_project.checkpoint import load_checkpoint, save_checkpoint
from gpt_project.model import GPT, GPTConfig


def test_checkpoint_roundtrip_and_resume_state(tmp_path):
    model = GPT(GPTConfig(vocab_size=16, block_size=8, n_layer=1, n_head=2, n_embd=8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 16, (2, 8))
    _, loss = model(x, x)
    loss.backward()
    optimizer.step()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, step=12, extra={"tag": "test"})
    loaded, payload = load_checkpoint(path)
    assert payload["step"] == 12 and payload["extra"]["tag"] == "test"
    for expected, actual in zip(model.parameters(), loaded.parameters()):
        torch.testing.assert_close(expected, actual)
    resumed_optimizer = torch.optim.AdamW(loaded.parameters(), lr=1e-3)
    resumed_optimizer.load_state_dict(payload["optimizer"])
    assert resumed_optimizer.state_dict()["state"]
