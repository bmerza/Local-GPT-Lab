import torch

from gpt_project.model import GPT, GPTConfig, config_for_size, count_parameters


def test_forward_shapes_and_loss():
    model = GPT(GPTConfig(vocab_size=32, block_size=12, n_layer=2, n_head=2, n_embd=16))
    x = torch.randint(0, 32, (3, 12))
    logits, loss = model(x, x)
    assert logits.shape == (3, 12, 32)
    assert loss is not None and torch.isfinite(loss)


def test_causal_mask_blocks_future_tokens():
    torch.manual_seed(7)
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=2, n_head=2, n_embd=16)).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    changed_future = torch.tensor([[1, 2, 9, 8]])
    logits_a, _ = model(first)
    logits_b, _ = model(changed_future)
    torch.testing.assert_close(logits_a[:, :2], logits_b[:, :2], rtol=0, atol=1e-6)
    assert model.blocks[0].attn.causal_mask.tolist() == [
        [True, False, False, False, False, False, False, False],
        [True, True, False, False, False, False, False, False],
        [True, True, True, False, False, False, False, False],
        [True, True, True, True, False, False, False, False],
        [True, True, True, True, True, False, False, False],
        [True, True, True, True, True, True, False, False],
        [True, True, True, True, True, True, True, False],
        [True, True, True, True, True, True, True, True],
    ]


def test_tiny_overfit():
    torch.manual_seed(1)
    model = GPT(GPTConfig(vocab_size=8, block_size=8, n_layer=1, n_head=1, n_embd=16))
    sample = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 1]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    with torch.no_grad():
        initial = model(sample, sample)[1].item()
    for _ in range(80):
        _, loss = model(sample, sample)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = model(sample, sample)[1].item()
    assert final < initial * 0.2, (initial, final)


def test_gpt50m_config_is_about_50_million_parameters():
    model = GPT(config_for_size("gpt50m"))
    params = count_parameters(model)
    assert 49_000_000 <= params <= 52_000_000


def test_small_model_preset_is_compact():
    model = GPT(config_for_size("small"))
    assert count_parameters(model) < 1_000_000
    assert model.config.n_layer == 4
