"""Sanity tests: if any of these fail, no experiment result can be trusted."""
import math

import pytest
import torch

from llm.config import ModelConfig, load_config
from llm.data import CharTokenizer
from llm.model import GPT
from llm.train import lr_at

V = 65


def tiny(**kw) -> GPT:
    cfg = ModelConfig(vocab_size=V, block_size=32, n_layer=2, n_head=2, n_embd=32, **kw)
    torch.manual_seed(0)
    return GPT(cfg)


def test_config_loads_and_overrides():
    cfg = load_config("configs/smoke.yaml", ["model.n_layer=6", "train.lr=3e-4", "run.name=x"])
    assert cfg.model.n_layer == 6 and cfg.train.lr == 3e-4 and cfg.run.name == "x"
    assert cfg.model.n_embd == 128  # untouched values come from the file


def test_unknown_config_key_is_rejected():
    with pytest.raises(KeyError):
        load_config("configs/smoke.yaml", ["model.n_layers=6"])  # typo must not pass silently


def test_config_values_get_their_declared_types():
    # YAML would read "3e-4" as a string; the config must turn it into a float
    cfg = load_config(None, ["train.lr=3e-4", "train.max_iters=10.0"])
    assert isinstance(cfg.train.lr, float) and isinstance(cfg.train.max_iters, int)
    with pytest.raises(TypeError):
        load_config(None, ["model.bias=maybe"])


def test_tokenizer_round_trip():
    tok = CharTokenizer(sorted(set("hello world")))
    assert tok.decode(tok.encode("hello world")) == "hello world"


def test_forward_shapes():
    model = tiny()
    x = torch.randint(0, V, (3, 16))
    logits, loss = model(x, x)
    assert logits.shape == (3, 16, V) and loss.ndim == 0


def test_initial_loss_is_ln_vocab():
    """An untrained model should be ~uniform over the vocabulary: loss ≈ ln(V)."""
    model = tiny()
    x = torch.randint(0, V, (8, 32))
    y = torch.randint(0, V, (8, 32))
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(V)) < 0.1


def test_causal_mask():
    """Changing a future token must not change earlier predictions."""
    model = tiny().eval()
    x = torch.randint(0, V, (1, 16))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % V
    a, _ = model(x)
    b, _ = model(x2)
    assert torch.allclose(a[0, :-1], b[0, :-1], atol=1e-5)


def test_can_overfit_one_batch():
    model = tiny()
    x = torch.randint(0, V, (4, 32))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_tied_embeddings_share_weights():
    model = tiny(tie_embeddings=True)
    assert model.lm_head.weight is model.tok_emb.weight
    assert model.num_params() < tiny().num_params()


def test_lr_schedule():
    cfg = load_config("configs/smoke.yaml").train
    assert lr_at(0, cfg) == pytest.approx(cfg.lr / cfg.warmup_iters)
    assert lr_at(cfg.warmup_iters - 1, cfg) == pytest.approx(cfg.lr)
    assert lr_at(cfg.max_iters, cfg) == pytest.approx(cfg.min_lr)
