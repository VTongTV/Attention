import torch

from model.transformer import make_model


def test_generator_output():
    model = make_model(100, 100, N=2, d_model=256, h=4, d_ff=1024)
    x = torch.randint(0, 100, (1, 5))
    out = model.generator(torch.randn(1, 5, 256))
    assert out.shape == (1, 5, 100)
    assert (out.exp().sum(-1) - 1).abs().max() < 1e-5


def test_transformer_forward():
    model = make_model(100, 100, N=2, d_model=256, h=4, d_ff=1024)
    src = torch.randint(0, 100, (1, 5))
    tgt = torch.randint(0, 100, (1, 5))
    src_mask = torch.ones(1, 1, 5).bool()
    tgt_mask = torch.tril(torch.ones(1, 1, 5, 5)).bool()
    out = model(src, tgt, src_mask, tgt_mask)
    assert out.shape == (1, 5, 256)


def test_base_model_params():
    from model.utils import count_parameters
    model = make_model(37000, 37000, N=6, d_model=512, d_ff=2048, h=8)
    params = count_parameters(model)
    assert 55_000_000 < params < 75_000_000
