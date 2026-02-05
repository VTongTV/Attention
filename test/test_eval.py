import torch

from model.transformer import make_model
from eval.greedy import greedy_decode


def test_eval_pipeline():
    model = make_model(100, 100, N=1, d_model=64, h=2, d_ff=128)
    model.eval()
    src = torch.randint(1, 100, (1, 5))
    src_mask = torch.ones(1, 1, 5).bool()
    out = greedy_decode(model, src, src_mask, max_len=10)
    assert out.shape[0] == 1
    assert out.shape[1] >= 1
