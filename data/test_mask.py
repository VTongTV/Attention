import torch

from data.mask import make_src_mask, make_tgt_mask, subsequent_mask
from data.tokens import PAD


def test_subsequent_mask():
    m = subsequent_mask(4)
    assert m.shape == (1, 4, 4)
    assert m[0, 0, 0] == True
    assert m[0, 0, 3] == False
    assert m[0, 3, 3] == True


def test_src_mask():
    src = torch.tensor([[1, 2, 3, PAD, PAD]])
    mask = make_src_mask(src)
    assert mask.shape == (1, 1, 5)
    assert mask[0, 0, 0] == True
    assert mask[0, 0, 3] == False


def test_tgt_mask():
    tgt = torch.tensor([[1, 2, PAD]])
    mask = make_tgt_mask(tgt)
    assert mask.shape == (1, 1, 3)
    assert mask[0, 0, 0] == True
    assert mask[0, 0, 2] == False
