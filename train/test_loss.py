import torch

from train.loss import SimpleLossCompute
from train.label_smoothing import LabelSmoothingLoss
from model.transformer import make_model


def test_loss_with_pad():
    model = make_model(100, 100, N=1, d_model=64, h=2, d_ff=128)
    criterion = LabelSmoothingLoss(100, padding_idx=0, eps_ls=0.0)
    compute = SimpleLossCompute(model.generator, criterion)
    x = torch.randn(1, 5, 64)
    y = torch.tensor([1, 2, 3, 0, 0])
    loss = compute(x, y, norm=3)
    assert loss > 0
