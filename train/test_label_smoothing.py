import torch

from train.label_smoothing import LabelSmoothingLoss


def test_label_smoothing_values():
    loss_fn = LabelSmoothingLoss(vocab_size=10, padding_idx=0, eps_ls=0.1)
    log_probs = torch.randn(1, 10).log_softmax(dim=-1)
    target = torch.tensor([3])
    loss = loss_fn(log_probs, target)
    assert loss.item() > 0


def test_label_smoothing_ignores_pad():
    loss_fn = LabelSmoothingLoss(vocab_size=10, padding_idx=0, eps_ls=0.1)
    log_probs = torch.randn(1, 10).log_softmax(dim=-1)
    target = torch.tensor([0])
    loss = loss_fn(log_probs, target)
    assert loss.item() == 0
