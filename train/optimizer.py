import torch

from train.scheduler import make_scheduler
from train.loss import SimpleLossCompute
from train.label_smoothing import LabelSmoothingLoss


def make_optimizer(model, d_model=512, warmup=4000, beta1=0.9, beta2=0.98, eps=1e-9):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0, betas=(beta1, beta2), eps=eps
    )
    scheduler = make_scheduler(optimizer, d_model, warmup)
    return optimizer, scheduler
