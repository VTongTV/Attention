import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def noam_lr(d_model, warmup=4000):
    def lr_lambda(step):
        step = max(step, 1)
        return d_model ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))

    return lr_lambda


def make_scheduler(optimizer, d_model, warmup=4000):
    lr_lambda = noam_lr(d_model, warmup)
    return LambdaLR(optimizer, lr_lambda)
