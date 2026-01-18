import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size, padding_idx=0, eps_ls=0.1):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - eps_ls
        self.eps_ls = eps_ls
        self.vocab_size = vocab_size
        self.true_dist = None

    def forward(self, x, target):
        true_dist = x.clone()
        true_dist.fill_(self.eps_ls / (self.vocab_size - 2))
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        mask = (target == self.padding_idx)
        if mask.dim() > 1:
            mask = mask.unsqueeze(1).expand_as(true_dist)
        true_dist.masked_fill_(mask, 0)
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach())
