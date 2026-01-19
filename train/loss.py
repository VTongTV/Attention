import torch
import torch.nn as nn

from data.tokens import PAD


class SimpleLossCompute:
    def __init__(self, generator, criterion, optimizer=None, scheduler=None):
        self.generator = generator
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler

    def __call__(self, x, y, norm):
        x = self.generator(x)
        loss = self.criterion(
            x.contiguous().view(-1, x.size(-1)),
            y.contiguous().view(-1),
        )
        loss = loss / norm
        if self.optimizer is not None:
            loss.backward()
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad()
        return loss.item() * norm


def per_token_loss(total_loss, ntokens):
    return total_loss / max(ntokens, 1)
