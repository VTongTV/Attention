import torch

from data.batch import Batch
from data.tokens import PAD


def train_step(model, batch, loss_compute):
    model.train()
    out = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
    loss = loss_compute(out, batch.tgt_y, batch.ntokens)
    return loss
