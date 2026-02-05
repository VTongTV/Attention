import torch

from model.transformer import make_model
from train.optimizer import make_optimizer
from train.label_smoothing import LabelSmoothingLoss
from train.loss import SimpleLossCompute
from data.batch import Batch


def test_training_one_step():
    model = make_model(100, 100, N=1, d_model=64, h=2, d_ff=128)
    optimizer, scheduler = make_optimizer(model, d_model=64, warmup=100)
    criterion = LabelSmoothingLoss(100, padding_idx=0, eps_ls=0.1)
    loss_compute = SimpleLossCompute(model.generator, criterion, optimizer, scheduler)
    src = torch.randint(1, 100, (2, 5))
    tgt = torch.randint(1, 100, (2, 5))
    batch = Batch(src, tgt, pad=0)
    out = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
    loss = loss_compute(out, batch.tgt_y, batch.ntokens)
    assert loss > 0
