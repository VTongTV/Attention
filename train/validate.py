import torch

from train.loss import per_token_loss


def validate_step(model, batch, criterion):
    model.eval()
    with torch.no_grad():
        out = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        out = model.generator(out)
        loss = criterion(
            out.contiguous().view(-1, out.size(-1)),
            batch.tgt_y.contiguous().view(-1),
        )
    return loss.item()


def validate_epoch(model, dataloader, criterion):
    total_loss = 0
    ntokens = 0
    for batch in dataloader:
        loss = validate_step(model, batch, criterion)
        total_loss += loss
        ntokens += batch.ntokens.item()
    return per_token_loss(total_loss, ntokens)
