from train.optimizer import make_optimizer
from train.label_smoothing import LabelSmoothingLoss
from train.loss import SimpleLossCompute


def train_baseline(model, dataloader, vocab_size, epochs=10):
    optimizer, scheduler = make_optimizer(model, d_model=256, warmup=4000)
    criterion = LabelSmoothingLoss(vocab_size, eps_ls=0.1)
    loss_compute = SimpleLossCompute(model.generator, criterion, optimizer, scheduler)
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            out = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
            out = model.generator(out)
            loss = criterion(out.contiguous().view(-1, out.size(-1)), batch.tgt_y.contiguous().view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
    return model
