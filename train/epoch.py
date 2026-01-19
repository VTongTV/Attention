from train.step import train_step


def train_epoch(model, dataloader, loss_compute):
    total_loss = 0
    for i, batch in enumerate(dataloader):
        loss = train_step(model, batch, loss_compute)
        total_loss += loss
    return total_loss / (i + 1)
