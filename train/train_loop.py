from tqdm import tqdm

from train.step import train_step
from train.validate import validate_epoch
from train.checkpoint import save_checkpoint
from train.state import TrainingState


def run_train_loop(
    model,
    train_dataloader,
    val_dataloader,
    loss_compute,
    val_criterion,
    optimizer,
    scheduler,
    epochs,
    save_dir="checkpoints",
):
    state = TrainingState()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(train_dataloader, desc=f"Epoch {epoch + 1}"):
            loss = train_step(model, batch, loss_compute)
            total_loss += loss
            state.step += 1
        state.epoch = epoch + 1
        val_loss = validate_epoch(model, val_dataloader, val_criterion)
        if val_loss < state.best_loss:
            state.best_loss = val_loss
            save_checkpoint(
                model, optimizer, scheduler, state.epoch, state.step,
                f"{save_dir}/best.pt",
            )
        save_checkpoint(
            model, optimizer, scheduler, state.epoch, state.step,
            f"{save_dir}/epoch_{epoch + 1}.pt",
        )
    return state
