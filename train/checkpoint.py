import os
import torch
import copy


def save_checkpoint(model, optimizer, scheduler, epoch, step, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "step": step,
        },
        path,
    )


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt["epoch"], ckpt["step"]


def average_checkpoints(model, paths):
    avg = copy.deepcopy(model.state_dict())
    for key in avg:
        avg[key] = avg[key] * 0
    for path in paths:
        state = torch.load(path, weights_only=False)["model_state_dict"]
        for key in avg:
            avg[key] += state[key]
    for key in avg:
        avg[key] = avg[key] / len(paths)
    model.load_state_dict(avg)
    return model
