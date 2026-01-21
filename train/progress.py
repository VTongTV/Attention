from tqdm import tqdm


def progress_bar(dataloader, epoch, loss=None):
    desc = f"Epoch {epoch}"
    if loss is not None:
        desc += f" | loss: {loss:.4f}"
    return tqdm(dataloader, desc=desc)
