from torch.utils.data import DataLoader

from data.bucket import bucket_by_length
from data.collate import collate_fn


def make_dataloader(dataset, vocab_src, vocab_tgt, batch_size=32, shuffle=True):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, vocab_src, vocab_tgt),
    )
