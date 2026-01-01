import torch

from data.tokens import PAD


def pad_sequence(seq, max_len):
    padded = seq + [PAD] * (max_len - len(seq))
    return padded


def pad_batch(batch):
    max_len = max(len(s) for s in batch)
    return [pad_sequence(s, max_len) for s in batch]
