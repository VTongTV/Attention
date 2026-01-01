import torch

from data.tokens import PAD


def make_src_mask(src):
    return (src != PAD).unsqueeze(-2)
