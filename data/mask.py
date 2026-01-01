import torch

from data.tokens import PAD


def subsequent_mask(size):
    attn_shape = (1, size, size)
    mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return mask == 0


def make_src_mask(src):
    return (src != PAD).unsqueeze(-2)


def make_tgt_mask(tgt):
    pad_mask = (tgt != PAD).unsqueeze(-2)
    causal = subsequent_mask(tgt.size(-1))
    return pad_mask & causal
