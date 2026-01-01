import torch

from data.tokens import PAD


def make_src_mask(src):
    return (src != PAD).unsqueeze(-2)


def make_tgt_mask(tgt):
    pad_mask = (tgt != PAD).unsqueeze(-2)
    causal = subsequent_mask(tgt.size(-1))
    return pad_mask & causal
