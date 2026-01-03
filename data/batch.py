import torch

from data.mask import make_src_mask, make_tgt_mask


class Batch:
    def __init__(self, src, tgt=None, pad=0):
        self.src = src
        self.src_mask = make_src_mask(src)
        if tgt is not None:
            self.tgt = tgt[:, :-1]
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = make_tgt_mask(self.tgt)
            self.ntokens = (self.tgt_y != pad).sum()
