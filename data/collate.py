import torch

from data.pad import pad_batch
from data.tokens import PAD, SOS, EOS


def collate_fn(batch, vocab_src, vocab_tgt):
    src_raw, tgt_raw = zip(*batch)
    src_enc = [vocab_src.encode(s.split()) for s in src_raw]
    tgt_enc = [[SOS] + vocab_tgt.encode(t.split()) + [EOS] for t in tgt_raw]
    src_padded = pad_batch(src_enc)
    tgt_padded = pad_batch(tgt_enc)
    src_tensor = torch.tensor(src_padded, dtype=torch.long)
    tgt_tensor = torch.tensor(tgt_padded, dtype=torch.long)
    return src_tensor, tgt_tensor
