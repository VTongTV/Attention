import torch
import torch.nn.functional as F


def greedy_decode(model, src, src_mask, max_len=50, sos_idx=1, eos_idx=2):
    encoder_out = model.encode(src, src_mask)
    ys = torch.ones(1, 1).fill_(sos_idx).type_as(src)
    for _ in range(max_len - 1):
        tgt_mask = torch.tril(torch.ones(1, ys.size(1), ys.size(1))).bool().to(src.device)
        out = model.decode(encoder_out, src_mask, ys, tgt_mask)
        log_prob = model.generator(out[:, -1])
        _, next_word = torch.max(log_prob, dim=-1)
        next_word = next_word.item()
        ys = torch.cat([ys, torch.ones(1, 1).fill_(next_word).type_as(src)], dim=1)
        if next_word == eos_idx:
            break
    return ys
