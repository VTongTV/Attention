import math

import torch
import torch.nn.functional as F


def apply_causal_mask(scores, mask):
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    return scores.masked_fill(mask == 0, float("-inf"))


def apply_padding_mask(scores, mask):
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    return scores.masked_fill(mask == 0, float("-inf"))


def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn
