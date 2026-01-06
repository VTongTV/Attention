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


attention_weights = {}


def get_attention_weights(name):
    return attention_weights.get(name, None)


def clear_attention_weights():
    attention_weights.clear()


def scaled_dot_product_attention(query, key, value, mask=None, dropout=None, name=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    if name is not None:
        attention_weights[name] = p_attn.detach()
    return torch.matmul(p_attn, value), p_attn
