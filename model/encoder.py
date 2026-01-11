import copy

import torch.nn as nn

from model.add_norm import AddNorm
from model.multi_head_attention import MultiHeadAttention
from model.ffn import PositionWiseFFN


class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList(
            [AddNorm(size, dropout) for _ in range(2)]
        )
        self.size = size

    def forward(self, x, mask):
        x = self.sublayer[0](x, self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward(x))


class Encoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
