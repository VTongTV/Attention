import copy

import torch

from model.encoder import EncoderLayer, Encoder
from model.multi_head_attention import MultiHeadAttention
from model.ffn import PositionWiseFFN


def make_encoder_layer(d_model=512, h=8, d_ff=2048, dropout=0.1):
    attn = MultiHeadAttention(h, d_model, dropout)
    ff = PositionWiseFFN(d_model, d_ff, dropout)
    return EncoderLayer(d_model, attn, ff, dropout)


def test_encoder_layer_shape():
    layer = make_encoder_layer()
    x = torch.randn(2, 10, 512)
    mask = torch.ones(1, 1, 10).bool()
    out = layer(x, mask)
    assert out.shape == (2, 10, 512)


def test_encoder_layer_different_d_model():
    layer = make_encoder_layer(d_model=256, h=4, d_ff=1024)
    x = torch.randn(1, 5, 256)
    mask = torch.ones(1, 1, 5).bool()
    out = layer(x, mask)
    assert out.shape == (1, 5, 256)


def test_encoder_stack():
    layer = make_encoder_layer()
    encoder = Encoder(layer, N=6)
    x = torch.randn(2, 10, 512)
    mask = torch.ones(1, 1, 10).bool()
    out = encoder(x, mask)
    assert out.shape == (2, 10, 512)


def test_encoder_stack_n2():
    layer = make_encoder_layer()
    encoder = Encoder(layer, N=2)
    x = torch.randn(1, 5, 512)
    mask = torch.ones(1, 1, 5).bool()
    out = encoder(x, mask)
    assert out.shape == (1, 5, 512)
