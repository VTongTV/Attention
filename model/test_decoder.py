import copy

import torch

from model.decoder import DecoderLayer, Decoder
from model.multi_head_attention import MultiHeadAttention
from model.ffn import PositionWiseFFN


def make_decoder_layer(d_model=512, h=8, d_ff=2048, dropout=0.1):
    self_attn = MultiHeadAttention(h, d_model, dropout)
    src_attn = MultiHeadAttention(h, d_model, dropout)
    ff = PositionWiseFFN(d_model, d_ff, dropout)
    return DecoderLayer(d_model, self_attn, src_attn, ff, dropout)


def test_decoder_layer_shape():
    layer = make_decoder_layer()
    x = torch.randn(2, 10, 512)
    memory = torch.randn(2, 10, 512)
    src_mask = torch.ones(1, 1, 10).bool()
    tgt_mask = torch.tril(torch.ones(1, 1, 10, 10)).bool()
    out = layer(x, memory, src_mask, tgt_mask)
    assert out.shape == (2, 10, 512)


def test_decoder_causal_mask():
    layer = make_decoder_layer()
    x = torch.randn(1, 4, 512)
    memory = torch.randn(1, 4, 512)
    src_mask = torch.ones(1, 1, 4).bool()
    tgt_mask = torch.tril(torch.ones(1, 1, 4, 4)).bool()
    out = layer(x, memory, src_mask, tgt_mask)
    assert out.shape == (1, 4, 512)


def test_decoder_cross_attention():
    layer = make_decoder_layer()
    x = torch.randn(1, 5, 512)
    memory = torch.randn(1, 10, 512)
    src_mask = torch.ones(1, 1, 10).bool()
    tgt_mask = torch.tril(torch.ones(1, 1, 5, 5)).bool()
    out = layer(x, memory, src_mask, tgt_mask)
    assert out.shape == (1, 5, 512)


def test_decoder_stack():
    layer = make_decoder_layer()
    decoder = Decoder(layer, N=6)
    x = torch.randn(2, 10, 512)
    memory = torch.randn(2, 10, 512)
    src_mask = torch.ones(1, 1, 10).bool()
    tgt_mask = torch.tril(torch.ones(1, 1, 10, 10)).bool()
    out = decoder(x, memory, src_mask, tgt_mask)
    assert out.shape == (2, 10, 512)


def test_decoder_stack_causal():
    layer = make_decoder_layer()
    decoder = Decoder(layer, N=2)
    x = torch.randn(1, 5, 512)
    memory = torch.randn(1, 5, 512)
    src_mask = torch.ones(1, 1, 5).bool()
    tgt_mask = torch.tril(torch.ones(1, 1, 5, 5)).bool()
    out = decoder(x, memory, src_mask, tgt_mask)
    assert out.shape == (1, 5, 512)
