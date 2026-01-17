import copy

import torch
import torch.nn as nn

from model.encoder import Encoder, EncoderLayer
from model.decoder import Decoder, DecoderLayer
from model.multi_head_attention import MultiHeadAttention
from model.ffn import PositionWiseFFN
from model.embedding import TokenEmbedding
from model.positional_encoding import SinusoidalPositionalEncoding
from model.layer_norm import LayerNorm


class Generator(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim=-1)


class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)


def make_model(
    src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1
):
    c = copy.deepcopy
    attn = MultiHeadAttention(h, d_model)
    ff = PositionWiseFFN(d_model, d_ff, dropout)
    position = SinusoidalPositionalEncoding(d_model, dropout=dropout)
    src_emb = TokenEmbedding(src_vocab, d_model)
    tgt_emb = TokenEmbedding(tgt_vocab, d_model)
    src_embed = nn.Sequential(src_emb, c(position))
    tgt_embed = nn.Sequential(tgt_emb, c(position))
    encoder = Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)
    decoder = Decoder(
        DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N
    )
    generator = Generator(d_model, tgt_vocab)
    model = Transformer(encoder, decoder, src_embed, tgt_embed, generator)
    if src_vocab == tgt_vocab:
        model.src_embed[0].lut.weight = model.tgt_embed[0].lut.weight
        model.generator.proj.weight = model.tgt_embed[0].lut.weight
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
