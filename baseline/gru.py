import torch
import torch.nn as nn


class GRUSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embed_size=256, hidden_size=512, num_layers=2):
        super().__init__()
        self.encoder_embed = nn.Embedding(src_vocab, embed_size)
        self.decoder_embed = nn.Embedding(tgt_vocab, embed_size)
        self.encoder = nn.GRU(embed_size, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.GRU(embed_size, hidden_size, num_layers, batch_first=True)
        self.generator = nn.Linear(hidden_size, tgt_vocab)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_out, h = self.encoder(self.encoder_embed(src))
        dec_out, _ = self.decoder(self.decoder_embed(tgt), h)
        return self.generator(dec_out)
