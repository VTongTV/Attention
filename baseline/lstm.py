import torch
import torch.nn as nn


class LSTMSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embed_size=256, hidden_size=512, num_layers=2):
        super().__init__()
        self.encoder_embed = nn.Embedding(src_vocab, embed_size)
        self.decoder_embed = nn.Embedding(tgt_vocab, embed_size)
        self.encoder = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.decoder = nn.LSTM(embed_size, hidden_size * 2, num_layers, batch_first=True)
        self.generator = nn.Linear(hidden_size * 2, tgt_vocab)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_out, (h, c) = self.encoder(self.encoder_embed(src))
        dec_out, _ = self.decoder(self.decoder_embed(tgt), (h, c))
        return self.generator(dec_out)
