from data.tokens import PAD, SOS, EOS, UNK


class Vocabulary:
    def __init__(self):
        self.token2idx = {"<PAD>": PAD, "<SOS>": SOS, "<EOS>": EOS, "<UNK>": UNK}
        self.idx2token = {v: k for k, v in self.token2idx.items()}

    def add(self, token):
        if token not in self.token2idx:
            idx = len(self.token2idx)
            self.token2idx[token] = idx
            self.idx2token[idx] = token

    def __len__(self):
        return len(self.token2idx)

    def encode(self, tokens):
        return [self.token2idx.get(t, UNK) for t in tokens]

    def decode(self, indices):
        return [self.idx2token.get(i, "<UNK>") for i in indices]
