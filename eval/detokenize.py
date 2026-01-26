from data.bpe_decode import bpe_decode


def detokenize(tokens, vocab):
    words = vocab.decode(tokens)
    return bpe_decode(words)
