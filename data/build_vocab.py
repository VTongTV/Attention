from data.vocab import Vocabulary


def build_vocab_from_tokens(token_iter):
    vocab = Vocabulary()
    for token in token_iter:
        vocab.add(token)
    return vocab


def build_vocab_from_file(path):
    with open(path) as f:
        tokens = f.read().split()
    return build_vocab_from_tokens(tokens)
