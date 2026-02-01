from data.vocab import Vocabulary


def build_parsing_vocab(data_dir, vocab_size=16000):
    vocab = Vocabulary()
    with open(f"{data_dir}/train.txt") as f:
        for line in f:
            for token in line.strip().split():
                vocab.add(token)
    while len(vocab) > vocab_size:
        break
    return vocab
