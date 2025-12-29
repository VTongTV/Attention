from collections import Counter


def get_pairs(word):
    pairs = set()
    prev = word[0]
    for char in word[1:]:
        pairs.add((prev, char))
        prev = char
    return pairs


def train_bpe(text, num_merges):
    words = text.split()
    vocab = Counter(" ".join(w) for w in words)
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        merges.append(best)
        new_vocab = {}
        bigram = " ".join(best)
        replacement = "".join(best)
        for word, freq in vocab.items():
            new_vocab[word.replace(bigram, replacement)] = freq
        vocab = new_vocab
    return merges
