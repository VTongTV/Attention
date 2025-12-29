from data.bpe_train import get_pairs


class BPETokenizer:
    def __init__(self, merges):
        self.merges = merges

    def apply_merges(self, word):
        symbols = list(word)
        for a, b in self.merges:
            i = 0
            merged = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols
