from data.bpe import BPETokenizer


def bpe_encode(tokenizer, sentence):
    tokens = []
    for word in sentence.strip().split():
        word_tokens = tokenizer.apply_merges(word)
        tokens.extend(word_tokens)
    return tokens
