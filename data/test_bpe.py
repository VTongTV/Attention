from data.bpe import BPETokenizer
from data.bpe_encode import bpe_encode
from data.bpe_decode import bpe_decode
from data.bpe_train import train_bpe


def test_bpe_encode_decode():
    text = "low low lower lowest"
    merges = train_bpe(text, num_merges=5)
    tokenizer = BPETokenizer(merges)
    tokens = bpe_encode(tokenizer, "low")
    decoded = bpe_decode(tokens)
    assert "low" in decoded


def test_bpe_train_produces_merges():
    text = "a a b b c c"
    merges = train_bpe(text, num_merges=2)
    assert len(merges) <= 2


def test_bpe_decode_joined():
    tokens = ["hel", "lo</w>"]
    assert bpe_decode(tokens) == "hello"
