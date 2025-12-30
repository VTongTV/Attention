from data.vocab import Vocabulary
from data.tokens import PAD, SOS, EOS, UNK


def test_special_tokens():
    vocab = Vocabulary()
    assert vocab.token2idx["<PAD>"] == PAD
    assert vocab.token2idx["<SOS>"] == SOS
    assert vocab.token2idx["<EOS>"] == EOS
    assert vocab.token2idx["<UNK>"] == UNK


def test_add_token():
    vocab = Vocabulary()
    vocab.add("hello")
    assert vocab.token2idx["hello"] == 4
    assert vocab.idx2token[4] == "hello"


def test_len():
    vocab = Vocabulary()
    assert len(vocab) == 4
    vocab.add("a")
    assert len(vocab) == 5


def test_encode():
    vocab = Vocabulary()
    vocab.add("a")
    vocab.add("b")
    assert vocab.encode(["a", "b", "c"]) == [4, 5, UNK]


def test_decode():
    vocab = Vocabulary()
    vocab.add("a")
    assert vocab.decode([4, PAD]) == ["a", "<PAD>"]
