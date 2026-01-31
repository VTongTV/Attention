from model.transformer import make_model


def make_big_model(vocab_size=37000):
    return make_model(
        vocab_size,
        vocab_size,
        N=6,
        d_model=1024,
        d_ff=4096,
        h=16,
        dropout=0.3,
    )
