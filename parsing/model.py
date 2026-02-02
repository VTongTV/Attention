from model.transformer import make_model


def make_parsing_model(vocab_size=16000):
    return make_model(
        vocab_size,
        vocab_size,
        N=4,
        d_model=1024,
        d_ff=4096,
        h=16,
        dropout=0.1,
    )
