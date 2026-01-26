from eval.bleu import token_bleu, corpus_bleu


def test_bleu_perfect():
    hyp = "the cat sat on the mat".split()
    ref = ["the cat sat on the mat".split()]
    score = token_bleu(hyp, ref)
    assert abs(score - 1.0) < 0.01


def test_bleu_partial():
    hyp = "the cat".split()
    ref = ["the cat sat on the mat".split()]
    score = token_bleu(hyp, ref)
    assert 0 < score < 1


def test_corpus_bleu():
    hyps = ["the cat sat".split(), "a dog ran".split()]
    refs = [["the cat sat on the mat".split()], ["a dog ran fast".split()]]
    score = corpus_bleu(hyps, refs)
    assert 0 < score <= 1
