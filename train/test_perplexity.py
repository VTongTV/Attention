import math

from train.perplexity import perplexity


def test_perplexity_zero_loss():
    assert abs(perplexity(0) - 1.0) < 1e-6


def test_perplexity_value():
    ppl = perplexity(2.0)
    assert abs(ppl - math.exp(2.0)) < 1e-6
