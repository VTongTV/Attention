from eval.beam import length_penalty


def test_length_penalty_one():
    assert abs(length_penalty(1, alpha=0.6) - 1.0) < 1e-6


def test_length_penalty_longer():
    lp_short = length_penalty(5, alpha=0.6)
    lp_long = length_penalty(10, alpha=0.6)
    assert lp_long > lp_short


def test_length_penalty_alpha_zero():
    assert abs(length_penalty(10, alpha=0.0) - 1.0) < 1e-6
