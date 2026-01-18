import math

from train.scheduler import noam_lr


def test_lr_warmup():
    lr_fn = noam_lr(d_model=512, warmup=4000)
    lr_1 = lr_fn(1)
    lr_4000 = lr_fn(4000)
    assert lr_4000 > lr_1


def test_lr_peak():
    lr_fn = noam_lr(d_model=512, warmup=4000)
    lr_4000 = lr_fn(4000)
    lr_8000 = lr_fn(8000)
    assert lr_8000 < lr_4000


def test_lr_formula():
    lr_fn = noam_lr(d_model=512, warmup=4000)
    step = 1000
    expected = 512 ** (-0.5) * min(step ** (-0.5), step * 4000 ** (-1.5))
    assert abs(lr_fn(step) - expected) < 1e-10
