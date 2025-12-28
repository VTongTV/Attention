from dataclasses import dataclass


@dataclass
class BigConfig:
    d_model: int = 1024
    N: int = 6
    h: int = 16
    d_k: int = 64
    d_v: int = 64
    d_ff: int = 4096
    P_drop: float = 0.3
    eps_ls: float = 0.1

    def __post_init__(self):
        assert self.d_k == self.d_model // self.h
        assert self.d_v == self.d_model // self.h
