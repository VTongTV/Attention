from dataclasses import dataclass


@dataclass
class BaseConfig:
    d_model: int = 512
    N: int = 6
    h: int = 8
    d_k: int = 64
    d_v: int = 64
    d_ff: int = 2048
    P_drop: float = 0.1
    eps_ls: float = 0.1

    def __post_init__(self):
        assert self.d_k == self.d_model // self.h
        assert self.d_v == self.d_model // self.h
