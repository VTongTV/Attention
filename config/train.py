from dataclasses import dataclass


@dataclass
class TrainConfig:
    beta1: float = 0.9
    beta2: float = 0.98
    eps: float = 1e-9
    warmup: int = 4000
    P_drop: float = 0.1
    eps_ls: float = 0.1
    max_norm: float = 1.0
    batch_tokens: int = 25000
