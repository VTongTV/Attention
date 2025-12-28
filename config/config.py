from dataclasses import dataclass, field

from config.base import BaseConfig
from config.big import BigConfig
from config.eval import EvalConfig
from config.train import TrainConfig


@dataclass
class Config:
    model: BaseConfig | BigConfig = field(default_factory=BaseConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    vocab_size: int = 37000
    checkpoint_avg: int = 5

    def validate(self):
        if isinstance(self.model, BigConfig):
            self.checkpoint_avg = 20
        if self.model.d_k != self.model.d_model // self.model.h:
            raise ValueError(f"d_k={self.model.d_k} != d_model/h={self.model.d_model // self.model.h}")
        if self.model.d_v != self.model.d_model // self.model.h:
            raise ValueError(f"d_v={self.model.d_v} != d_model/h={self.model.d_model // self.model.h}")
