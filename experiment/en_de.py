from experiment.runner import ExperimentRunner
from config.base import BaseConfig
from config.config import Config
from model.transformer import make_model
from train.optimizer import make_optimizer
from train.label_smoothing import LabelSmoothingLoss
from train.loss import SimpleLossCompute


class EnDeExperiment(ExperimentRunner):
    def __init__(self, vocab_size=37000):
        config = Config()
        config.vocab_size = vocab_size
        super().__init__(config)

    def run(self):
        model = make_model(
            self.config.vocab_size,
            self.config.vocab_size,
            N=self.config.model.N,
            d_model=self.config.model.d_model,
            d_ff=self.config.model.d_ff,
            h=self.config.model.h,
            dropout=self.config.train.P_drop,
        )
        self.logger.info("en-de model created")
        return model
