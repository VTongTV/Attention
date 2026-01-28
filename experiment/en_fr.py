from experiment.runner import ExperimentRunner
from config.big import BigConfig
from config.config import Config
from model.transformer import make_model


class EnFrExperiment(ExperimentRunner):
    def __init__(self, vocab_size=32000):
        config = Config()
        config.model = BigConfig()
        config.model.P_drop = 0.1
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
            dropout=self.config.model.P_drop,
        )
        self.logger.info("en-fr big model created (P_drop=0.1)")
        return model
