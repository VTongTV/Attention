import os
import logging

from config.config import Config


class ExperimentRunner:
    def __init__(self, config, log_dir="experiments"):
        self.config = config
        self.log_dir = os.path.join(log_dir, config.model.__class__.__name__)
        os.makedirs(self.log_dir, exist_ok=True)
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(self.__class__.__name__)

    def run(self):
        raise NotImplementedError
