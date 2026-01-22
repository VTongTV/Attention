import argparse

import torch

from config.config import Config
from config.load import load_config
from model.transformer import make_model
from train.optimizer import make_optimizer
from train.label_smoothing import LabelSmoothingLoss
from train.loss import SimpleLossCompute
from train.train_loop import run_train_loop
from train.validate_config import validate_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        config = Config()
    validate_config(config)

    model = make_model(
        config.vocab_size,
        config.vocab_size,
        N=config.model.N,
        d_model=config.model.d_model,
        d_ff=config.model.d_ff,
        h=config.model.h,
        dropout=config.train.P_drop,
    )
    optimizer, scheduler = make_optimizer(
        model, config.model.d_model, config.train.warmup
    )
    criterion = LabelSmoothingLoss(
        config.vocab_size, eps_ls=config.train.eps_ls
    )
    loss_compute = SimpleLossCompute(model.generator, criterion, optimizer, scheduler)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
