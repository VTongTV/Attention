from config.base import BaseConfig
from model.transformer import make_model


def ablation_configs():
    configs = []
    for h, d_k in [(1, 512), (4, 128), (16, 32), (32, 16)]:
        configs.append({"h": h, "d_k": d_k, "d_v": d_k, "label": f"h={h}"})
    for d_k in [16, 32]:
        configs.append({"h": 8, "d_k": d_k, "d_v": d_k, "label": f"d_k={d_k}"})
    return configs


def make_ablation_model(h, d_model=512, d_ff=2048, d_k=64, d_v=64, dropout=0.1, vocab=37000):
    return make_model(vocab, vocab, N=6, d_model=d_model, d_ff=d_ff, h=h, dropout=dropout)
