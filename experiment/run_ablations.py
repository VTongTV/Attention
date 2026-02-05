from experiment.ablation import make_ablation_model, ablation_configs
from config.base import BaseConfig
from model.transformer import make_model


def run_all_ablations(vocab_size=37000):
    results = {}
    configs = ablation_configs()
    for cfg in configs:
        model = make_ablation_model(h=cfg["h"], vocab=vocab_size)
        results[cfg["label"]] = {"params": sum(p.numel() for p in model.parameters())}
    for N in [2, 4, 8]:
        model = make_model(vocab_size, vocab_size, N=N)
        results[f"N={N}"] = {"params": sum(p.numel() for p in model.parameters())}
    for d_model in [256, 1024]:
        h = d_model // 64
        model = make_model(vocab_size, vocab_size, d_model=d_model, h=h)
        results[f"d_model={d_model}"] = {"params": sum(p.numel() for p in model.parameters())}
    return results
