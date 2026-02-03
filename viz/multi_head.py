import matplotlib.pyplot as plt
import numpy as np


def plot_multi_head_comparison(attentions, tokens_src, tokens_tgt, n_heads=8, save_path=None):
    fig, axes = plt.subplots(1, n_heads, figsize=(3 * n_heads, 4))
    for i in range(n_heads):
        attn = attentions[0, i].numpy()
        axes[i].matshow(attn, cmap="viridis")
        axes[i].set_title(f"Head {i}")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()
