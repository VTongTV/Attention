import matplotlib.pyplot as plt
import numpy as np


def plot_attention(attentions, tokens_src, tokens_tgt, head=0, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    attn = attentions[0, head].numpy()
    cax = ax.matshow(attn, cmap="viridis")
    fig.colorbar(cax)
    ax.set_xticks(range(len(tokens_src)))
    ax.set_yticks(range(len(tokens_tgt)))
    ax.set_xticklabels(tokens_src, rotation=90)
    ax.set_yticklabels(tokens_tgt)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()
