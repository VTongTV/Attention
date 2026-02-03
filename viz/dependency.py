from viz.heatmap import plot_attention


def visualize_dependency(attn, tokens, src_idx, tgt_idx, head=0, save_path=None):
    src_tokens = tokens[tgt_idx:tgt_idx + 1]
    tgt_tokens = tokens
    plot_attention(attn[:, head:head + 1, tgt_idx:tgt_idx + 1, :], src_tokens, tgt_tokens, save_path=save_path)
