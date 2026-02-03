from viz.heatmap import plot_attention


def visualize_syntactic(attn, tokens, head=0, save_path=None):
    plot_attention(attn, tokens, tokens, head=head, save_path=save_path)
