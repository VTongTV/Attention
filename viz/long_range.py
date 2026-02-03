from viz.heatmap import plot_attention
from viz.extract import extract_attention_weights


def visualize_long_range(model, src, tgt, src_mask, tgt_mask, tokens, head=5, save_path=None):
    weights = extract_attention_weights(model, src, tgt, src_mask, tgt_mask)
    for name, attn in weights.items():
        if "encoder" in name and attn.size(1) > head:
            plot_attention(attn, tokens, tokens, head=head, save_path=save_path)
            break
