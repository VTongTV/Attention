from viz.heatmap import plot_attention
from viz.extract import extract_attention_weights


def visualize_cross_attention(model, src, tgt, src_mask, tgt_mask, tokens_src, tokens_tgt, save_path=None):
    weights = extract_attention_weights(model, src, tgt, src_mask, tgt_mask)
    for name, attn in weights.items():
        if "src_attn" in name:
            plot_attention(attn, tokens_src, tokens_tgt, head=0, save_path=save_path)
            break
