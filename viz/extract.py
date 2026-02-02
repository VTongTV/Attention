import torch


def extract_attention_weights(model, src, tgt, src_mask, tgt_mask):
    model.eval()
    with torch.no_grad():
        _ = model(src, tgt, src_mask, tgt_mask)
    weights = {}
    for name, module in model.named_modules():
        if hasattr(module, "attn") and module.attn is not None:
            weights[name] = module.attn.detach().cpu()
    return weights
