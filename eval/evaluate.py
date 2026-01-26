import torch

from eval.greedy import greedy_decode
from eval.bleu import token_bleu


def evaluate(model, dataloader, vocab_tgt, device="cpu"):
    model.eval()
    scores = []
    with torch.no_grad():
        for batch in dataloader:
            src = batch.src.to(device)
            src_mask = batch.src_mask.to(device)
            pred = greedy_decode(model, src, src_mask, max_len=60)
            pred_tokens = vocab_tgt.decode(pred[0].tolist())
            ref_tokens = vocab_tgt.decode(batch.tgt_y[0].tolist())
            score = token_bleu(pred_tokens, [ref_tokens])
            scores.append(score)
    return sum(scores) / len(scores)
