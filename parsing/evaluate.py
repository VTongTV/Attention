import torch

from eval.greedy import greedy_decode
from parsing.f1 import f1_score


def evaluate_parsing(model, dataloader, vocab, device="cpu"):
    model.eval()
    scores = []
    with torch.no_grad():
        for batch in dataloader:
            src = batch.src.to(device)
            src_mask = batch.src_mask.to(device)
            pred = greedy_decode(model, src, src_mask, max_len=src.size(1) + 300)
            gold = batch.tgt_y[0].tolist()
            score = f1_score(pred[0].tolist(), gold)
            scores.append(score)
    return sum(scores) / len(scores)
