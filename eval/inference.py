import torch

from eval.beam import BeamSearch
from eval.greedy import greedy_decode


def batch_beam_search(model, src, src_mask, beam_size=4, alpha=0.6, max_len=50):
    beam = BeamSearch(model, beam_size, alpha, max_len)
    results = []
    for i in range(src.size(0)):
        s = src[i:i + 1]
        m = src_mask[i:i + 1]
        tokens = beam.search(s, m)
        results.append(tokens)
    return results


def batch_greedy_decode(model, src, src_mask, max_len=50):
    results = []
    for i in range(src.size(0)):
        s = src[i:i + 1]
        m = src_mask[i:i + 1]
        pred = greedy_decode(model, s, m, max_len=max_len)
        results.append(pred[0].tolist())
    return results
