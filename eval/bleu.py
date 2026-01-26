import math
from collections import Counter


def tokenize(sentence):
    return sentence.strip().split()


def get_ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def modified_precision(hypothesis, references, n):
    hyp_ngrams = Counter(get_ngrams(hypothesis, n))
    if not hyp_ngrams:
        return 0
    ref_counts = Counter()
    for ref in references:
        ref_counts |= Counter(get_ngrams(ref, n))
    clipped = {ng: min(hyp_ngrams[ng], ref_counts[ng]) for ng in hyp_ngrams}
    total = sum(clipped.values())
    return total / max(sum(hyp_ngrams.values()), 1)


def brevity_penalty(hypothesis, references):
    hyp_len = len(hypothesis)
    ref_lens = [len(ref) for ref in references]
    closest = min(ref_lens, key=lambda r: abs(r - hyp_len))
    if hyp_len == 0:
        return 0
    if hyp_len >= closest:
        return 1
    return math.exp(1 - closest / hyp_len)


def corpus_bleu(hypotheses, references_list, max_n=4):
    p_ns = []
    for n in range(1, max_n + 1):
        total = 0
        count = 0
        for hyp, refs in zip(hypotheses, references_list):
            p = modified_precision(hyp, refs, n)
            total += p
            count += 1
        p_ns.append(total / max(count, 1))
    log_avg = sum(math.log(max(p, 1e-10)) for p in p_ns) / max_n
    bp = 1
    return bp * math.exp(log_avg)


def token_bleu(hypothesis, references, max_n=4):
    bp = brevity_penalty(hypothesis, references)
    p_ns = []
    for n in range(1, max_n + 1):
        p = modified_precision(hypothesis, references, n)
        p_ns.append(max(p, 1e-10))
    log_avg = sum(math.log(p) for p in p_ns) / max_n
    return bp * math.exp(log_avg)
