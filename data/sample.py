import random


def sample_subset(pairs, n, seed=42):
    rng = random.Random(seed)
    return rng.sample(pairs, min(n, len(pairs)))
