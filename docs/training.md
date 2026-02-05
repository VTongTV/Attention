# training guide

## optimizer

adam with beta1=0.9, beta2=0.98, eps=1e-9. note: beta2=0.98, not the default 0.999.

## learning rate schedule

noam: d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5)). warmup=4000.

## dropout

P_drop=0.1 for base model. P_drop=0.3 for big model (0.1 for en-fr big).

applied to:
- sublayer output before residual add + layernorm
- embedding + positional encoding sum

## label smoothing

eps_ls=0.1. KL divergence. hurts perplexity but improves BLEU.

## batch size

~25000 source + 25000 target tokens per batch. sentences bucketed by length.

## training duration

base: 100K steps (12 hours on 8x P100). big: 300K steps (3.5 days).
