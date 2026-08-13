# attention is all you need

from-scratch pytorch implementation of vaswani et al. (2017). the transformer: an encoder-decoder that uses multi-head self-attention instead of recurrence or convolution. every constant matches the paper.

<img src="assets/transformer-data-flow.svg" alt="Transformer data flow: a token travels through 6 encoder layers, crosses the marigold bridge to the decoder, and becomes a prediction" width="100%">

## architecture

the model has two stacks of N=6 identical layers. the encoder reads the input sequence. the decoder generates the output one token at a time, autoregressively.

each encoder layer has two sublayers: multi-head self-attention, then a position-wise feed-forward network (FFN). each decoder layer has three: masked self-attention, cross-attention over the encoder output, then the FFN. after every sublayer: dropout, residual add, layer normalization.

<img src="assets/multi-head-attention.svg" alt="Multi-head attention: queries, keys, and values fan out to 8 heads, each attends independently, then fan back in through concat and W^O projection" width="100%">

the attention mechanism computes softmax(QK^T / sqrt(d_k)) V. multi-head attention runs h=8 of these in parallel with different learned projections, then concatenates and projects the result back to d_model. the total compute cost is approximately the same as single-head attention with full dimensionality.

embeddings are multiplied by sqrt(d_model). sinusoidal positional encodings are added to the embeddings at the input of each stack. the encoder embedding weights, decoder embedding weights, and pre-softmax projection are shared.

<img src="assets/positional-encoding.svg" alt="Sinusoidal positional encoding: waves of decreasing frequency from i=0 to i=256, each dimension a different frequency forming a geometric progression" width="100%">

positional encoding uses sine and cosine functions of different frequencies. the wavelengths form a geometric progression from 2pi to 10000 * 2pi. this lets the model learn relative position offsets as linear functions.

## training

<img src="assets/noam-schedule.svg" alt="Noam learning rate schedule: linear warmup to step 4000, then inverse sqrt decay" width="100%">

the optimizer is adam with beta1=0.9, beta2=0.98, epsilon=1e-9. the learning rate follows the noam schedule: warm up linearly for 4000 steps, then decay proportionally to the inverse square root of the step number.

label smoothing with eps_ls=0.1 uses KL divergence. this hurts perplexity but improves BLEU.

dropout P_drop=0.1 is applied after each sublayer and after the embedding + positional encoding sum. the big model uses P_drop=0.3 for english-to-german and 0.1 for english-to-french.

| | base model | big model |
|---|---|---|
| d_model | 512 | 1024 |
| h | 8 | 16 |
| d_k = d_v | 64 | 64 |
| d_ff | 2048 | 4096 |
| N | 6 | 6 |
| P_drop | 0.1 | 0.3 |
| params | ~65M | ~213M |
| training steps | 100K | 300K |
| training time | 12h (8x P100) | 3.5 days (8x P100) |

## data pipeline

- **en-de**: WMT 2014, ~4.5M sentence pairs, 37K shared BPE vocabulary
- **en-fr**: WMT 2014, ~36M sentence pairs, 32K word-piece vocabulary
- batches contain ~25K source + 25K target tokens, bucketed by sequence length
- parsing: Penn Treebank WSJ (40K sentences, 16K vocab) and semi-supervised (~17M sentences, 32K vocab)

## results

these numbers come from the paper (tables 2 and 4, vaswani et al. 2017).

### english-to-german (WMT 2014, newstest2014)

| model | BLEU | training cost (FLOPs) |
|---|---|---|
| bytenet | 23.75 | — |
| gnmt+rl | 24.6 | 2.3 × 10^19 |
| convs2s | 25.16 | 9.6 × 10^18 |
| moe | 26.03 | 2.0 × 10^19 |
| **transformer (base)** | **27.3** | **3.3 × 10^18** |
| **transformer (big)** | **28.4** | **2.3 × 10^19** |

the base model outperforms all previous single models and ensembles at a fraction of the training cost. the big model beats the best ensemble by more than 2 BLEU.

### english-to-french (WMT 2014, newstest2014)

| model | BLEU |
|---|---|
| gnmt+rl | 39.92 |
| convs2s | 40.46 |
| moe | 40.56 |
| **transformer (big)** | **41.8** |

### ablation: number of attention heads (table 3, row A)

<img src="assets/ablation-heads.svg" alt="Ablation study: BLEU scores for h=1,4,8,16,32 attention heads with constant total compute" width="100%">

single-head attention is 0.9 BLEU worse than the best setting. quality also drops with too many heads. h=8 and h=16 produce near-identical results at constant compute cost.

### english constituency parsing (WSJ section 23)

| model | training | F1 |
|---|---|---|
| vinyals & kaiser et al. (2015) | WSJ only | 88.3 |
| dyer et al. (2016) | WSJ only | 91.7 |
| **transformer (4-layer)** | **WSJ only** | **91.3** |
| mcclosky et al. (2006) | semi-supervised | 92.1 |
| **transformer (4-layer)** | **semi-supervised** | **92.7** |

## beam search

<img src="assets/beam-search.svg" alt="Beam search decoding: candidates expand, losers fade and get eliminated, survivors advance to the next step" width="100%">

beam search expands the most probable sequences at each step. candidates that fall outside the top-k fade out. the length penalty lp(len) = ((5 + len) ^ alpha) / ((5 + 1) ^ alpha) prevents the beam from favoring short outputs. for translation: beam_size=4, alpha=0.6. for parsing: beam_size=21, alpha=0.3.

checkpoint averaging: the last 5 checkpoints for the base model, the last 20 for the big model. checkpoints are written at 10-minute intervals.

## installation

```
pip install -r requirements.txt
```

## usage

train the base model on WMT 2014 en-de:

```
python -m train.train --config experiment/config.json
```

evaluate a checkpoint:

```
python -m eval.evaluate --checkpoint checkpoints/best.pt
```

run ablations:

```
python -m experiment.run_ablations
```

## testing

```
pytest test/ model/ data/
```

tests verify output shapes, constant values, masking correctness, and scaling behavior against what the paper specifies.

## project structure

```
config/         model and training configs
data/           tokenizers, vocab, datasets, dataloaders
model/          all nn.module classes
train/          optimizer, scheduler, loss, training loop
eval/           beam search, bleu, inference
experiment/     en-de, en-fr, ablation runners
parsing/        constituency parsing
viz/            attention visualization
baseline/       rnn/lstm/gru baselines
test/           integration tests
docs/           architecture docs, guides
```

## reference

vaswani, shazeer, parmar, uszkoreit, jones, gomez, kaiser & polosukhin. "attention is all you need." neurips 2017. arxiv:1706.03762v7.
