# code architecture

```
config/          base, big, train, eval configs + loading
data/            tokens, vocab, BPE, masks, batches, datasets
model/           transformer, encoder, decoder, attention, FFN, embeddings
train/           optimizer, scheduler, loss, label smoothing, checkpoints
eval/            beam search, greedy decode, BLEU, inference
experiment/      en-de, en-fr, ablation runners
parsing/         constituency parsing model + evaluation
viz/             attention heatmaps, long-range, cross-attention
baseline/        RNN, LSTM, GRU, ConvS2S stubs
test/            integration tests
docs/            architecture, training, reproduction guides
```

## data flow

1. raw text -> BPE tokenize -> vocabulary encode -> padded batches
2. batches -> model forward -> generator -> loss
3. loss backward -> optimizer step -> scheduler step
4. trained model -> beam/greedy decode -> detokenize -> BLEU

## key classes

- `Transformer`: encoder + decoder + embeddings + generator
- `Encoder`: N encoder layers
- `Decoder`: N decoder layers with causal masking
- `MultiHeadAttention`: Q/K/V projections + scaled dot-product attention
- `PositionWiseFFN`: two linear layers with ReLU
- `AddNorm`: dropout + residual + layer normalization
