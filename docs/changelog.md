# changelog

## v0.1.0 (2026-02-07)

- implemented full transformer model (vaswani et al., 2017)
- base model: d_model=512, N=6, h=8, d_ff=2048, ~65M params
- big model: d_model=1024, N=6, h=16, d_ff=4096, ~213M params
- training: adam (beta2=0.98), noam lr schedule, label smoothing
- evaluation: beam search (beam_size=4, alpha=0.6), greedy decode, BLEU
- experiments: en-de, en-fr, ablation study
- parsing: 4-layer transformer for penn treebank
- visualization: attention heatmaps, multi-head comparison
- baselines: RNN, LSTM, GRU encoder-decoder
