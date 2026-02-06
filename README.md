# transformer

pytorch implementation of vaswani et al. (2017), "attention is all you need".

## structure

- `config/` — model and training configs
- `data/` — tokenizers, vocab, datasets, dataloaders
- `model/` — all nn.module classes
- `train/` — optimizer, scheduler, loss, training loop
- `eval/` — beam search, bleu, inference
- `experiment/` — en-de, en-fr, ablation runners
- `parsing/` — constituency parsing
- `viz/` — attention visualization
- `baseline/` — rnn/lstm/gru baselines
- `test/` — integration tests
- `docs/` — architecture docs, guides

## setup

```
pip install -r requirements.txt
```

## train

```
python -m train.train --config experiment/config.json
```

## evaluate

```
python -m eval.evaluate --checkpoint checkpoints/best.pt
```

## test

```
pytest test/ model/ data/
```

## paper constants (base model)

d_model=512, N=6, h=8, d_k=d_v=64, d_ff=2048, P_drop=0.1, eps_ls=0.1
adam beta1=0.9, beta2=0.98, eps=1e-9, warmup=4000
