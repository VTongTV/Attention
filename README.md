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
python -m train.train --config config/base.yaml
```

## test

```
pytest test/
```
