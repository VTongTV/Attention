# experiment reproduction guide

## en-de base model

```bash
python -m train.train --config experiment/config.json
```

expected: BLEU 27.3 on newstest2014.

## en-de big model

change d_model=1024, h=16, d_ff=4096, P_drop=0.3 in config.

expected: BLEU 28.4.

## en-fr big model

same as big model but P_drop=0.1.

expected: BLEU 41.8.

## ablation

run `python -m experiment.run_ablations` to generate all ablation configs.

## parsing

4-layer transformer, d_model=1024, beam_size=21, alpha=0.3.

```python
from parsing.model import make_parsing_model
model = make_parsing_model(vocab_size=16000)
```
