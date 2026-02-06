# results summary

## en-de (WMT 2014)

| Model | BLEU | Training Cost (FLOPs) |
|---|---|---|
| ByteNet | 23.75 | - |
| GNMT+RL | 24.61 | - |
| ConvS2S | 25.16 | - |
| Transformer (base) | 27.3 | 3.3e18 |
| Transformer (big) | 28.4 | 2.3e19 |

## en-fr (WMT 2014)

| Model | BLEU |
|---|---|
| GNMT+RL | 39.92 |
| MoE | 40.56 |
| ConvS2S | 40.46 |
| Transformer (base) | 38.1 | 3.3e18 |
| Transformer (big) | 41.8 | 2.3e19 |

## ablation highlights (Table 2)

- h=1: PPL 5.29, BLEU 24.9
- h=4: PPL 5.00, BLEU 25.5
- h=8 (base): PPL 4.92, BLEU 25.8
- h=16: PPL 4.91, BLEU 25.8
- h=32: PPL 5.01, BLEU 25.4

## parsing (WSJ Section 23)

| Model | F1 |
|---|---|
| Transformer (4-layer, d_model=1024, WSJ only) | 91.3 |
| Transformer (semi-supervised) | 92.7 |
