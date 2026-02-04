from baseline.convs2s import CONVS2S_RESULTS, BYTENET_RESULTS, GNMT_RESULTS, MOE_RESULTS


LITERATURE_COMPARISON = {
    "ByteNet": BYTENET_RESULTS,
    "GNMT+RL": GNMT_RESULTS,
    "ConvS2S": CONVS2S_RESULTS,
    "MoE": MOE_RESULTS,
    "Transformer (base)": {"en_de": {"bleu": 27.3}, "en_fr": {"bleu": 38.1}},
    "Transformer (big)": {"en_de": {"bleu": 28.4}, "en_fr": {"bleu": 41.8}},
}
