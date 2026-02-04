COMPARISON_TABLE = {
    "ByteNet (Kalchbrenner et al., 2017)": {"en_de_bleu": 23.75},
    "GNMT+RL (Wu et al., 2016)": {"en_de_bleu": 24.61, "en_fr_bleu": 39.92},
    "ConvS2S (Gehring et al., 2017)": {"en_de_bleu": 25.16, "en_fr_bleu": 40.46},
    "MoE (Shazeer et al., 2017)": {"en_fr_bleu": 40.56},
    "Transformer (base)": {"en_de_bleu": 27.3, "en_fr_bleu": 38.1},
    "Transformer (big)": {"en_de_bleu": 28.4, "en_fr_bleu": 41.8},
}


def format_comparison():
    header = "| Model | EN-DE BLEU | EN-FR BLEU |"
    sep = "|---|---|---|"
    rows = [header, sep]
    for name, scores in COMPARISON_TABLE.items():
        en_de = scores.get("en_de_bleu", "-")
        en_fr = scores.get("en_fr_bleu", "-")
        rows.append(f"| {name} | {en_de} | {en_fr} |")
    return "\n".join(rows)
