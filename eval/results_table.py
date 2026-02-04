def format_results(results):
    header = "| Model | EN-DE BLEU | EN-FR BLEU | Training Cost (FLOPs) |"
    sep = "|---|---|---|---|"
    rows = [header, sep]
    for name, r in results.items():
        en_de = r.get("en_de_bleu", "-")
        en_fr = r.get("en_fr_bleu", "-")
        cost = r.get("cost", "-")
        rows.append(f"| {name} | {en_de} | {en_fr} | {cost} |")
    return "\n".join(rows)
