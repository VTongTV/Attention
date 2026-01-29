def aggregate_results(results_list):
    return {
        "mean_ppl": sum(r["ppl"] for r in results_list) / len(results_list),
        "mean_bleu": sum(r["bleu"] for r in results_list) / len(results_list),
    }


def format_ablation_table(results, label="A"):
    header = f"| {label} | PPL | BLEU |"
    sep = "|---|---|---|"
    rows = [header, sep]
    for name, r in results.items():
        rows.append(f"| {name} | {r['ppl']:.2f} | {r['bleu']:.1f} |")
    return "\n".join(rows)
