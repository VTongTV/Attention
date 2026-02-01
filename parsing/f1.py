def f1_score(predicted, gold):
    pred_set = set(predicted)
    gold_set = set(gold)
    if not pred_set and not gold_set:
        return 1.0
    overlap = pred_set & gold_set
    if not overlap:
        return 0.0
    precision = len(overlap) / len(pred_set)
    recall = len(overlap) / len(gold_set)
    return 2 * precision * recall / (precision + recall)
