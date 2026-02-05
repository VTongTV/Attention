from experiment.ablation import make_ablation_model


def test_ablation_pipeline():
    model = make_ablation_model(h=4, d_model=512, d_ff=2048, vocab=100)
    params = sum(p.numel() for p in model.parameters())
    assert params > 0
