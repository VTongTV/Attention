import torch

from model.transformer import make_model
from train.checkpoint import average_checkpoints


def test_checkpoint_averaging():
    model = make_model(100, 100, N=1, d_model=64, h=2, d_ff=128)
    paths = []
    for i in range(3):
        p = f"C:\\Users\\Vedant\\AppData\\Local\\Temp\\opencode\\ckpt_{i}.pt"
        torch.save({"model_state_dict": model.state_dict()}, p)
        paths.append(p)
    averaged = average_checkpoints(model, paths)
    assert averaged is not None
