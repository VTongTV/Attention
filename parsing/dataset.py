import torch
from torch.utils.data import Dataset


class ConstituencyParsingDataset(Dataset):
    def __init__(self, src_path, tgt_path):
        with open(src_path) as f:
            self.src = f.readlines()
        with open(tgt_path) as f:
            self.tgt = f.readlines()

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        return self.src[idx].strip(), self.tgt[idx].strip()
