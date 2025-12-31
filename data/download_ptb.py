import os


def download_penn_treebank(data_dir):
    raw_dir = os.path.join(data_dir, "raw", "ptb")
    os.makedirs(raw_dir, exist_ok=True)
