import re
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.strip()
    return text


def clean(text):
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def filter_pair(src, tgt, max_len=200, min_len=1):
    src_len = len(src.split())
    tgt_len = len(tgt.split())
    if src_len < min_len or tgt_len < min_len:
        return False
    if src_len > max_len or tgt_len > max_len:
        return False
    return True


def preprocess(src_path, tgt_path, out_src, out_tgt):
    with open(src_path) as fs, open(tgt_path) as ft:
        src_lines = fs.readlines()
        tgt_lines = ft.readlines()
    with open(out_src, "w") as os, open(out_tgt, "w") as ot:
        for s, t in zip(src_lines, tgt_lines):
            s = clean(normalize(s))
            t = clean(normalize(t))
            if filter_pair(s, t):
                os.write(s + "\n")
                ot.write(t + "\n")
