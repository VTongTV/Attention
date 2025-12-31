import os
import urllib.request


WMT14_EN_FR_URLS = [
    "https://statmt.org/wmt13/training-parallel-commoncrawl.tgz",
    "https://statmt.org/wmt13/training-parallel-europarl-v7.tgz",
    "https://data.statmt.org/wmt16/translation-task/training-parallel-nc-v11.tgz",
]


def download_wmt14_en_fr(data_dir):
    raw_dir = os.path.join(data_dir, "raw", "wmt14_en_fr")
    os.makedirs(raw_dir, exist_ok=True)
    for url in WMT14_EN_FR_URLS:
        fname = os.path.join(raw_dir, url.split("/")[-1])
        if not os.path.exists(fname):
            urllib.request.urlretrieve(url, fname)


if __name__ == "__main__":
    download_wmt14_en_fr("data")
