import os
import urllib.request


WMT14_EN_DE_URLS = [
    "https://statmt.org/wmt13/training-parallel-commoncrawl.tgz",
    "https://statmt.org/wmt13/training-parallel-europarl-v7.tgz",
    "https://data.statmt.org/wmt16/translation-task/training-parallel-nc-v11.tgz",
]

TEST_URL = "https://statmt.org/wmt14/test-filtered.tgz"


def download_wmt14_en_de(data_dir):
    raw_dir = os.path.join(data_dir, "raw", "wmt14_en_de")
    os.makedirs(raw_dir, exist_ok=True)
    for url in WMT14_EN_DE_URLS:
        fname = os.path.join(raw_dir, url.split("/")[-1])
        if not os.path.exists(fname):
            urllib.request.urlretrieve(url, fname)
    test_path = os.path.join(raw_dir, "newstest2014.tgz")
    if not os.path.exists(test_path):
        urllib.request.urlretrieve(TEST_URL, test_path)


if __name__ == "__main__":
    download_wmt14_en_de("data")
