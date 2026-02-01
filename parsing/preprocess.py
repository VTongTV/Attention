import os


def preprocess_ptb(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for split in ["train", "dev", "test"]:
        src = os.path.join(data_dir, f"{split}.txt")
        dst = os.path.join(out_dir, f"{split}.txt")
        if os.path.exists(src):
            with open(src) as f:
                lines = f.readlines()
            with open(dst, "w") as f:
                for line in lines:
                    f.write(line)
