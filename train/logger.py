import json
import os
import time


class TrainLogger:
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.entries = []

    def log(self, step, loss, lr, epoch=0):
        entry = {"step": step, "loss": loss, "lr": lr, "epoch": epoch, "time": time.time()}
        self.entries.append(entry)

    def save(self, path=None):
        path = path or os.path.join(self.log_dir, "train_log.json")
        with open(path, "w") as f:
            json.dump(self.entries, f)
