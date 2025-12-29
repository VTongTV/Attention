import json

from config.config import Config
from config.base import BaseConfig
from config.big import BigConfig


def load_config(path):
    with open(path) as f:
        d = json.load(f)
    model_cls = BigConfig if d.get("big") else BaseConfig
    model = model_cls(**d.get("model", {}))
    c = Config(model=model)
    c.validate()
    return c


def merge_config(base, override):
    for k, v in override.items():
        if isinstance(v, dict) and hasattr(base, k) and isinstance(getattr(base, k), object):
            merge_config(getattr(base, k), v)
        else:
            setattr(base, k, v)
    return base
