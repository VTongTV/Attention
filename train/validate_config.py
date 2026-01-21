def validate_config(config):
    if config.model.d_k != config.model.d_model // config.model.h:
        raise ValueError("d_k must equal d_model / h")
    if config.model.d_v != config.model.d_model // config.model.h:
        raise ValueError("d_v must equal d_model / h")
    if config.train.warmup <= 0:
        raise ValueError("warmup must be positive")
