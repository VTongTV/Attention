def estimate_training_cost(flops_per_step, num_steps):
    return flops_per_step * num_steps


BASE_MODEL_FLOPS = 3.3e18
BIG_MODEL_FLOPS = 2.3e19
P100_TFLOPS = 9.5
