class TrainingState:
    def __init__(self):
        self.step = 0
        self.epoch = 0
        self.best_loss = float("inf")
        self.epochs = 0
