class EarlyStopping:
    def __init__(self, patience=15, mode="max", min_delta=1e-4):
        """
        patience=15  (was 3): cosine LR naturally dips val F1 during
                     decay phase; patience=3 fires prematurely.
        min_delta    (new): noise-level gains no longer reset the counter.
                     Without this, val_f1 oscillating 0.8159↔0.8169
                     keeps resetting patience indefinitely.
        """
        self.patience   = patience
        self.mode       = mode
        self.min_delta  = min_delta
        self.best_score = None
        self.counter    = 0
        self.should_stop = False

    def step(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter    = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop
