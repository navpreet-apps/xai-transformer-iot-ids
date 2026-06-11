class BaseExplainer:
    def explain(self, model, x, mask, target):
        raise NotImplementedError
