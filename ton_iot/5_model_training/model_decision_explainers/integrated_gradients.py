import torch
from model_decision_explainers.base import BaseExplainer

class IntegratedGradientsExplainer(BaseExplainer):
    def explain(self, model, x, mask, target, steps=50):
        baseline = torch.zeros_like(x)
        grads = []

        for i in range(steps + 1):
            inp = baseline + (i / steps) * (x - baseline)
            inp.requires_grad = True
            score = model(inp, mask)[0, target]
            model.zero_grad()
            score.backward()
            grads.append(inp.grad.detach())

        avg_grad = torch.mean(torch.stack(grads), dim=0)
        return (x - baseline) * avg_grad
