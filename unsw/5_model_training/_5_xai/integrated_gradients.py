import torch
import random
import numpy as np
from torch.utils.data import Subset, DataLoader


def get_small_train_loader(train_dataset, subset_size=256, batch_size=16, seed=42):
    """
    Stratified sample — equal normal and attack flows.
    Was purely random before: on imbalanced data that gave mostly normal
    flows, making IG identify features important for NORMAL traffic rather
    than attack traffic — the opposite of what IDS feature selection needs.
    """
    random.seed(seed)
    np.random.seed(seed)

    normal_idx, attack_idx = [], []
    for i in range(len(train_dataset)):
        _, _, label = train_dataset[i]
        if int(label) == 0:
            normal_idx.append(i)
        else:
            attack_idx.append(i)

    half           = subset_size // 2
    sampled_normal = random.sample(normal_idx, min(half, len(normal_idx)))
    sampled_attack = random.sample(attack_idx, min(half, len(attack_idx)))
    indices        = sampled_normal + sampled_attack
    random.shuffle(indices)

    return DataLoader(Subset(train_dataset, indices), batch_size=batch_size, shuffle=False)


def integrated_gradients(model, loader, device, steps=50):
    """
    Correct Integrated Gradients implementation.

    Was broken before:
      - accumulated raw gradients per alpha step (SmoothGrad-like, not IG)
      - never multiplied by (x - baseline) — lost the IG completeness axiom
      - normalised per batch inside the loop (unequal batch weighting)
      - steps=20 (too few, large Riemann approximation error)

    Now:
      - accumulates gradient sum across steps
      - multiplies by (x - baseline) / steps → true IG attribution
      - normalises once after all batches with sample-count weighting
      - steps=50 default (better approximation)
    """
    model.eval()
    total_attr   = None
    total_samples = 0

    for x, mask, _ in loader:
        x, mask  = x.to(device), mask.to(device)
        baseline = torch.zeros_like(x)
        grad_sum = torch.zeros_like(x)

        for alpha in torch.linspace(0, 1, steps):
            x_i = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
            out = model(x_i, mask)[:, 1].sum()
            out.backward()
            grad_sum += x_i.grad.detach()

        # True IG: (x - baseline) * mean_gradient
        ig          = (x - baseline) * (grad_sum / steps)
        batch_attr  = ig.abs().mean(dim=(0, 1))   # (F,)

        B           = x.size(0)
        total_attr  = batch_attr * B if total_attr is None else total_attr + batch_attr * B
        total_samples += B

    total_attr = total_attr / total_samples
    total_attr = total_attr / total_attr.sum()
    return total_attr.detach().cpu().numpy()
