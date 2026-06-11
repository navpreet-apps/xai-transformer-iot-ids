import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score


def evaluate(model, loader, device, threshold=0.5):
    """
    Runs inference and returns (y_true, y_pred, y_prob).
    threshold: P(attack) cutoff. Default 0.5 for backward compat.
    """
    model.eval()
    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for x, mask, y in loader:
            x, mask = x.to(device), mask.to(device)
            logits  = model(x, mask)
            probs   = torch.softmax(logits, dim=1)[:, 1]
            preds   = (probs >= threshold).long()

            y_true.extend(y.numpy())
            y_pred.extend(preds.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

    return y_true, y_pred, y_prob


def find_best_threshold(model, val_loader, device, min_precision=0.75):
    """
    Sweeps thresholds on VALIDATION set only (never test set).

    min_precision=0.75  CHANGED from 0.70:
        With 18.5:1 class imbalance, a precision below 0.75 means more
        than 1 in 4 alarms are false positives — not useful in practice
        and symptomatic of a still-degenerate model.
        The higher floor forces the model to find a threshold that actually
        discriminates rather than just predicting attack for everything.

    Falls back to best raw F1 if nothing meets the precision floor,
    so the function never crashes or returns None.
    """
    model.eval()
    all_probs, all_true = [], []

    with torch.no_grad():
        for x, mask, y in val_loader:
            x, mask = x.to(device), mask.to(device)
            probs   = torch.softmax(model(x, mask), dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_true.extend(y.numpy())

    all_probs = np.array(all_probs)
    all_true  = np.array(all_true)

    best_t_constrained, best_f1_constrained = 0.5, 0.0
    best_t_fallback,    best_f1_fallback    = 0.5, 0.0

    for t in np.arange(0.05, 0.95, 0.025):
        preds = (all_probs >= t).astype(int)
        if preds.sum() == 0:
            continue

        p     = precision_score(all_true, preds, zero_division=0)
        score = f1_score(all_true,        preds, zero_division=0)

        if score > best_f1_fallback:
            best_f1_fallback = score
            best_t_fallback  = float(t)

        if p >= min_precision and score > best_f1_constrained:
            best_f1_constrained = score
            best_t_constrained  = float(t)

    if best_f1_constrained > 0.0:
        return best_t_constrained, best_f1_constrained
    return best_t_fallback, best_f1_fallback
