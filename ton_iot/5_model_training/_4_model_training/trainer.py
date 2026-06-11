import torch


def train_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    """
    Trains one epoch. Changes from original:
      - scheduler parameter added (optional, backward compatible)
      - forward pass stored in variable before criterion call
      - gradient clipping added (max_norm=1.0) — prevents exploding
        gradients when FocalLoss assigns high weight to hard samples
      - scheduler.step() called per batch for CosineAnnealingWarmRestarts
    """
    model.train()
    total_loss = 0

    for x, mask, y in loader:
        x, mask, y = x.to(device), mask.to(device), y.to(device)

        optimizer.zero_grad()

        logits = model(x, mask)
        loss   = criterion(logits, y)

        loss.backward()

        # Gradient clipping — critical with FocalLoss + imbalanced data
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

    return total_loss / len(loader)
